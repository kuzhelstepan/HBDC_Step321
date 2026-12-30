"""Add river_length_m (length of the whole named stream, from the BC Freshwater Atlas) to the clean tables.

NuSEDS `watershed_cde` (12 levels, dashed) is the same code as FWA `WATERSHED_CODE_50K` (45 digits, no dashes).
Segments sharing that code also include tributaries and side channels (many BLUE_LINE_KEYs), so
river_length_m = length of the largest BLUE_LINE_KEY, i.e. the main stem, mouth to source, not the reach at the site.
river_length_all_m is the sum over every segment with the code (upper bound, includes side channels).

Run from the project root:  .venv/bin/python add_river_length.py [--no-merge]
Re-running resumes from cleandata/river_length_by_code.parquet.
"""
import argparse
import random
import sys
import time
from pathlib import Path

import pandas as pd
import requests

CLEAN = Path("cleandata")
BY_CODE = CLEAN / "river_length_by_code.parquet"
BY_SITE = CLEAN / "river_length_site.parquet"
WFS_URL = "https://openmaps.gov.bc.ca/geo/pub/ows"
LAYER = "pub:WHSE_BASEMAPPING.FWA_STREAM_NETWORKS_SP"
PROPS = "LINEAR_FEATURE_ID,LENGTH_METRE,GNIS_NAME,STREAM_ORDER,WATERSHED_CODE_50K,BLUE_LINE_KEY"
BATCH_CODES = 100
PAGE_SIZE = 10000
MAX_TRIES = 5
TABLES = ["rivers", "salmon_clean", "salmon_clean_wide", "vegetation_outcome"]


def to_50k(code):
    return code.replace("-", "")


def wfs_post(params):
    for attempt in range(1, MAX_TRIES + 1):
        try:
            r = requests.post(WFS_URL, data=params, timeout=600)
            if r.status_code == 200:
                return r.json()
            err = f"HTTP {r.status_code}: {r.text[:200]}"
        except (requests.RequestException, ValueError) as e:
            err = f"{type(e).__name__}: {e}"
        if attempt == MAX_TRIES:
            raise RuntimeError(err)
        time.sleep(min(120, 5 * 2 ** attempt) + random.random() * 3)


def fetch_segments(codes_50k):
    rows, start = [], 0
    cql = "WATERSHED_CODE_50K IN (%s)" % ",".join(f"'{c}'" for c in codes_50k)
    while True:
        js = wfs_post({
            "service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": LAYER,
            "outputFormat": "application/json", "propertyName": PROPS, "CQL_FILTER": cql,
            "sortBy": "LINEAR_FEATURE_ID", "count": PAGE_SIZE, "startIndex": start,
        })
        page = [f["properties"] for f in js["features"]]
        rows += page
        if len(page) < PAGE_SIZE:
            break
        start += PAGE_SIZE
    return pd.DataFrame(rows, columns=PROPS.split(","))


def summarise(seg):
    seg = seg.drop_duplicates("LINEAR_FEATURE_ID")
    blk = seg.groupby(["WATERSHED_CODE_50K", "BLUE_LINE_KEY"])["LENGTH_METRE"].sum().reset_index()
    main = blk.sort_values("LENGTH_METRE", ascending=False).drop_duplicates("WATERSHED_CODE_50K")
    main = main.rename(columns={"LENGTH_METRE": "river_length_m", "BLUE_LINE_KEY": "river_blue_line_key"})
    g = seg.groupby("WATERSHED_CODE_50K")
    out = pd.DataFrame({
        "river_length_all_m": g["LENGTH_METRE"].sum(),
        "river_n_segments": g.size(),
        "river_stream_order_max": g["STREAM_ORDER"].max(),
        "river_gnis_name": g["GNIS_NAME"].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None),
    }).reset_index()
    return out.merge(main, on="WATERSHED_CODE_50K")


def fetch_all(codes):
    done = pd.read_parquet(BY_CODE) if BY_CODE.exists() else pd.DataFrame(columns=["WATERSHED_CODE_50K"])
    todo = [c for c in codes if c not in set(done["WATERSHED_CODE_50K"])]
    print(f"{len(codes) - len(todo)} codes cached, {len(todo)} to fetch")
    t0 = time.time()
    for i in range(0, len(todo), BATCH_CODES):
        batch = todo[i:i + BATCH_CODES]
        found = summarise(fetch_segments(batch))
        miss = pd.DataFrame({"WATERSHED_CODE_50K": [c for c in batch if c not in set(found["WATERSHED_CODE_50K"])]})
        done = pd.concat([done, found, miss], ignore_index=True)
        tmp = BY_CODE.with_suffix(".tmp")
        done.to_parquet(tmp, index=False)
        tmp.replace(BY_CODE)
        print(f"  {i + len(batch)}/{len(todo)} codes, {len(found)} matched ({time.time() - t0:,.0f} s)")
    return done


def write_table(df, name):
    for suffix, write in ((".parquet", lambda p: df.to_parquet(p, index=False)),
                          (".csv", lambda p: df.to_csv(p, index=False))):
        final = CLEAN / f"{name}{suffix}"
        if suffix == ".csv" and not final.exists():
            continue
        tmp = final.with_name(final.name + ".tmp")
        write(tmp)
        tmp.replace(final)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-merge", action="store_true", help="only build the length tables")
    args = ap.parse_args()

    rivers = pd.read_parquet(CLEAN / "rivers.parquet", columns=["gfe_id", "waterbody", "watershed_cde"])
    codes = sorted({to_50k(c) for c in rivers["watershed_cde"].dropna()})
    bad = [c for c in codes if len(c) != 45 or not c.isdigit()]
    if bad:
        sys.exit(f"unexpected watershed_cde format: {bad[:3]}")

    by_code = fetch_all(codes)

    site = rivers.assign(WATERSHED_CODE_50K=rivers["watershed_cde"].str.replace("-", "", regex=False))
    site = site.merge(by_code, on="WATERSHED_CODE_50K", how="left", validate="m:1").drop(columns="WATERSHED_CODE_50K")
    assert site["gfe_id"].is_unique
    site.to_parquet(BY_SITE, index=False)
    n = len(site)
    print(f"\nsites: {n:,}; no watershed_cde: {site.watershed_cde.isna().sum():,}; "
          f"code not in FWA: {(site.watershed_cde.notna() & site.river_length_m.isna()).sum():,}; "
          f"with river_length_m: {site.river_length_m.notna().sum():,}")
    print(site["river_length_m"].describe().round(0).to_string())

    if args.no_merge:
        return
    lengths = site[["gfe_id", "river_length_m"]]
    for name in TABLES:
        df = pd.read_parquet(CLEAN / f"{name}.parquet")
        out = df.drop(columns=["river_length_m"], errors="ignore").merge(lengths, on="gfe_id", how="left", validate="m:1")
        assert len(out) == len(df), "row count changed"
        write_table(out, name)
        print(f"{name:20s} {len(out):>8,} rows, {out['river_length_m'].notna().mean():6.1%} have river_length_m")


if __name__ == "__main__":
    main()
