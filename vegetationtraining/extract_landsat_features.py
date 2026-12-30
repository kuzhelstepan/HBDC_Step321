#!/usr/bin/env python3
"""Extract annual Landsat C2 L2 summer-composite tabular features (1984-2024) from Earth Engine.

Follows the authentication, scaling (0.0000275 * DN - 0.2), and QA_PIXEL masking conventions
from download_river_images_pre_s2.ipynb, adding LC09 for 2022-2024 and computing:
  - Harmonized optical SR bands: blue, green, red, nir, swir1, swir2
  - Spectral indices: ndvi, nbr, ndmi
  - Tasseled Cap (Crist 1985 reflectance coeffs): tcb, tcg, tcw
  - clear_obs_count (cloud-free summer observations per pixel)

Saves resumable per-year Parquet files under <out_dir>/landsat_tabular/ and combines them.
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import numpy as np
import pandas as pd


GEE_PROJECT = "yolo-dataset-ipeline"
KEY_FILE = Path("earth-engine-key.json")

# Operational year ranges in Earth Engine
COLS = {
    "LT05": ("LANDSAT/LT05/C02/T1_L2", 1984, 2012, ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]),
    "LE07": ("LANDSAT/LE07/C02/T1_L2", 1999, 2022, ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]),
    "LC08": ("LANDSAT/LC08/C02/T1_L2", 2013, 2024, ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]),
    "LC09": ("LANDSAT/LC09/C02/T1_L2", 2022, 2024, ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]),
}
STD_BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
OUT_BANDS = STD_BANDS + ["ndvi", "nbr", "ndmi", "tcb", "tcg", "tcw", "clear_obs_count"]


class Throttle:
    def __init__(self, max_per_sec: float):
        self.interval = 1.0 / max_per_sec
        self._lock = threading.Lock()
        self._next_ok = 0.0
        self._pause_until = 0.0

    def wait(self):
        while True:
            with self._lock:
                now = time.time()
                start = max(now, self._next_ok, self._pause_until)
                if start <= now:
                    self._next_ok = now + self.interval
                    return
            time.sleep(min(start - now, 5.0))

    def pause(self, seconds: float):
        with self._lock:
            self._pause_until = max(self._pause_until, time.time() + seconds)


def init_ee(key_file: Path, project: str) -> None:
    email = json.loads(key_file.read_text())["client_email"]
    creds = ee.ServiceAccountCredentials(email=email, key_file=str(key_file))
    ee.Initialize(credentials=creds, project=project)
    ee.data.setDeadline(90_000)


def prep_scene(img: ee.Image, src_bands: list[str], is_oli: bool) -> ee.Image:
    qa = img.select("QA_PIXEL")
    # Fill(0) | DilatedCloud(1) | Cloud(3) | CloudShadow(4) [+ Cirrus(2) for OLI]
    mask_bits = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4)
    if is_oli:
        mask_bits |= (1 << 2)
    clear = qa.bitwiseAnd(mask_bits).eq(0)
    # Exact scaling from download_river_images_pre_s2.ipynb
    sr = img.select(src_bands, STD_BANDS).multiply(0.0000275).add(-0.2).clamp(0.0, 1.0)
    return sr.updateMask(clear)


def add_indices(comp: ee.Image) -> ee.Image:
    b, g, r = comp.select("blue"), comp.select("green"), comp.select("red")
    n, s1, s2 = comp.select("nir"), comp.select("swir1"), comp.select("swir2")
    ndvi = comp.normalizedDifference(["nir", "red"]).rename("ndvi")
    nbr = comp.normalizedDifference(["nir", "swir2"]).rename("nbr")
    ndmi = comp.normalizedDifference(["nir", "swir1"]).rename("ndmi")
    # Crist (1985) reflectance Tasseled Cap coefficients
    tcb = b.multiply(0.2043).add(g.multiply(0.4158)).add(r.multiply(0.5524)).add(n.multiply(0.5741)).add(s1.multiply(0.3124)).add(s2.multiply(0.2303)).rename("tcb")
    tcg = b.multiply(-0.1603).add(g.multiply(-0.2819)).add(r.multiply(-0.4934)).add(n.multiply(0.7940)).add(s1.multiply(-0.0002)).add(s2.multiply(-0.1446)).rename("tcg")
    tcw = b.multiply(0.0315).add(g.multiply(0.2021)).add(r.multiply(0.3102)).add(n.multiply(0.1594)).add(s1.multiply(-0.6806)).add(s2.multiply(-0.6109)).rename("tcw")
    return comp.addBands([ndvi, nbr, ndmi, tcb, tcg, tcw])


def build_year_composite(year: int) -> tuple[ee.Image, str]:
    start = f"{year}-06-01"
    end = f"{year}-10-01"
    merged = None
    used = []
    # Prefer OLI (LC08/LC09) when available; otherwise TM/ETM+ (LT05/LE07)
    if year >= 2013:
        sensors = ["LC08", "LC09"]
    elif year >= 2012:
        sensors = ["LE07", "LT05"]
    elif year >= 1999:
        sensors = ["LT05", "LE07"]
    else:
        sensors = ["LT05"]
    for sk in sensors:
        cid, y0, y1, sb = COLS[sk]
        if not (y0 <= year <= y1):
            continue
        is_oli = sk in ("LC08", "LC09")
        col = ee.ImageCollection(cid).filterDate(start, end).map(lambda im, sb=sb, o=is_oli: prep_scene(im, sb, o))
        merged = col if merged is None else merged.merge(col)
        used.append(sk)
    if merged is None:
        raise ValueError(f"No Landsat collections configured for {year}")
    med = add_indices(merged.median())
    cnt = merged.select("nir").count().rename("clear_obs_count").toInt16()
    return med.addBands(cnt), "+".join(used)


def fetch_batch(
    comp: ee.Image,
    year: int,
    sensor_group: str,
    batch_df: pd.DataFrame,
    throttle: Throttle,
    max_tries: int = 8,
) -> list[dict]:
    feats = [
        ee.Feature(ee.Geometry.Point([float(lon), float(lat)]), {"sample_id": int(sid)})
        for sid, lon, lat in zip(batch_df["sample_id"], batch_df["lon"], batch_df["lat"])
    ]
    fc = ee.FeatureCollection(feats)
    for attempt in range(1, max_tries + 1):
        throttle.wait()
        try:
            res = comp.reduceRegions(
                collection=fc,
                reducer=ee.Reducer.first(),
                scale=30,
                tileScale=2,
            ).getInfo()
            rows = []
            for f in res["features"]:
                p = f["properties"]
                row = {"sample_id": int(p["sample_id"]), "year": year, "sensor_group": sensor_group}
                for b in OUT_BANDS:
                    row[b] = p.get(b)
                rows.append(row)
            return rows
        except Exception as exc:
            msg = str(exc).lower()
            is_rl = any(k in msg for k in ("429", "quota", "rate", "too many", "exhausted"))
            if attempt == max_tries:
                raise
            delay = min(120.0, 2.0 * (2 ** (attempt - 1))) * random.uniform(0.8, 1.3)
            if is_rl:
                throttle.pause(max(delay, 30.0))
            time.sleep(delay)
    return []


def parse_years(spec: str) -> list[int]:
    if not spec or spec.lower() == "all":
        return list(range(1984, 2025))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", type=Path, default=Path("vegetationtraining/sample_50k_polygons.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("vegetationtraining/landsat_tabular"))
    ap.add_argument("--key-file", type=Path, default=KEY_FILE)
    ap.add_argument("--project", default=GEE_PROJECT)
    ap.add_argument("--years", default="1984-2024")
    ap.add_argument("--batch-size", type=int, default=400)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-rps", type=float, default=6.0)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    init_ee(args.key_file, args.project)
    throttle = Throttle(args.max_rps)

    sample = pd.read_parquet(args.sample, columns=["sample_id", "lon", "lat"])
    if args.max_samples:
        sample = sample.head(args.max_samples).copy()
    # Sort spatially so each batch shares fewer Landsat scenes (much faster in GEE!)
    sample = sample.sort_values(["lat", "lon"]).reset_index(drop=True)

    years = parse_years(args.years)
    print(f"Extracting Landsat C2 L2 features for {len(sample):,} points across {len(years)} year(s): {years[0]}..{years[-1]}", flush=True)

    for year in years:
        out_pq = args.out_dir / f"landsat_features_{year}.parquet"
        if out_pq.exists() and not args.overwrite:
            print(f"[{year}] exists, skipping.", flush=True)
            continue
        t0 = time.time()
        comp, sgroup = build_year_composite(year)
        batches = [sample.iloc[i : i + args.batch_size] for i in range(0, len(sample), args.batch_size)]
        all_rows: list[dict] = []
        failed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(fetch_batch, comp, year, sgroup, b, throttle) for b in batches]
            for done, fut in enumerate(as_completed(futs), 1):
                try:
                    all_rows.extend(fut.result())
                except Exception as exc:
                    failed += 1
                    print(f"[{year}] batch failed: {exc}", flush=True)
                if done % 25 == 0 or done == len(batches):
                    print(f"[{year}] {done}/{len(batches)} batches ({len(all_rows):,} rows, {failed} failed, {time.time()-t0:.1f}s)", flush=True)
        if failed > 0:
            print(f"[{year}] WARNING: {failed} failed batches; NOT marking year complete (partial saved to .partial.parquet)", flush=True)
            if all_rows:
                pd.DataFrame(all_rows).to_parquet(args.out_dir / f"landsat_features_{year}.partial.parquet", index=False)
            continue
        df = pd.DataFrame(all_rows).sort_values("sample_id").reset_index(drop=True)
        for c in OUT_BANDS:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        tmp = out_pq.with_suffix(".tmp.parquet")
        df.to_parquet(tmp, index=False)
        tmp.replace(out_pq)
        part = args.out_dir / f"landsat_features_{year}.partial.parquet"
        if part.exists():
            part.unlink()
        print(f"[{year}] DONE ({sgroup}) in {time.time()-t0:.1f}s -> {len(df):,} rows ({out_pq.stat().st_size/2**20:.1f} MiB)", flush=True)

    files = sorted(args.out_dir.glob("landsat_features_[0-9][0-9][0-9][0-9].parquet"))
    if files:
        comb = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        comb_pq = args.out_dir.parent / "landsat_features_1984_2024.parquet"
        comb.to_parquet(comb_pq, index=False)
        print(f"Combined Landsat table: {len(comb):,} rows across {comb['year'].nunique()} year(s) -> {comb_pq} ({comb_pq.stat().st_size/2**20:.1f} MiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
