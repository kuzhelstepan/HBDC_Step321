#!/usr/bin/env python3
"""Extract annual VRI ground-truth labels (2002-2024) at each sampled polygon's representative point.

Unzips each year's R1_POLY archive briefly into a temp folder for fast local random-access
reads, uses Shapely STRtree point-in-polygon matching, saves per-year Parquet files under
<out_dir>/vri_labels_per_year/, and builds the combined table with an `is_ref_year_updated` flag.
"""
from __future__ import annotations

import argparse
import os
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import STRtree, from_wkb, points

try:
    import pyogrio
    import pyogrio.raw
except ImportError as exc:
    raise SystemExit("Missing pyogrio. Set PYTHONPATH=/tmp/vri_pyogrio or pip install pyogrio.") from exc


FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "polygon_id": ("POLYGON_ID", "POLY_ID"),
    "feature_id": ("FEATURE_ID",),
    "bclcs_l1": ("BCLCS_LEVEL_1", "BCLCS_LV_1"),
    "bclcs_l2": ("BCLCS_LEVEL_2", "BCLCS_LV_2"),
    "bclcs_l4": ("BCLCS_LEVEL_4", "BCLCS_LV_4"),
    "bec_zone": ("BEC_ZONE_CODE",),
    "opening_ind": ("OPENING_IND", "OPEN_IND"),
    "sp_cd_1": ("SPECIES_CD_1", "SPEC_CD_1"),
    "sp_pct_1": ("SPECIES_PCT_1", "SPEC_PCT_1"),
    "sp_cd_2": ("SPECIES_CD_2", "SPEC_CD_2"),
    "sp_pct_2": ("SPECIES_PCT_2", "SPEC_PCT_2"),
    "proj_age_1": ("PROJ_AGE_1", "AGE_1"),
    "proj_height_1": ("PROJ_HEIGHT_1", "PROJ_HT_1", "HEIGHT_1"),
    "crown_closure": ("CROWN_CLOSURE", "CR_CLOSURE"),
    "basal_area": ("BASAL_AREA",),
    "site_index": ("SITE_INDEX", "EST_SI"),
    "live_stems": ("VRI_LIVE_STEMS_PER_HA", "LIVE_STEMS"),
    "dead_stems": ("VRI_DEAD_STEMS_PER_HA", "DEAD_STEMS"),
    "live_stand_vol_125": ("LIVE_STAND_VOLUME_125",),
    "dead_stand_vol_125": ("DEAD_STAND_VOLUME_125",),
    "ref_year": ("REFERENCE_YEAR", "REF_DATE"),
    "projected_date": ("PROJECTED_DATE", "PROJ_DATE"),
}
for _i in range(1, 7):
    FIELD_ALIASES[f"vol_spp{_i}_125"] = (
        f"LIVE_VOL_PER_HA_SPP{_i}_125",
        f"VOL_PER_HA_SPP{_i}_125",
        f"VOLSP{_i}_125",
    )


def discover_archives(vri_root: Path) -> dict[int, tuple[Path, str]]:
    out: dict[int, tuple[Path, str]] = {}
    for entry in sorted(vri_root.iterdir()):
        if not (entry.is_dir() and entry.name.isdigit()):
            continue
        r1 = [z for z in sorted(entry.glob("*.zip")) if "R1_POLY" in z.name.upper()]
        if not r1:
            continue
        with zipfile.ZipFile(r1[0]) as zf:
            # Find the actual .gdb directory containing a00000001.gdbtable (handles double-nested zips like 2006)
            gdb_dirs = sorted(
                {
                    n.rsplit("/", 1)[0]
                    for n in zf.namelist()
                    if n.endswith("/a00000001.gdbtable")
                }
            )
            if not gdb_dirs:
                gdb_dirs = sorted({n.split("/")[0] for n in zf.namelist() if n.split("/")[0].endswith(".gdb")})
        out[int(entry.name)] = (r1[0], gdb_dirs[0] if gdb_dirs else "")
    return out


def parse_years(spec: str, available: list[int]) -> list[int]:
    if not spec or spec.lower() == "all":
        return available
    wanted: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            wanted.update(range(int(a), int(b) + 1))
        elif part:
            wanted.add(int(part))
    return [y for y in available if y in wanted]


def resolve_fields(avail_fields) -> dict[str, str]:
    avail = set(avail_fields)
    out = {}
    for canon, aliases in FIELD_ALIASES.items():
        for a in aliases:
            if a in avail:
                out[canon] = a
                break
    return out


def process_year(
    year: int,
    zpath: Path,
    gdb_name: str,
    sample_df: pd.DataFrame,
    per_year_dir: Path,
    overwrite: bool,
) -> Path:
    out_path = per_year_dir / f"vri_labels_{year}.parquet"
    if out_path.exists() and not overwrite:
        print(f"[{year}] exists, skipping.", flush=True)
        return out_path

    t0 = time.time()
    n_pts = len(sample_df)
    pt_geoms = points(sample_df["x_3005"].to_numpy(), sample_df["y_3005"].to_numpy())
    pt_tree = STRtree(pt_geoms)

    # Track matched attribute row per sample index
    hit_row: dict[str, np.ndarray] = {}
    matched = np.zeros(n_pts, dtype=bool)
    out_cols = [
        "polygon_id", "feature_id", "bclcs_l1", "bclcs_l2", "bclcs_l4",
        "bec_zone", "opening_ind", "sp_cd_1", "sp_pct_1", "sp_cd_2", "sp_pct_2",
        "proj_age_1", "proj_height_1", "crown_closure", "basal_area", "site_index",
        "live_stems", "dead_stems", "live_stand_vol_125", "dead_stand_vol_125",
        "ref_year", "projected_date",
    ]

    with tempfile.TemporaryDirectory(prefix=f"vri_lbl_{year}_") as tmpdir:
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(tmpdir)
        gdb_path = Path(tmpdir) / gdb_name if gdb_name else Path(tmpdir)
        layer = pyogrio.list_layers(gdb_path)[0][0]
        info = pyogrio.read_info(gdb_path, layer=layer)
        resolved = resolve_fields(info["fields"])
        read_cols = sorted(set(resolved.values()))
        rev_map: dict[str, list[str]] = defaultdict(list)
        for c, r in resolved.items():
            rev_map[r].append(c)

        # Group sample points into 150 km spatial tiles for fast indexed reads
        bx = np.floor(sample_df["x_3005"].to_numpy() / 150_000.0).astype(int)
        by = np.floor(sample_df["y_3005"].to_numpy() / 150_000.0).astype(int)
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, key in enumerate(zip(bx, by)):
            buckets[key].append(i)

        # Initialize arrays
        for c in out_cols:
            hit_row[c] = np.full(n_pts, None, dtype=object)

        for bi, (key, idxs) in enumerate(buckets.items(), 1):
            xs = sample_df["x_3005"].to_numpy()[idxs]
            ys = sample_df["y_3005"].to_numpy()[idxs]
            bbox = (float(xs.min()) - 5.0, float(ys.min()) - 5.0, float(xs.max()) + 5.0, float(ys.max()) + 5.0)
            meta, _fids, geoms, fdata = pyogrio.raw.read(
                gdb_path, layer=layer, bbox=bbox, columns=read_cols, read_geometry=True
            )
            if geoms is None or len(geoms) == 0:
                continue
            raw_cols = {name: arr for name, arr in zip(meta["fields"], fdata)}
            polys = from_wkb(geoms)
            sub_pts = pt_geoms[idxs]
            # Vectorized STRtree query: returns (poly_idx, local_pt_idx)
            poly_tree = STRtree(polys)
            p_idx, s_local = poly_tree.query(sub_pts, predicate="within")
            if len(p_idx) == 0:
                continue
            # Also map raw columns; fallback sum for live_stand_vol_125 in 2007/2008
            has_live_vol = "live_stand_vol_125" in resolved
            for local_i, poly_i in zip(p_idx, s_local):
                glob_i = idxs[int(local_i)]
                if matched[glob_i]:
                    continue
                matched[glob_i] = True
                for raw_name, cnames in rev_map.items():
                    val = raw_cols[raw_name][int(poly_i)]
                    for cn in cnames:
                        if cn in hit_row:
                            hit_row[cn][glob_i] = val
                if not has_live_vol:
                    s_val = 0.0
                    any_v = False
                    for k in range(1, 7):
                        rn = resolved.get(f"vol_spp{k}_125")
                        if rn is not None:
                            v = raw_cols[rn][int(poly_i)]
                            if v is not None and pd.notna(v):
                                s_val += float(v)
                                any_v = True
                    if any_v:
                        hit_row["live_stand_vol_125"][glob_i] = s_val

    res = pd.DataFrame({
        "sample_id": sample_df["sample_id"].to_numpy(dtype=np.int64),
        "year": np.full(n_pts, year, dtype=np.int32),
        "matched": matched,
    })
    for c in out_cols:
        res[c] = hit_row[c]
    for nc in (
        "sp_pct_1", "sp_pct_2", "proj_age_1", "proj_height_1", "crown_closure",
        "basal_area", "site_index", "live_stems", "dead_stems",
        "live_stand_vol_125", "dead_stand_vol_125",
    ):
        res[nc] = pd.to_numeric(res[nc], errors="coerce")
    # Clean ref_year to numeric YYYY (handles date strings in 2007 if any)
    ry_str = res["ref_year"].astype(str).str.extract(r"((?:19|20)\d{2})", expand=False)
    res["ref_year_num"] = pd.to_numeric(ry_str, errors="coerce")

    # Normalize categorical string columns for clean parquet storage
    for sc in ("polygon_id", "feature_id", "bclcs_l1", "bclcs_l2", "bclcs_l4", "bec_zone", "opening_ind", "sp_cd_1", "sp_cd_2", "ref_year", "projected_date"):
        res[sc] = res[sc].where(res[sc].notna(), None)
        res[sc] = res[sc].astype("string")

    tmp = out_path.with_suffix(".tmp.parquet")
    res.to_parquet(tmp, index=False)
    tmp.replace(out_path)
    print(f"[{year}] DONE in {time.time()-t0:.1f}s -> matched {int(matched.sum()):,}/{n_pts:,} points", flush=True)
    return out_path


def combine(per_year_dir: Path, out_dir: Path) -> None:
    files = sorted(per_year_dir.glob("vri_labels_*.parquet"))
    if not files:
        return
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.sort_values(["sample_id", "year"]).reset_index(drop=True)
    # Flag genuine reference-year updates vs mathematically projected snapshots
    prev_ref = df.groupby("sample_id")["ref_year_num"].shift(1)
    df["is_ref_year_updated"] = (df["ref_year_num"].notna() & prev_ref.notna() & (df["ref_year_num"] > prev_ref))
    out_pq = out_dir / "vri_labels_2002_2024.parquet"
    df.to_parquet(out_pq, index=False)
    print(f"Combined labels: {len(df):,} rows across {df['year'].nunique()} year(s) -> {out_pq} ({out_pq.stat().st_size/2**20:.1f} MiB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vri-root", type=Path, default=Path("data/veletation-new"))
    ap.add_argument("--sample", type=Path, default=Path("vegetationtraining/sample_50k_polygons.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("vegetationtraining"))
    ap.add_argument("--years", default="2002-2024")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    per_year_dir = args.out_dir / "vri_labels_per_year"
    per_year_dir.mkdir(parents=True, exist_ok=True)
    sample_df = pd.read_parquet(args.sample)
    archives = discover_archives(args.vri_root)
    years = parse_years(args.years, sorted(archives.keys(), reverse=True))
    print(f"Extracting VRI labels for {len(sample_df):,} sample points across {len(years)} year(s): {years}", flush=True)

    for y in years:
        zpath, gdb_name = archives[y]
        process_year(y, zpath, gdb_name, sample_df, per_year_dir, args.overwrite)

    combine(per_year_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
