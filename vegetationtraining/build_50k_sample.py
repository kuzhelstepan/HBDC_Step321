#!/usr/bin/env python3
"""Sample 50,000 stratified BC polygons from VRI 2012 and assign spatial block splits.

Outputs under <out_dir>:
  - sample_50k_polygons.parquet & .csv   (50k rows: sample_id, lon, lat, x_3005, y_3005,
                                          spatial_block, split, strata cols, 2012 anchor attrs)
  - split_summary.json                   (exact counts by split, BEC zone, cover, opening, age)
  - vri_labels_2002_2024.parquet         (long table populated by extract_vri_labels_for_sample.py)

Requires pyogrio (e.g. PYTHONPATH=/tmp/vri_pyogrio).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import from_wkb

try:
    import pyogrio
    import pyogrio.raw
except ImportError as exc:
    raise SystemExit("Missing pyogrio. Set PYTHONPATH=/tmp/vri_pyogrio or pip install pyogrio.") from exc


ANCHOR_COLS = [
    "FEATURE_ID", "POLYGON_ID", "POLYGON_AREA",
    "BCLCS_LEVEL_1", "BCLCS_LEVEL_2", "BCLCS_LEVEL_4",
    "BEC_ZONE_CODE", "OPENING_IND",
    "SPECIES_CD_1", "SPECIES_PCT_1", "SPECIES_CD_2", "SPECIES_PCT_2",
    "PROJ_AGE_1", "PROJ_HEIGHT_1", "CROWN_CLOSURE", "BASAL_AREA", "SITE_INDEX",
    "VRI_LIVE_STEMS_PER_HA", "VRI_DEAD_STEMS_PER_HA",
    "LIVE_STAND_VOLUME_125", "DEAD_STAND_VOLUME_125",
    "REFERENCE_YEAR", "PROJECTED_DATE",
]


def find_r1_zip(vri_root: Path, year: int) -> tuple[Path, str]:
    zips = sorted((vri_root / str(year)).glob("*.zip"))
    r1 = [z for z in zips if "R1_POLY" in z.name.upper()]
    if not r1:
        raise FileNotFoundError(f"No R1_POLY zip for year {year} under {vri_root}")
    zpath = r1[0]
    with zipfile.ZipFile(zpath) as zf:
        gdbs = sorted({n.split("/")[0] for n in zf.namelist() if n.split("/")[0].endswith(".gdb")})
    return zpath, gdbs[0] if gdbs else ""


def age_bucket(age: pd.Series) -> pd.Series:
    a = pd.to_numeric(age, errors="coerce")
    out = pd.Series("non_treed", index=age.index, dtype=object)
    out.loc[a.notna() & (a <= 30)] = "young_0_30"
    out.loc[(a > 30) & (a <= 100)] = "mature_31_100"
    out.loc[a > 100] = "old_gt_100"
    return out


def cover_bucket(l2: pd.Series, l4: pd.Series) -> pd.Series:
    s2 = l2.fillna("").astype(str).str.strip().str.upper()
    s4 = l4.fillna("").astype(str).str.strip().str.upper()
    out = pd.Series("other", index=l2.index, dtype=object)
    out.loc[s4 == "TC"] = "TC"
    out.loc[s4 == "TB"] = "TB"
    out.loc[s4 == "TM"] = "TM"
    out.loc[s2 == "N"] = "non_treed_veg"
    out.loc[s2 == "W"] = "water"
    out.loc[s2 == "L"] = "non_veg_land"
    return out


def stratified_sample(df: pd.DataFrame, target_n: int, opening_frac: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["cover_grp"] = cover_bucket(df["BCLCS_LEVEL_2"], df["BCLCS_LEVEL_4"])
    df["age_grp"] = age_bucket(df["PROJ_AGE_1"])
    df["bec_grp"] = df["BEC_ZONE_CODE"].fillna("UNK").astype(str).str.strip().str.upper()
    # Keep top 12 BEC zones explicitly, group tiny zones into OTHER
    top_bec = df["bec_grp"].value_counts().head(12).index
    df["bec_grp"] = df["bec_grp"].where(df["bec_grp"].isin(top_bec), "OTHER")
    df["is_opening"] = df["OPENING_IND"].fillna("").astype(str).str.strip().str.upper().eq("Y")
    df["stratum"] = df["bec_grp"] + "|" + df["cover_grp"] + "|" + df["age_grp"]

    # Split quota: oversample disturbed/opening polygons (default 35%) for ML signal
    n_open_target = min(int(round(target_n * opening_frac)), int(df["is_opening"].sum()))
    n_undist_target = target_n - n_open_target

    def alloc_proportional_min(sub: pd.DataFrame, quota: int) -> pd.DataFrame:
        if len(sub) <= quota:
            return sub
        vc = sub["stratum"].value_counts()
        # Dampened proportional allocation (sqrt) so rare strata (TB/TM/non-treed/rare BEC) are well represented
        weights = np.sqrt(vc.to_numpy(dtype=float))
        raw = weights / weights.sum() * quota
        take = np.floor(raw).astype(int)
        take = np.minimum(take, vc.to_numpy(dtype=int))
        # Ensure at least 1 if stratum has rows and budget allows
        rem = quota - int(take.sum())
        order = np.argsort(-(raw - take))
        for idx in order:
            if rem <= 0:
                break
            cap = int(vc.iloc[idx]) - int(take[idx])
            if cap > 0:
                take[idx] += 1
                rem -= 1
        # If still remaining because some strata hit cap, distribute across remaining capacity
        while rem > 0:
            added = 0
            for idx in range(len(vc)):
                if rem <= 0:
                    break
                cap = int(vc.iloc[idx]) - int(take[idx])
                if cap > 0:
                    take[idx] += 1
                    rem -= 1
                    added += 1
            if added == 0:
                break

        pieces = []
        for sname, k in zip(vc.index, take):
            if k <= 0:
                continue
            grp = sub[sub["stratum"] == sname]
            chosen = rng.choice(len(grp), size=int(k), replace=False)
            pieces.append(grp.iloc[chosen])
        return pd.concat(pieces, ignore_index=True)

    s_open = alloc_proportional_min(df[df["is_opening"]], n_open_target)
    s_undist = alloc_proportional_min(df[~df["is_opening"]], n_undist_target)
    out = pd.concat([s_open, s_undist], ignore_index=True)
    return out


def assign_spatial_splits(df: pd.DataFrame, block_m: float, seed: int) -> pd.DataFrame:
    df = df.copy()
    bx = np.floor(df["x_3005"].to_numpy(dtype=float) / block_m).astype(int)
    by = np.floor(df["y_3005"].to_numpy(dtype=float) / block_m).astype(int)
    df["spatial_block"] = [f"{a}_{b}" for a, b in zip(bx, by)]
    blocks = sorted(df["spatial_block"].unique())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(blocks)
    n_b = len(perm)
    n_test = max(1, int(round(n_b * 0.15)))
    n_val = max(1, int(round(n_b * 0.15)))
    test_blocks = set(perm[:n_test])
    val_blocks = set(perm[n_test : n_test + n_val])
    def lab(b: str) -> str:
        if b in test_blocks:
            return "test"
        if b in val_blocks:
            return "val"
        return "train"
    df["split"] = [lab(b) for b in df["spatial_block"]]
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vri-root", type=Path, default=Path("data/veletation-new"))
    ap.add_argument("--out-dir", type=Path, default=Path("vegetationtraining"))
    ap.add_argument("--anchor-year", type=int, default=2012)
    ap.add_argument("--n-samples", type=int, default=50_000)
    ap.add_argument("--opening-frac", type=float, default=0.35, help="Fraction of sample with OPENING_IND=='Y'")
    ap.add_argument("--block-m", type=float, default=50_000.0, help="Spatial block size in metres (EPSG:3005)")
    ap.add_argument("--min-area-ha", type=float, default=1.0, help="Minimum polygon area (ha) so Landsat 30m pixels sit cleanly inside")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    zpath, gdb_name = find_r1_zip(args.vri_root, args.anchor_year)
    print(f"Extracting {zpath.name} to temp folder for fast read...", flush=True)

    with tempfile.TemporaryDirectory(prefix="vri_sample_") as tmpdir:
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(tmpdir)
        gdb_path = Path(tmpdir) / gdb_name if gdb_name else Path(tmpdir)
        layer = pyogrio.list_layers(gdb_path)[0][0]
        info = pyogrio.read_info(gdb_path, layer=layer)
        avail = [c for c in ANCHOR_COLS if c in info["fields"]]
        print(f"[{args.anchor_year}] layer={layer} features={info['features']:,} reading {len(avail)} attr cols (no geom first)...", flush=True)

        # Pass 1: read attributes only (fast, low RAM) to draw stratified sample FIDs
        meta, fids, _geom, field_data = pyogrio.raw.read(
            gdb_path, layer=layer, columns=avail, read_geometry=False, return_fids=True
        )
        df = pd.DataFrame({name: arr for name, arr in zip(meta["fields"], field_data)})
        df["fid"] = fids
        print(f"Read {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)

        # Filter to polygons >= min_area_ha and valid BCLCS_LEVEL_2 so 30m Landsat points sit cleanly inside
        area = pd.to_numeric(df["POLYGON_AREA"], errors="coerce")
        l2 = df["BCLCS_LEVEL_2"].fillna("").astype(str).str.strip().str.upper()
        keep = area.ge(args.min_area_ha) & l2.isin(["T", "N", "W", "L"])
        df_filt = df.loc[keep].reset_index(drop=True)
        print(f"Eligible polygons (>= {args.min_area_ha} ha, valid BCLCS_LEVEL_2): {len(df_filt):,}", flush=True)

        sampled = stratified_sample(df_filt, args.n_samples, args.opening_frac, args.seed)
        print(f"Sampled {len(sampled):,} polygons (openings={int(sampled['is_opening'].sum()):,}) in {time.time()-t0:.1f}s", flush=True)

        # Pass 2: fetch geometries ONLY for the 50k sampled FIDs to compute exact representative points
        sampled_fids = sorted(sampled["fid"].astype(int).tolist())
        # Chunk fids to stay well below SQLite/FileGDB IN() limits
        rep_x: dict[int, float] = {}
        rep_y: dict[int, float] = {}
        t1 = time.time()
        chunk = 1000
        for i in range(0, len(sampled_fids), chunk):
            sub_fids = sampled_fids[i : i + chunk]
            meta_g, fids_g, geoms_g, _ = pyogrio.raw.read(
                gdb_path, layer=layer, fids=sub_fids, columns=[], read_geometry=True, return_fids=True
            )
            pts = from_wkb(geoms_g)
            for fid_val, g in zip(fids_g, pts):
                if g is not None and not g.is_empty:
                    rp = g.representative_point()
                    rep_x[int(fid_val)] = float(rp.x)
                    rep_y[int(fid_val)] = float(rp.y)
            if (i // chunk + 1) % 10 == 0 or i + chunk >= len(sampled_fids):
                print(f"  geometries: {min(i+chunk, len(sampled_fids)):,}/{len(sampled_fids):,} ({time.time()-t1:.1f}s)", flush=True)

    sampled["x_3005"] = sampled["fid"].astype(int).map(rep_x)
    sampled["y_3005"] = sampled["fid"].astype(int).map(rep_y)
    sampled = sampled.dropna(subset=["x_3005", "y_3005"]).reset_index(drop=True)

    tf = Transformer.from_crs("EPSG:3005", "EPSG:4326", always_xy=True)
    lon, lat = tf.transform(sampled["x_3005"].to_numpy(), sampled["y_3005"].to_numpy())
    sampled["lon"] = lon
    sampled["lat"] = lat
    sampled["anchor_year"] = args.anchor_year
    sampled["sample_id"] = np.arange(len(sampled), dtype=np.int64)
    sampled = assign_spatial_splits(sampled, args.block_m, args.seed)

    # Tidy column ordering
    first = [
        "sample_id", "split", "spatial_block", "anchor_year",
        "lon", "lat", "x_3005", "y_3005",
        "bec_grp", "cover_grp", "age_grp", "is_opening",
    ]
    cols = first + [c for c in sampled.columns if c not in first and c not in ("fid", "stratum")]
    out_df = sampled[cols].copy()

    pq_path = args.out_dir / "sample_50k_polygons.parquet"
    csv_path = args.out_dir / "sample_50k_polygons.csv"
    out_df.to_parquet(pq_path, index=False)
    out_df.to_csv(csv_path, index=False)

    summary = {
        "anchor_year": args.anchor_year,
        "n_samples": int(len(out_df)),
        "min_area_ha": args.min_area_ha,
        "opening_frac_target": args.opening_frac,
        "opening_count": int(out_df["is_opening"].sum()),
        "spatial_block_m": args.block_m,
        "n_spatial_blocks": int(out_df["spatial_block"].nunique()),
        "split_counts": out_df["split"].value_counts().to_dict(),
        "cover_counts": out_df["cover_grp"].value_counts().to_dict(),
        "bec_counts": out_df["bec_grp"].value_counts().to_dict(),
        "age_counts": out_df["age_grp"].value_counts().to_dict(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved -> {pq_path} ({pq_path.stat().st_size/2**20:.1f} MiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
