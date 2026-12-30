#!/usr/bin/env python3
"""Clip and aggregate BC VRI R1_POLY annual inventories for all salmon census sites.

Reads zipped FileGDBs directly via /vsizip/ using pyogrio.raw (no full extraction needed),
clips polygons to an exact equal-area square (EPSG:3005, default 3 km x 3 km) around each
site, and writes area-weighted summaries and species shares per year and combined.

Usage:
    python3 extract_vri_sites.py --help
    python3 extract_vri_sites.py --years 2024 --max-sites 10
    python3 extract_vri_sites.py --years 2002-2024 --out-dir data/vegetation-new
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import intersection_all, STRtree
from shapely.geometry import box

# If pyogrio was installed in a side target directory, allow it via PYTHONPATH or fallback.
try:
    import pyogrio
    import pyogrio.raw
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'pyogrio'. Install it or set PYTHONPATH=/tmp/vri_pyogrio "
        "(e.g. `pip install pyogrio`)."
    ) from exc


# Canonical name -> ordered list of possible field names across 2002-2024 VRI releases
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "polygon_id": ("POLYGON_ID", "POLY_ID"),
    "feature_id": ("FEATURE_ID",),
    "bclcs_l1": ("BCLCS_LEVEL_1", "BCLCS_LV_1"),
    "bclcs_l2": ("BCLCS_LEVEL_2", "BCLCS_LV_2"),
    "bclcs_l4": ("BCLCS_LEVEL_4", "BCLCS_LV_4"),
    "bec_zone": ("BEC_ZONE_CODE",),
    "opening_ind": ("OPENING_IND", "OPEN_IND"),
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
    FIELD_ALIASES[f"sp_cd_{_i}"] = (f"SPECIES_CD_{_i}", f"SPEC_CD_{_i}")
    FIELD_ALIASES[f"sp_pct_{_i}"] = (f"SPECIES_PCT_{_i}", f"SPEC_PCT_{_i}")
    FIELD_ALIASES[f"vol_spp{_i}_125"] = (
        f"LIVE_VOL_PER_HA_SPP{_i}_125",
        f"VOL_PER_HA_SPP{_i}_125",
        f"VOLSP{_i}_125",
    )


def parse_years(spec: str, available: list[int]) -> list[int]:
    if not spec or spec.lower() == "all":
        return available
    wanted: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            wanted.update(range(int(a), int(b) + 1))
        else:
            wanted.add(int(part))
    return [y for y in available if y in wanted]


def discover_r1_archives(vri_root: Path) -> dict[int, tuple[Path, str]]:
    """Find the R1_POLY .gdb.zip and inner .gdb folder name for each year."""
    out: dict[int, tuple[Path, str]] = {}
    for entry in sorted(vri_root.iterdir()):
        if not (entry.is_dir() and entry.name.isdigit()):
            continue
        year = int(entry.name)
        zips = sorted(entry.glob("*.zip"))
        r1 = [z for z in zips if "R1_POLY" in z.name.upper()]
        if not r1:
            continue
        zpath = r1[0]
        with zipfile.ZipFile(zpath) as zf:
            gdbs = sorted(
                {n.split("/")[0] for n in zf.namelist() if n.split("/")[0].endswith(".gdb")}
            )
        out[year] = (zpath, gdbs[0] if gdbs else "")
    return out


def load_sites(sites_path: Path, radius_m: float, max_sites: int | None) -> pd.DataFrame:
    if sites_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(sites_path)
    else:
        df = pd.read_csv(sites_path, low_memory=False)
    if "has_coordinates" in df.columns:
        df = df[df["has_coordinates"].astype(bool)]
    df = df.dropna(subset=["gfe_id", "lat", "lon"]).drop_duplicates("gfe_id").copy()
    keep = [c for c in ("gfe_id", "waterbody", "census_site", "area", "lat", "lon") if c in df.columns]
    df = df[keep].sort_values("gfe_id").reset_index(drop=True)
    if max_sites:
        df = df.head(max_sites).copy()

    # Exact square buffer in NAD83 / BC Albers (EPSG:3005) equal-area metres
    tf = Transformer.from_crs("EPSG:4326", "EPSG:3005", always_xy=True)
    cx, cy = tf.transform(df["lon"].to_numpy(dtype=float), df["lat"].to_numpy(dtype=float))
    df["cx"] = cx
    df["cy"] = cy
    df["xmin"] = cx - radius_m
    df["ymin"] = cy - radius_m
    df["xmax"] = cx + radius_m
    df["ymax"] = cy + radius_m
    return df


def resolve_fields(available_fields: Iterable[str]) -> dict[str, str]:
    avail = set(available_fields)
    resolved: dict[str, str] = {}
    for canon, aliases in FIELD_ALIASES.items():
        for a in aliases:
            if a in avail:
                resolved[canon] = a
                break
    return resolved


def cluster_site_indices(sites: pd.DataFrame, cell_m: float = 100_000.0) -> list[list[int]]:
    """Group nearby sites into spatial grid tiles to minimize zip-seek overhead."""
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (cx, cy) in enumerate(zip(sites["cx"], sites["cy"])):
        buckets[(int(cx // cell_m), int(cy // cell_m))].append(idx)
    return list(buckets.values())


def _safe_num(arr: np.ndarray | None) -> np.ndarray | None:
    if arr is None:
        return None
    out = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=float)
    return out


def _weighted_mean(values: np.ndarray | None, weights: np.ndarray) -> float:
    if values is None or len(values) == 0:
        return float("nan")
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return float("nan")
    w = weights[mask]
    return float(np.sum(values[mask] * w) / np.sum(w))


def _unweighted_median(values: np.ndarray | None, mask: np.ndarray) -> float:
    if values is None:
        return float("nan")
    sub = values[mask & np.isfinite(values)]
    return float(np.median(sub)) if len(sub) else float("nan")


def _clean_str_array(arr: np.ndarray | None, n: int) -> np.ndarray:
    if arr is None:
        return np.full(n, "", dtype=object)
    s = pd.Series(arr).fillna("").astype(str).str.strip().str.upper()
    return s.to_numpy(dtype=object)


def aggregate_site(
    site_row: dict,
    year: int,
    radius_m: float,
    clip_area_ha: float,
    clip_areas_ha: np.ndarray,
    data: dict[str, np.ndarray],
) -> tuple[dict, list[dict]]:
    n = len(clip_areas_ha)
    covered_ha = float(np.sum(clip_areas_ha)) if n else 0.0

    l1 = _clean_str_array(data.get("bclcs_l1"), n)
    l2 = _clean_str_array(data.get("bclcs_l2"), n)
    l4 = _clean_str_array(data.get("bclcs_l4"), n)
    opening = _clean_str_array(data.get("opening_ind"), n)

    forest_mask = l2 == "T"
    conifer_mask = l4 == "TC"
    broadleaf_mask = l4 == "TB"
    mixed_mask = l4 == "TM"
    non_treed_veg_mask = l2 == "N"
    water_mask = l2 == "W"
    non_veg_land_mask = l2 == "L"

    def pct(mask: np.ndarray) -> float:
        return float(100.0 * np.sum(clip_areas_ha[mask]) / clip_area_ha) if clip_area_ha > 0 else float("nan")

    # Treat polygons with L2=='T' OR a non-empty leading species code as forested for stand stats
    sp1 = _clean_str_array(data.get("sp_cd_1"), n)
    stand_mask = (l2 == "T") | (sp1 != "")
    w_stand = np.where(stand_mask, clip_areas_ha, 0.0)
    n_forested = int(np.sum(stand_mask))

    age = _safe_num(data.get("proj_age_1"))
    height = _safe_num(data.get("proj_height_1"))
    cc = _safe_num(data.get("crown_closure"))
    ba = _safe_num(data.get("basal_area"))
    si = _safe_num(data.get("site_index"))
    live_stems = _safe_num(data.get("live_stems"))
    dead_stems = _safe_num(data.get("dead_stems"))
    dead_vol = _safe_num(data.get("dead_stand_vol_125"))

    live_vol = _safe_num(data.get("live_stand_vol_125"))
    vol_spp1 = _safe_num(data.get("vol_spp1_125"))
    if live_vol is None:
        # Sum per-species live volumes (used in 2007 and 2008 where LIVE_STAND_VOLUME_125 is absent)
        spp_vols = [_safe_num(data.get(f"vol_spp{i}_125")) for i in range(1, 7)]
        spp_vols = [v for v in spp_vols if v is not None]
        if spp_vols:
            stacked = np.vstack([np.where(np.isfinite(v), v, np.nan) for v in spp_vols])
            with np.errstate(all="ignore"):
                has_any = np.any(np.isfinite(stacked), axis=0)
                live_vol = np.where(has_any, np.nansum(stacked, axis=0), np.nan)

    # Reference year stats (numeric YYYY if possible)
    ref_yr_num = _safe_num(data.get("ref_year"))
    if ref_yr_num is not None:
        ref_valid = ref_yr_num[(ref_yr_num >= 1900) & (ref_yr_num <= 2100)]
    else:
        ref_valid = np.array([], dtype=float)

    # Species shares weighted by clipped forested area
    sp_area: dict[str, float] = defaultdict(float)
    total_sp_area = 0.0
    for i in range(1, 7):
        cd_arr = data.get(f"sp_cd_{i}")
        pct_arr = _safe_num(data.get(f"sp_pct_{i}"))
        if cd_arr is None or pct_arr is None:
            continue
        cds = _clean_str_array(cd_arr, n)
        valid = stand_mask & (cds != "") & np.isfinite(pct_arr) & (pct_arr > 0) & (clip_areas_ha > 0)
        for cd, sp_p, ar in zip(cds[valid], pct_arr[valid], clip_areas_ha[valid]):
            contrib = float(ar * (sp_p / 100.0))
            sp_area[cd] += contrib
            total_sp_area += contrib

    sp_sorted = sorted(sp_area.items(), key=lambda kv: kv[1], reverse=True)
    species_rows: list[dict] = []
    species_shares: dict[str, float] = {}
    if total_sp_area > 0:
        for cd, ar in sp_sorted:
            share = round(100.0 * ar / total_sp_area, 2)
            species_shares[cd] = share
            species_rows.append(
                {
                    "year": year,
                    "gfe_id": int(site_row["gfe_id"]),
                    "species_cd": cd,
                    "species_share_pct": share,
                    "contrib_area_ha": round(ar, 4),
                }
            )

    summary = {
        "year": year,
        "gfe_id": int(site_row["gfe_id"]),
        "waterbody": site_row.get("waterbody"),
        "area": site_row.get("area"),
        "lat": float(site_row["lat"]),
        "lon": float(site_row["lon"]),
        "clip_radius_m": float(radius_m),
        "clip_box_area_ha": clip_area_ha,
        "covered_area_ha": round(covered_ha, 3),
        "n_polygons": n,
        "n_forested_polygons": n_forested,
        # Land cover percentages (relative to clip_box_area_ha)
        "forest_pct": round(pct(forest_mask), 2),
        "conifer_pct": round(pct(conifer_mask), 2),
        "broadleaf_pct": round(pct(broadleaf_mask), 2),
        "mixed_pct": round(pct(mixed_mask), 2),
        "non_treed_veg_pct": round(pct(non_treed_veg_mask), 2),
        "water_pct": round(pct(water_mask), 2),
        "non_veg_land_pct": round(pct(non_veg_land_mask), 2),
        "opening_pct": round(pct(opening == "Y"), 2),
        # Forest stand metrics (area-weighted over stand_mask)
        "age_mean_w": round(_weighted_mean(age, w_stand), 2),
        "age_median": round(_unweighted_median(age, stand_mask), 2),
        "height_mean_w": round(_weighted_mean(height, w_stand), 2),
        "height_median": round(_unweighted_median(height, stand_mask), 2),
        "crown_closure_mean_w": round(_weighted_mean(cc, w_stand), 2),
        "crown_closure_median": round(_unweighted_median(cc, stand_mask), 2),
        "basal_area_mean_w": round(_weighted_mean(ba, w_stand), 2),
        "basal_area_median": round(_unweighted_median(ba, stand_mask), 2),
        "site_index_mean_w": round(_weighted_mean(si, w_stand), 2),
        "live_stems_per_ha_mean_w": round(_weighted_mean(live_stems, w_stand), 1),
        "dead_stems_per_ha_mean_w": round(_weighted_mean(dead_stems, w_stand), 2),
        "live_volume_125_mean_w": round(_weighted_mean(live_vol, w_stand), 2),
        "live_vol_spp1_125_mean_w": round(_weighted_mean(vol_spp1, w_stand), 2),
        "dead_volume_125_mean_w": round(_weighted_mean(dead_vol, w_stand), 2),
        # Dominant species & JSON shares
        "dominant_species_cd": sp_sorted[0][0] if sp_sorted else None,
        "dominant_species_pct": species_shares[sp_sorted[0][0]] if sp_sorted else float("nan"),
        "species_shares_json": json.dumps(species_shares) if species_shares else None,
        # Reference year metadata
        "ref_year_median": float(np.median(ref_valid)) if len(ref_valid) else float("nan"),
        "ref_year_min": float(np.min(ref_valid)) if len(ref_valid) else float("nan"),
        "ref_year_max": float(np.max(ref_valid)) if len(ref_valid) else float("nan"),
    }
    for k in range(1, 6):
        if len(sp_sorted) >= k:
            cd = sp_sorted[k - 1][0]
            summary[f"top_species_{k}_cd"] = cd
            summary[f"top_species_{k}_pct"] = species_shares[cd]
        else:
            summary[f"top_species_{k}_cd"] = None
            summary[f"top_species_{k}_pct"] = float("nan")
    return summary, species_rows


def process_year(
    year: int,
    zpath: Path,
    gdb_name: str,
    sites: pd.DataFrame,
    radius_m: float,
    out_dir: Path,
    overwrite: bool,
    cell_m: float,
) -> tuple[Path, Path]:
    per_year_dir = out_dir / "per_year"
    per_year_dir.mkdir(parents=True, exist_ok=True)
    sum_path = per_year_dir / f"vri_site_summary_{year}.parquet"
    spp_path = per_year_dir / f"vri_species_shares_{year}.parquet"
    if sum_path.exists() and spp_path.exists() and not overwrite:
        print(f"[{year}] Already exists, skipping ({sum_path.name}).", flush=True)
        return sum_path, spp_path

    t0 = time.time()
    vsi = f"/vsizip/{zpath}/{gdb_name}" if gdb_name else f"/vsizip/{zpath}"
    layer_name = pyogrio.list_layers(vsi)[0][0]
    info = pyogrio.read_info(vsi, layer=layer_name)
    resolved = resolve_fields(info["fields"])
    read_cols = sorted(set(resolved.values()))
    rev_map: dict[str, list[str]] = defaultdict(list)
    for canon, raw in resolved.items():
        rev_map[raw].append(canon)

    clip_area_ha = (2.0 * radius_m) ** 2 / 10_000.0
    clusters = cluster_site_indices(sites, cell_m=cell_m)
    print(
        f"[{year}] layer={layer_name} features={info['features']:,} cols={len(read_cols)} "
        f"sites={len(sites)} clusters={len(clusters)}",
        flush=True,
    )

    site_records = sites.to_dict("records")
    site_boxes = [box(r["xmin"], r["ymin"], r["xmax"], r["ymax"]) for r in site_records]

    summary_rows: list[dict] = []
    species_rows_all: list[dict] = []

    # Cache empty-result rows for sites with no intersecting polygons
    for ci, idxs in enumerate(clusters, 1):
        c_xmin = min(site_records[i]["xmin"] for i in idxs)
        c_ymin = min(site_records[i]["ymin"] for i in idxs)
        c_xmax = max(site_records[i]["xmax"] for i in idxs)
        c_ymax = max(site_records[i]["ymax"] for i in idxs)

        meta, _fids, geoms, field_data = pyogrio.raw.read(
            vsi,
            layer=layer_name,
            bbox=(c_xmin, c_ymin, c_xmax, c_ymax),
            columns=read_cols,
            read_geometry=True,
        )
        raw_cols = {name: arr for name, arr in zip(meta["fields"], field_data)}
        n_geoms = len(geoms) if geoms is not None else 0

        if n_geoms == 0:
            for i in idxs:
                srow, sps = aggregate_site(site_records[i], year, radius_m, clip_area_ha, np.array([]), {})
                summary_rows.append(srow)
                species_rows_all.extend(sps)
            continue

        # Convert WKB bytes to shapely geometries lazily only for polygons touching a site box
        from shapely import from_wkb

        poly_geoms = from_wkb(geoms)
        tree = STRtree(poly_geoms)

        for i in idxs:
            sbox = site_boxes[i]
            hit_idxs = tree.query(sbox, predicate="intersects")
            if len(hit_idxs) == 0:
                srow, sps = aggregate_site(site_records[i], year, radius_m, clip_area_ha, np.array([]), {})
                summary_rows.append(srow)
                species_rows_all.extend(sps)
                continue

            sub_geoms = poly_geoms[hit_idxs]
            # Clip each intersecting polygon to exact 3km x 3km box in EPSG:3005 metres
            clipped = np.array([g.intersection(sbox).area / 10_000.0 for g in sub_geoms], dtype=float)
            pos = clipped > 0.0
            hit_idxs = hit_idxs[pos]
            clipped = clipped[pos]
            if len(hit_idxs) == 0:
                srow, sps = aggregate_site(site_records[i], year, radius_m, clip_area_ha, np.array([]), {})
                summary_rows.append(srow)
                species_rows_all.extend(sps)
                continue

            canon_data: dict[str, np.ndarray] = {}
            for raw_name, canon_names in rev_map.items():
                arr = raw_cols[raw_name][hit_idxs]
                for c_name in canon_names:
                    canon_data[c_name] = arr

            srow, sps = aggregate_site(site_records[i], year, radius_m, clip_area_ha, clipped, canon_data)
            summary_rows.append(srow)
            species_rows_all.extend(sps)

        if ci % 10 == 0 or ci == len(clusters):
            print(
                f"[{year}] cluster {ci}/{len(clusters)} ({len(summary_rows)}/{len(sites)} sites, {time.time()-t0:.1f}s)",
                flush=True,
            )

    sum_df = pd.DataFrame(summary_rows).sort_values(["year", "gfe_id"]).reset_index(drop=True)
    spp_df = pd.DataFrame(
        species_rows_all,
        columns=["year", "gfe_id", "species_cd", "species_share_pct", "contrib_area_ha"],
    ).sort_values(["year", "gfe_id", "species_share_pct"], ascending=[True, True, False]).reset_index(drop=True)

    # Atomic writes via temp files
    tmp_sum = sum_path.with_suffix(".tmp.parquet")
    tmp_spp = spp_path.with_suffix(".tmp.parquet")
    sum_df.to_parquet(tmp_sum, index=False)
    spp_df.to_parquet(tmp_spp, index=False)
    tmp_sum.replace(sum_path)
    tmp_spp.replace(spp_path)

    print(
        f"[{year}] DONE in {time.time()-t0:.1f}s -> {len(sum_df)} sites, "
        f"{len(spp_df)} species rows saved to {sum_path.name}",
        flush=True,
    )
    return sum_path, spp_path


def combine_outputs(out_dir: Path) -> None:
    per_year_dir = out_dir / "per_year"
    sum_files = sorted(per_year_dir.glob("vri_site_summary_*.parquet"))
    spp_files = sorted(per_year_dir.glob("vri_species_shares_*.parquet"))
    if sum_files:
        sum_all = pd.concat([pd.read_parquet(f) for f in sum_files], ignore_index=True)
        sum_all = sum_all.sort_values(["year", "gfe_id"]).reset_index(drop=True)
        sum_all.to_parquet(out_dir / "vri_site_summary_all_years.parquet", index=False)
        sum_all.to_csv(out_dir / "vri_site_summary_all_years.csv", index=False)
        print(f"Combined summary: {len(sum_all):,} rows across {sum_all['year'].nunique()} year(s)")
    if spp_files:
        spp_all = pd.concat([pd.read_parquet(f) for f in spp_files], ignore_index=True)
        spp_all = spp_all.sort_values(
            ["year", "gfe_id", "species_share_pct"], ascending=[True, True, False]
        ).reset_index(drop=True)
        spp_all.to_parquet(out_dir / "vri_species_shares_all_years.parquet", index=False)
        print(f"Combined species shares: {len(spp_all):,} rows")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vri-root", type=Path, default=Path("data/veletation-new"))
    parser.add_argument("--sites", type=Path, default=Path("cleandata/rivers.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/vegetation-new"))
    parser.add_argument("--years", default="all", help="Years to process: 'all', '2024', '2020-2024', or '2007,2024'")
    parser.add_argument("--radius-m", type=float, default=1500.0, help="Half-side of square clip box in metres (default 1500 -> 3x3 km)")
    parser.add_argument("--cell-m", type=float, default=100_000.0, help="Spatial clustering grid size in metres for batched zip reads")
    parser.add_argument("--max-sites", type=int, default=None, help="Limit number of sites (for smoke testing)")
    parser.add_argument("--overwrite", action="store_true", help="Recompute years whose parquet output already exists")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    archives = discover_r1_archives(args.vri_root)
    if not archives:
        print(f"No R1_POLY zip archives found under {args.vri_root}", file=sys.stderr)
        return 1

    years = parse_years(args.years, sorted(archives.keys(), reverse=True))
    if not years:
        print(f"No matching years for '{args.years}' (available: {sorted(archives.keys())})", file=sys.stderr)
        return 1

    sites = load_sites(args.sites, args.radius_m, args.max_sites)
    print(f"Loaded {len(sites)} salmon sites with coordinates; processing {len(years)} year(s): {years}", flush=True)

    for year in years:
        zpath, gdb_name = archives[year]
        process_year(
            year=year,
            zpath=zpath,
            gdb_name=gdb_name,
            sites=sites,
            radius_m=args.radius_m,
            out_dir=args.out_dir,
            overwrite=args.overwrite,
            cell_m=args.cell_m,
        )

    combine_outputs(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
