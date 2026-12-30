"""Row counts and on-disk sizes of the input files a report reads; used so the reports state the data volume from the files themselves."""
import glob
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
V = "vegetationtraining"

EXP4 = [
    ("NuSEDS escapement records (cleaned, all species)", ["cleandata/salmon_clean.parquet"]),
    ("River length and area tables", ["cleandata/river_length_site.parquet", "cleandata/rivers.parquet"]),
    ("Landsat at the stream-edge points, 1984--2024", [f"{V}/salmon_sites/ring/landsat_tabular/*.parquet"]),
    ("Landsat at the 25-point site grids, 1984--2024 (outer 16 points used)", [f"{V}/salmon_sites/landsat_tabular/*.parquet"]),
    ("Growing-season climate, site-years", ["cleandata/climate_features_1984_2024.parquet"]),
    ("Extended vegetation-inventory site summaries", [f"{V}/runs/salmon_sites_v1/sites/vri_site_summary_extended_1984_2024.parquet"]),
]

HINDCAST = [
    ("50,000 sampled polygon points", [f"{V}/sample_50k_polygons.parquet"]),
    ("Landsat at the 50,000 points, 1984--2024", [f"{V}/landsat_tabular/*.parquet"]),
    ("VRI labels at the 50,000 points, 2002--2024", [f"{V}/vri_labels_per_year/*.parquet"]),
    ("Landsat at the 25-point site grids, 1984--2024", [f"{V}/salmon_sites/landsat_tabular/*.parquet"]),
    ("VRI labels at the site grids, 2002--2024", [f"{V}/salmon_sites/vri_labels_per_year/*.parquet"]),
    ("Official VRI site summaries, 2002--2024", ["data/vegetation-new/vri_site_summary_all_years.parquet"]),
    ("Growing-season climate, site-years", ["cleandata/climate_features_1984_2024.parquet"]),
    ("NuSEDS escapement records (cleaned, all species)", ["cleandata/salmon_clean.parquet"]),
    ("Experiment tables (original, extended, carried-flat panels)", [
        "cleandata/experiment_table.parquet", "reports/archive/experiment_all_rivers_2026-12-28/experiment_table.parquet",
        "reports/experiment_hindcast/experiment_table.parquet", "reports/experiment_all_rivers_hindcast/experiment_table.parquet",
        "reports/experiment_carried/experiment_table.parquet"]),
]


def volume(sources):
    """Return (rows of [label, records, MB], total records, total MB)."""
    out = []
    for label, pats in sources:
        files = sorted({f for p in pats for f in glob.glob(str(ROOT / p))})
        assert files, label
        out.append([label, sum(pq.ParquetFile(f).metadata.num_rows for f in files), sum(Path(f).stat().st_size for f in files) / 1e6])
    return out, sum(r[1] for r in out), sum(r[2] for r in out)


def th(x, d=0):
    return f"{x:,.{d}f}".replace(",", "{,}")


def latex_rows(rows):
    return "\n".join(f"{lab} & {th(n)} & {th(mb, 1)} \\\\" for lab, n, mb in rows)


def tex_fields(sources):
    rows, n, mb = volume(sources)
    return {"VOL_ROWS": latex_rows(rows), "VOL_N": th(n), "VOL_MB": th(mb), "VOL_TOTMB": th(mb, 1), "VOL_GB": f"{mb / 1000:.2f}", "VOL_M": f"{n / 1e6:.1f}"}


# ---------------------------------------------------------------- raw sources behind the tables
def _dir_bytes(paths):
    n = b = 0
    for p in paths:
        p = ROOT / p
        if p.is_file():
            n, b = n + 1, b + p.stat().st_size
        else:
            for dp, _, fs in __import__("os").walk(p):
                for f in fs:
                    n, b = n + 1, b + (Path(dp) / f).stat().st_size
    return n, b


RAW_COMMON = [
    ("Annual VRI geodatabases, 2002--2024", ["data/veletation-new"]),
    ("NuSEDS workbooks and census-site tables", ["data/All Areas NuSEDS_20260601.xlsx", "data/Fraser and BC Interior NuSEDS_20251014.xlsx",
                                                  "data/Johnstone Strait and Strait of Georgia NuSEDS_20260601.xlsx", "data/North and Central Coast NuSEDS_20260601.xlsx",
                                                  "data/Conservation Unit Census Sites_20250528.csv", "data/SEN Join CU Data_20251103.zip"]),
    ("Daymet daily climate downloads, 1981--2024, per river", ["cleandata/daymet_daily_cache", "cleandata/daymet_daily_cache_pre2000"]),
]


def raw_fields(landsat_key, tables):
    """Local raw sources plus the Landsat scene count from reports/data_volume/landsat_scenes.json (processed in Earth Engine, not stored)."""
    import json
    ls = json.loads((ROOT / "reports" / "data_volume" / "landsat_scenes.json").read_text())[landsat_key]
    rows = [(lab, *_dir_bytes(paths)) for lab, paths in RAW_COMMON]
    out = [f"{lab} & {th(n)} files & {th(b / 1e9, 1)} \\\\" for lab, n, b in rows]
    tot = sum(b for *_, b in rows)
    stored = tot + sum(r[2] for r in volume(tables)[0]) * 1e6
    return {"RAW_ROWS": "\n".join(out), "RAW_TOT_GB": th(tot / 1e9, 0), "RAW_VRI_GB": th(rows[0][2] / 1e9, 0), "STORED_GB": th(stored / 1e9, 0),
            "RAW_LS_N": th(ls["scenes"]), "RAW_LS_PR": ls["path_rows"]}
