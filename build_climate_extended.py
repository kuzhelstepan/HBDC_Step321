"""Extend the Daymet climate features back to 1984 (needs daily data from Oct 1981).

The existing cache (cleandata/daymet_daily_cache) starts in Oct 1999. The earlier segment is fetched into
cleandata/daymet_daily_cache_pre2000 and joined to it per river, so the thresholds and drought z-scores are
computed on one continuous 1981-2024 series. Writes cleandata/climate_features_1984_2024.parquet; existing
files are not modified.
"""
from pathlib import Path

import pandas as pd

from weather_features import fetch_rivers, river_year_features

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "cleandata" / "daymet_daily_cache"
NEW = ROOT / "cleandata" / "daymet_daily_cache_pre2000"
NEW.mkdir(exist_ok=True)

clim = pd.read_parquet(ROOT / "cleandata" / "climate_features_all.parquet", columns=["gfe_id"])
rivers = pd.read_parquet(ROOT / "cleandata" / "rivers.parquet", columns=["gfe_id", "lat", "lon"])
rivers = rivers[rivers.gfe_id.isin(set(clim.gfe_id)) & rivers.lat.notna()].reset_index(drop=True)
print(len(rivers), "rivers with existing climate")

fetch_rivers(rivers, NEW, "1981-10-01", "1999-09-30", max_workers=4)

parts = []
for r in rivers.itertuples():
    a, b = NEW / f"{r.gfe_id}.parquet", OLD / f"{r.gfe_id}.parquet"
    if not (a.exists() and b.exists()):
        continue
    daily = pd.concat([pd.read_parquet(a), pd.read_parquet(b)]).drop_duplicates("date").sort_values("date")
    t = river_year_features(daily, r.lat)
    t.insert(0, "gfe_id", r.gfe_id)
    parts.append(t[t.year.between(1984, 2024)])
out = pd.concat(parts, ignore_index=True)
assert not out.duplicated(["gfe_id", "year"]).any()
out.to_parquet(ROOT / "cleandata" / "climate_features_1984_2024.parquet", index=False)
print("climate features:", out.shape, out.gfe_id.nunique(), "rivers", out.year.min(), out.year.max())
