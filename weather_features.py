"""Ecological climate features per river and year from daily Daymet V4 (1 km, NASA/ORNL), with lags.

Daily tmax, tmin, prcp and snow water equivalent (swe) are fetched at each river's own coordinates from the Daymet
single-pixel API (no key, no quota worth mentioning) and cached per river in cleandata/daymet_daily_cache/.

Daymet drops Dec 31 in leap years; that day is filled (temperature and swe carried forward, prcp = 0) so every
window has its full length. ET0 is estimated with Hargreaves-Samani from tmax, tmin and latitude.

All feature columns start with `clim_`. Every base feature except elevation also gets `_lag1` (previous year) and
`_roll3` (mean of years t-2..t).
"""
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API_URL = "https://daymet.ornl.gov/single-pixel/api/data"
VARS = "tmax,tmin,prcp,swe"
MAX_TRIES = 5


def fetch_window(years):
    """Daily date range needed for the given years: from Oct three years before the first year (the snow-year start
    of the 3-year rolling mean of its first year) to the end of the last year."""
    return f"{int(min(years)) - 3}-10-01", f"{int(max(years))}-12-31"


def _covers(path, start, end):
    if not path.exists():
        return False
    t = pd.read_parquet(path, columns=["date"]).date
    return t.min() <= pd.Timestamp(start) and t.max() >= pd.Timestamp(end) - pd.Timedelta(days=1)


def _fetch_one(lat, lon, start, end):
    """One river's daily Daymet series (columns date, tmax, tmin, prcp, swe, elevation_m), or None if the point is outside Daymet."""
    for attempt in range(1, MAX_TRIES + 1):
        try:
            r = requests.get(API_URL, params=dict(lat=lat, lon=lon, vars=VARS, start=start, end=end, format="csv"), timeout=180)
            if r.status_code == 400:
                return None
            if r.status_code == 200:
                lines = r.text.splitlines()
                i = next(k for k, l in enumerate(lines) if l.startswith("year,yday"))
                elev = next((float(l.split(":")[1].split()[0]) for l in lines[:i] if l.startswith("Elevation:")), np.nan)
                d = pd.read_csv(io.StringIO("\n".join(lines[i:])))
                d.columns = ["year", "yday", "prcp", "swe", "tmax", "tmin"]
                d.insert(0, "date", pd.to_datetime(d.year.astype(str) + "-01-01") + pd.to_timedelta(d.yday - 1, unit="D"))
                d["elevation_m"] = elev
                return d.drop(columns=["year", "yday"])
        except (requests.RequestException, StopIteration, ValueError):
            pass
        if attempt == MAX_TRIES:
            raise RuntimeError(f"Daymet request failed for lat={lat} lon={lon}")
        time.sleep(min(60, 3 * 2 ** attempt) + random.random() * 2)


def fetch_rivers(rivers, cache_dir, start, end, max_workers=4):
    """Download daily Daymet for rivers (DataFrame: gfe_id, lat, lon) whose cache does not cover start..end.
    Rivers outside the Daymet domain get an empty `<gfe_id>.nodata` marker so they are not retried. Returns the number fetched."""
    todo = [r for r in rivers.itertuples()
            if not _covers(cache_dir / f"{r.gfe_id}.parquet", start, end) and not (cache_dir / f"{r.gfe_id}.nodata").exists()]
    print(f"{len(rivers) - len(todo)} of {len(rivers)} rivers cached for {start}..{end}, {len(todo)} to fetch")
    t0 = time.time()

    def work(r):
        d = _fetch_one(r.lat, r.lon, start, end)
        if d is None:
            (cache_dir / f"{r.gfe_id}.nodata").touch()
            return
        tmp = cache_dir / f"{r.gfe_id}.tmp"
        d.to_parquet(tmp, index=False)
        tmp.replace(cache_dir / f"{r.gfe_id}.parquet")

    with ThreadPoolExecutor(max_workers) as ex:
        for i, _ in enumerate(ex.map(work, todo), 1):
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} rivers ({time.time() - t0:,.0f} s)")
    return len(todo)


def _longest_run(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def _hargreaves_et0(date, tmean, tmax, tmin, lat):
    """Daily reference evapotranspiration in mm/day (Hargreaves-Samani)."""
    phi = np.radians(lat)
    j = date.dt.dayofyear.to_numpy()
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)
    delta = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    ra = (24 * 60 / np.pi) * 0.082 * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    return 0.0023 * 0.408 * ra * (tmean + 17.8) * np.sqrt(np.clip(tmax - tmin, 0, None))


def river_year_features(daily, lat):
    """One row per calendar year of climate features from one river's daily Daymet series; incomplete windows give NaN."""
    d = daily.sort_values("date").set_index("date")
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="D"))
    d[["tmax", "tmin", "swe", "elevation_m"]] = d[["tmax", "tmin", "swe", "elevation_m"]].ffill(limit=1)   # Dec 31 of leap years
    d["prcp"] = d["prcp"].fillna(0)
    d = d.rename(columns={"prcp": "pr"}).rename_axis("date").reset_index()
    d["tmean"] = (d.tmax + d.tmin) / 2
    d["year"], d["month"] = d.date.dt.year, d.date.dt.month
    d["et0"] = _hargreaves_et0(d.date, d.tmean, d.tmax, d.tmin, lat)
    d["rain"] = d.pr.where(d.tmean > 0, 0)
    d["new_snow"] = d.swe.diff().clip(lower=0).fillna(0)          # mm water equivalent added to the snowpack
    d["pr3"] = d.pr.rolling(3).sum()
    d["pr30"] = d.pr.rolling(30).sum()
    d["wyear"] = d.year + (d.month == 12)            # winter Dec(t-1)..Feb(t) belongs to year t
    d["syear"] = d.year + (d.month >= 11)            # rain-on-snow season Nov(t-1)..Apr(t) belongs to year t
    d["hyear"] = d.year + (d.month >= 10)            # hydrological year Oct(t-1)..Sep(t)

    heat_thr = d.loc[d.month.between(6, 9), "tmax"].quantile(0.95)
    rain_thr = d.pr[d.pr >= 1].quantile(0.95)
    d["gdd5"] = (d.tmean - 5).clip(lower=0)
    d["freeze_thaw"] = ((d.tmin < 0) & (d.tmax > 0)).astype(float)
    d["snow_cover"] = (d.swe >= 1).astype(float)
    d["hot"] = (d.tmax >= heat_thr).astype(float)
    d["extreme_rain"] = (d.pr >= rain_thr).astype(float)
    d["ros"] = ((d.rain >= 5) & (d.swe >= 5)).astype(float)
    d["dry"] = d.pr < 1

    def win(mask, key, col, fn, min_days):
        g = d[mask].groupby(key)[col]
        out = g.agg(fn)
        out[g.count() < min_days] = np.nan
        out.index.name = "year"
        return out

    grow, win_m, whole = d.month.between(6, 9), d.month.isin([12, 1, 2]), d.month.between(1, 12)
    f = pd.DataFrame(index=pd.RangeIndex(d.year.min(), d.year.max() + 1, name="year"))
    f["clim_grow_temp_mean_c"] = win(grow, d.year, "tmean", "mean", 122)
    f["clim_gdd5"] = win(d.month.between(4, 10), d.year, "gdd5", "sum", 214)
    f["clim_winter_temp_mean_c"] = win(win_m, d.wyear, "tmean", "mean", 90)
    f["clim_winter_temp_min_c"] = win(win_m, d.wyear, "tmin", "min", 90)
    f["clim_freeze_thaw_days"] = win(win_m, d.wyear, "freeze_thaw", "sum", 90)
    f["clim_grow_precip_mm"] = win(grow, d.year, "pr", "sum", 122)
    f["clim_winter_precip_mm"] = win(win_m, d.wyear, "pr", "sum", 90)
    f["clim_extreme_rain_days"] = win(whole, d.year, "extreme_rain", "sum", 365)
    f["clim_max_1day_precip_mm"] = win(whole, d.year, "pr", "max", 365)
    f["clim_winter_snowfall_mm"] = win(win_m, d.wyear, "new_snow", "sum", 90)
    f["clim_snow_cover_days"] = win(whole, d.hyear, "snow_cover", "sum", 365)
    f["clim_max_swe_mm"] = win(whole, d.hyear, "swe", "max", 365)
    f["clim_grow_water_balance_mm"] = f["clim_grow_precip_mm"] - win(grow, d.year, "et0", "sum", 122)
    wb = f["clim_grow_water_balance_mm"]
    f["clim_grow_drought_z"] = (wb - wb.mean()) / wb.std()
    dry_run = d[grow].groupby("year").apply(lambda s: _longest_run(s.dry.to_numpy()), include_groups=False)
    dry_run[d[grow].groupby("year").tmean.count() < 122] = np.nan
    f["clim_dry_run_max_days"] = dry_run
    monthly = d.groupby(["year", "month"]).tmean.mean().unstack()
    f["clim_annual_temp_range_c"] = (monthly.max(axis=1) - monthly.min(axis=1)).where(d.groupby("year").tmean.count() >= 365)
    f["clim_hot_days"] = win(grow, d.year, "hot", "sum", 122)
    f["clim_rain_on_snow_days"] = win(d.month.isin([11, 12, 1, 2, 3, 4]), d.syear, "ros", "sum", 181)
    f["clim_autumn_max_3day_rain_mm"] = win(d.month.between(9, 11), d.year, "pr3", "max", 91)
    f["clim_summer_min_30day_precip_mm"] = win(d.month.between(7, 9), d.year, "pr30", "min", 92)

    base = list(f.columns)
    lag1 = f[base].shift(1).add_suffix("_lag1")
    roll3 = f[base].rolling(3, min_periods=3).mean().add_suffix("_roll3")
    out = pd.concat([f, lag1, roll3], axis=1).reset_index()
    out.insert(1, "clim_elevation_m", d.elevation_m.iloc[0])
    return out


def build_climate_features(gfe_years, root, max_workers=4):
    """Return one row per (gfe_id, year) with clim_* features for the rivers and years in gfe_years (DataFrame with
    gfe_id, year; e.g. df_middle_rivers), downloading missing rivers first. Only the years present are fetched."""
    root = Path(root)
    cache = root / "cleandata" / "daymet_daily_cache"
    cache.mkdir(exist_ok=True)
    rivers = pd.read_parquet(root / "cleandata" / "rivers.parquet", columns=["gfe_id", "lat", "lon"])
    rivers = rivers[rivers.gfe_id.isin(set(gfe_years["gfe_id"])) & rivers.lat.notna()].reset_index(drop=True)
    start, end = fetch_window(gfe_years["year"])

    fetch_rivers(rivers, cache, start, end, max_workers)
    parts = []
    for r in rivers.itertuples():
        p = cache / f"{r.gfe_id}.parquet"
        if _covers(p, start, end):
            t = river_year_features(pd.read_parquet(p), r.lat)
            t.insert(0, "gfe_id", r.gfe_id)
            parts.append(t)
    n_nodata = len(list(cache.glob("*.nodata")))
    print(f"rivers with Daymet climate: {len(parts)}/{len(rivers)} ({n_nodata} outside the Daymet domain)")
    if not parts:
        return pd.DataFrame(columns=["gfe_id", "year"])
    out = pd.concat(parts, ignore_index=True)
    assert not out.duplicated(["gfe_id", "year"]).any()
    return out[out.year.isin(set(gfe_years["year"]))].reset_index(drop=True)
