#!/usr/bin/env python3
"""Grid of sample points inside each salmon site's 3 km x 3 km VRI summary box (EPSG:3005).

5 x 5 points at 600 m spacing (cell centres), so each point stands for 36 ha of the 900 ha box.
sample_id = gfe_id * 100 + k keeps the column names the extraction scripts expect.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "vegetationtraining" / "salmon_sites"
N, STEP = 5, 600.0

sites = (pd.read_parquet(ROOT / "data/vegetation-new/vri_site_summary_all_years.parquet", columns=["gfe_id", "waterbody", "area", "lat", "lon"])
         .drop_duplicates("gfe_id").sort_values("gfe_id").reset_index(drop=True))
fwd = Transformer.from_crs(4326, 3005, always_xy=True)
inv = Transformer.from_crs(3005, 4326, always_xy=True)
x0, y0 = fwd.transform(sites.lon.to_numpy(), sites.lat.to_numpy())
off = (np.arange(N) - (N - 1) / 2) * STEP
gx, gy = np.meshgrid(off, off)
gx, gy = gx.ravel(), gy.ravel()
rows = []
for i, s in sites.iterrows():
    x, y = x0[i] + gx, y0[i] + gy
    lon, lat = inv.transform(x, y)
    rows.append(pd.DataFrame({"sample_id": int(s.gfe_id) * 100 + np.arange(N * N), "gfe_id": int(s.gfe_id), "k": np.arange(N * N),
                              "lon": lon, "lat": lat, "x_3005": x, "y_3005": y}))
pts = pd.concat(rows, ignore_index=True)
OUT.mkdir(parents=True, exist_ok=True)
pts.to_parquet(OUT / "site_points.parquet", index=False)
sites.to_parquet(OUT / "sites.parquet", index=False)
print(len(sites), "sites,", len(pts), "points ->", OUT / "site_points.parquet")
