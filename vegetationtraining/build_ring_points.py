#!/usr/bin/env python3
"""Two rings (60 m and 120 m radius, 8 directions each) around every salmon site coordinate, in EPSG:3005.

Stream-edge sample for the riparian greenness experiment. sample_id = gfe_id * 1000 + j keeps the column names the
Landsat extraction script expects and cannot collide with the 3 km grid ids (gfe_id * 100 + k).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "vegetationtraining" / "salmon_sites"
sites = pd.read_parquet(OUT / "sites.parquet")
fwd, inv = Transformer.from_crs(4326, 3005, always_xy=True), Transformer.from_crs(3005, 4326, always_xy=True)
x0, y0 = fwd.transform(sites.lon.to_numpy(), sites.lat.to_numpy())
ang = np.radians(np.arange(8) * 45.0)
offs = [(r * np.cos(ang), r * np.sin(ang)) for r in (60.0, 120.0)]
dx = np.concatenate([o[0] for o in offs])
dy = np.concatenate([o[1] for o in offs])
rad = np.repeat([60, 120], 8)
rows = []
for i, s in sites.iterrows():
    x, y = x0[i] + dx, y0[i] + dy
    lon, lat = inv.transform(x, y)
    rows.append(pd.DataFrame({"sample_id": int(s.gfe_id) * 1000 + np.arange(16), "gfe_id": int(s.gfe_id), "j": np.arange(16),
                              "radius_m": rad, "lon": lon, "lat": lat, "x_3005": x, "y_3005": y}))
pts = pd.concat(rows, ignore_index=True)
pts.to_parquet(OUT / "ring_points.parquet", index=False)
print(len(sites), "sites,", len(pts), "ring points")
