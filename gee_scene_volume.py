"""Counts the Landsat C2 L2 scenes (June-September, 1984-2024) that Earth Engine composited for each point set, using the same
sensor rules as vegetationtraining/extract_landsat_features.py. Read-only metadata queries; writes reports/data_volume/landsat_scenes.json."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import pandas as pd

from vegetationtraining.extract_landsat_features import COLS, GEE_PROJECT, KEY_FILE, init_ee

ROOT = Path(__file__).resolve().parent
V = ROOT / "vegetationtraining"
OUT = ROOT / "reports" / "data_volume"
OUT.mkdir(exist_ok=True)
BANDS_READ = 7  # six surface-reflectance bands + QA_PIXEL
init_ee(ROOT / KEY_FILE, GEE_PROJECT)


def sensors(year):
    s = ["LC08", "LC09"] if year >= 2013 else ["LE07", "LT05"] if year >= 2012 else ["LT05", "LE07"] if year >= 1999 else ["LT05"]
    return [k for k in s if COLS[k][1] <= year <= COLS[k][2]]


def col(k, year):
    return ee.ImageCollection(COLS[k][0]).filterDate(f"{year}-06-01", f"{year}-10-01")


def path_rows(pts, chunk=2500):
    pts = pts.sort_values("lon")
    chunks = [pts.iloc[i:i + chunk] for i in range(0, len(pts), chunk)]

    def one(c):
        g = ee.Geometry.MultiPoint(c[["lon", "lat"]].values.tolist())
        cc = col("LC08", 2015).filterBounds(g)
        return set(zip(cc.aggregate_array("WRS_PATH").getInfo(), cc.aggregate_array("WRS_ROW").getInfo()))

    with ThreadPoolExecutor(6) as ex:
        return sorted(set().union(*ex.map(one, chunks)))


def scenes_per_year(prs):
    flt = ee.Filter.Or(*[ee.Filter.And(ee.Filter.eq("WRS_PATH", p), ee.Filter.eq("WRS_ROW", r)) for p, r in prs])
    jobs = [(y, k) for y in range(1984, 2025) for k in sensors(y)]
    with ThreadPoolExecutor(6) as ex:
        n = list(ex.map(lambda j: col(j[1], j[0]).filter(flt).size().getInfo(), jobs))
    return [{"year": y, "sensor": k, "scenes": c} for (y, k), c in zip(jobs, n)]


def scene_px():
    out = {}
    for k in COLS:
        im = ee.Image(col(k, 2022 if k == "LC09" else 2015 if k != "LT05" else 2005).first())
        b = [x for x in im.getInfo()["bands"] if x["id"] == COLS[k][3][0]][0]
        out[k] = int(b["dimensions"][0] * b["dimensions"][1])
    return out


px = scene_px()
sets = {
    "site_ring": pd.concat([pd.read_parquet(V / "salmon_sites" / "site_points.parquet", columns=["lon", "lat"]), pd.read_parquet(V / "salmon_sites" / "ring_points.parquet", columns=["lon", "lat"])]),
    "polygons_sites": pd.concat([pd.read_parquet(V / "sample_50k_polygons.parquet", columns=["lon", "lat"]), pd.read_parquet(V / "salmon_sites" / "site_points.parquet", columns=["lon", "lat"])]),
}
res = {"pixels_per_scene": px, "bands_read": BANDS_READ, "bytes_per_pixel": 2}
for name, pts in sets.items():
    prs = path_rows(pts)
    rows = scenes_per_year(prs)
    n = sum(r["scenes"] for r in rows)
    raw = sum(r["scenes"] * px[r["sensor"]] for r in rows) * BANDS_READ * 2
    res[name] = {"points": len(pts), "path_rows": len(prs), "scenes": n, "uncompressed_bytes": raw, "by_year": rows}
    print(name, len(prs), "path/rows", n, "scenes", f"{raw / 1e12:.2f} TB")
(OUT / "landsat_scenes.json").write_text(json.dumps(res, indent=1))
