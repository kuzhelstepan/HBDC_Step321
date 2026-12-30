"""Writes reports/figures/poster_bc_map.pdf: the outline of British Columbia (Natural Earth 1:50m, public domain) in BC Albers (EPSG:3005)
plus the salmon census sites as dots (vector, transparent) for the poster title banner. Needs the Natural Earth shapefile in /tmp/ne (see NE_URL)."""
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shapefile
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform

NE_URL = "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_1_states_provinces.zip"
ROOT = Path(__file__).resolve().parent
TMP = Path("/tmp/ne")
HEIGHT_MM = 88.0


def load_bc():
    shp = TMP / "ne_50m_admin_1_states_provinces.shp"
    if not shp.exists():
        TMP.mkdir(exist_ok=True)
        urllib.request.urlretrieve(NE_URL, TMP / "ne50.zip")
        zipfile.ZipFile(TMP / "ne50.zip").extractall(TMP)
    for sr in shapefile.Reader(str(shp)).shapeRecords():
        if sr.record.as_dict().get("name") == "British Columbia":
            return shape(sr.shape.__geo_interface__)
    raise SystemExit("British Columbia not found")


bc = load_bc()
to_albers = Transformer.from_crs(4326, 3005, always_xy=True).transform
g = transform(to_albers, bc).simplify(2500)
polys = [p for p in (g.geoms if hasattr(g, "geoms") else [g]) if p.area > 400e6]
minx, miny, maxx, maxy = g.bounds
sites = pd.read_parquet(ROOT / "vegetationtraining" / "salmon_sites" / "sites.parquet", columns=["lon", "lat"])
sx, sy = to_albers(sites.lon.to_numpy(), sites.lat.to_numpy())

NAVY, CRIMSON = "#1b365d", "#8b1e24"
fig = plt.figure(figsize=((maxx - minx) / (maxy - miny) * 3.4, 3.4))
ax = fig.add_axes([0, 0, 1, 1])
for p in polys:
    ax.fill(*p.exterior.xy, facecolor="#dfe4ec", edgecolor=NAVY, linewidth=1.3, joinstyle="round")
ax.scatter(sx, sy, s=1.6, color=CRIMSON, linewidths=0)
ax.set_xlim(minx, maxx), ax.set_ylim(miny, maxy), ax.set_aspect("equal"), ax.axis("off")
fig.savefig(ROOT / "reports" / "figures" / "poster_bc_map.pdf", transparent=True)
print(len(polys), "polygons;", len(sites), "sites")
