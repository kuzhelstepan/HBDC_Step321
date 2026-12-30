"""Download GBIF bear occurrences in BC and keep those inside the 3 km salmon-site tiles."""
import requests, pandas as pd, numpy as np, time
rows = []
for sp in ("Ursus arctos", "Ursus americanus"):
    off = 0
    while True:
        r = requests.get("https://api.gbif.org/v1/occurrence/search", params=dict(scientificName=sp, country="CA", stateProvince="British Columbia",
                         hasCoordinate="true", hasGeospatialIssue="false", limit=300, offset=off), timeout=60).json()
        for o in r["results"]:
            rows.append(dict(species=sp, lat=o["decimalLatitude"], lon=o["decimalLongitude"], year=o.get("year"), month=o.get("month"),
                             unc=o.get("coordinateUncertaintyInMeters"), basis=o.get("basisOfRecord"), dataset=o.get("datasetName") or o.get("datasetKey"),
                             key=o["key"]))
        off += 300
        if r["endOfRecords"] or off > 12000: break
        time.sleep(0.2)
g = pd.DataFrame(rows).drop_duplicates("key"); g.to_parquet("reports/llm_bear_pilot/gbif_bears_bc.parquet"); print(len(g), g.species.value_counts().to_dict())
m = pd.read_parquet("cleandata/images_metadata.parquet").drop_duplicates("gfe_id")[["gfe_id", "waterbody", "lat", "lon", "bbox_west", "bbox_south", "bbox_east", "bbox_north"]]
hits = []
for r in m.itertuples():
    s = g[(g.lon.between(r.bbox_west, r.bbox_east)) & (g.lat.between(r.bbox_south, r.bbox_north))]
    for o in s.itertuples(): hits.append(dict(gfe_id=r.gfe_id, waterbody=r.waterbody, **{k: getattr(o, k) for k in ("species", "lat", "lon", "year", "month", "unc", "basis", "dataset")}))
h = pd.DataFrame(hits); h.to_parquet("reports/llm_bear_pilot/bear_obs_in_tiles.parquet")
print("obs inside 3 km tiles:", len(h), "| tiles with >=1:", h.gfe_id.nunique() if len(h) else 0)
if len(h):
    print("Aug-Nov:", h.month.between(8, 11).sum(), "| unc<=100m or null:", (h.unc.fillna(0) <= 100).sum())
    print(h.groupby("gfe_id").size().sort_values(ascending=False).head(12)); print(h.basis.value_counts().to_dict())
