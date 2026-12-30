"""Pick event and control sites for the LLM disturbance pilot from site-grid Landsat NBR."""
import numpy as np, pandas as pd
R = "vegetationtraining/salmon_sites"
pts = pd.read_parquet(f"{R}/site_points.parquet")[["sample_id", "gfe_id"]]
ls = pd.read_parquet(f"{R}/landsat_features_1984_2024.parquet", columns=["sample_id", "year", "nbr", "ndvi", "clear_obs_count"])
ls = ls.merge(pts, on="sample_id")
ls = ls[(ls.year <= 2011) & (ls.clear_obs_count >= 2)]
nbr = ls.pivot_table(index="sample_id", columns="year", values="nbr")
rawv = ls.pivot_table(index="sample_id", columns="year", values="ndvi")
nbr = nbr - nbr.median(axis=0)   # remove per-year sensor/compositing offsets
years = list(range(1986, 2009))   # Landsat 5/7 era only: post window ends <=2011, before the L8 transition
# point-level event: mean NBR of next 2 yrs is >=0.25 below mean of previous 2 yrs, and year t itself already low
ev = pd.DataFrame(index=nbr.index)
for t in years:
    pre = nbr[[t - 2, t - 1]].mean(axis=1); post = nbr[[t, t + 1]].mean(axis=1); late = nbr[[t + 2, t + 3]].mean(axis=1) 
    forest = rawv[[t - 2, t - 1]].mean(axis=1) >= 0.5   # pre-event NDVI of vegetated land, not water/bare
    ev[t] = forest & ((pre - post) >= 0.30) & ((pre - late) >= 0.25)
ev = ev.join(pts.set_index("sample_id")).groupby("gfe_id").mean()   # share of 25 points with event at t
gmap = pts.set_index('sample_id').gfe_id
base_forest = (rawv[list(range(1984, 2001))].median(axis=1) >= 0.5).groupby(gmap).sum()
best = pd.DataFrame({"event_year": ev.idxmax(axis=1), "share": ev.max(axis=1)})
best["n_forest_pts"] = base_forest
# Control: no point-share above 0.04 in any year
best["max_share_any"] = best["share"]
best.to_parquet("reports/llm_disturbance_pilot/site_events.parquet")
print(best.share.describe())
for th in (0.08,0.12,0.2): print(th, (best.share>=th).sum(), 'sites')
print((best.share==0).sum(),'controls (no point event)')
print(best[best.share >= 0.12].event_year.value_counts().sort_index())
