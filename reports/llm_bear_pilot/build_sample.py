"""Pilot sample: tiles with >=2 salmon-season (Aug-Nov) bear observations vs area-matched tiles with none."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
o = pd.read_parquet("reports/llm_bear_pilot/bear_obs_in_tiles.parquet")
q = o[o.month.between(8, 11) & (o.unc.isna() | (o.unc <= 150))]
cnt = q.groupby("gfe_id").size()
riv = pd.read_parquet("cleandata/rivers.parquet")[["gfe_id", "waterbody", "area", "total_escapement"]]
m = pd.read_parquet("cleandata/images_metadata.parquet")
m = m[(m.status == "downloaded") & m.image_path.notna()].copy(); m["d"] = (m.analysis_yr - 2020).abs()
img = m.sort_values("d").drop_duplicates("gfe_id").set_index("gfe_id")[["image_path", "analysis_yr", "bbox_west", "bbox_south", "bbox_east", "bbox_north"]]
pos = riv[riv.gfe_id.isin(cnt[cnt >= 2].index) & riv.gfe_id.isin(img.index)].copy()
pos["n_obs"] = pos.gfe_id.map(cnt)
pos = pos.sample(frac=1, random_state=1).groupby("waterbody").head(2).head(30)
allobs = set(o.gfe_id); ctrl_pool = riv[~riv.gfe_id.isin(allobs) & riv.gfe_id.isin(img.index)]
ctrl, used = [], set()
for a in pos.area:
    c = ctrl_pool[(ctrl_pool.area == a) & ~ctrl_pool.gfe_id.isin(used)]
    if len(c) == 0: c = ctrl_pool[~ctrl_pool.gfe_id.isin(used)]
    r = c.sample(1, random_state=int(rng.integers(1e6))).iloc[0]; used.add(r.gfe_id); ctrl.append(r)
ctrl = pd.DataFrame(ctrl); ctrl["n_obs"] = 0
s = pd.concat([pos.assign(truth=1), ctrl.assign(truth=0)], ignore_index=True).join(img, on="gfe_id")
s.to_parquet("reports/llm_bear_pilot/sample.parquet")
print(s.groupby("truth").agg(n=("gfe_id", "size"), esc_median=("total_escapement", "median"), areas=("area", "nunique")))
print("positive tiles available (>=2 qualified obs):", int((cnt >= 2).sum()), "| spot-level obs in sample:", int(q[q.gfe_id.isin(pos.gfe_id)].shape[0]))
