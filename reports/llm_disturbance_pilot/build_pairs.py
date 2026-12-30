"""Build before/after image pairs for event sites and controls (fixed seed)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
ev = pd.read_parquet("reports/llm_disturbance_pilot/site_events.parquet")
m = pd.read_parquet("cleandata/images_metadata_pre_s2.parquet")
m = m[(m.status == "downloaded") & m.image_path.notna()][["gfe_id", "analysis_yr", "image_path", "waterbody"]]
from functools import lru_cache
from PIL import Image
@lru_cache(None)
def nodata(path):
    a = np.asarray(Image.open(path).convert("RGBA"))
    return float(((a[..., 3] == 0) | (a[..., :3].sum(-1) == 0)).mean())
img = {(r.gfe_id, r.analysis_yr): r.image_path for r in m.itertuples()}
ok = lambda k: k in img and nodata(img[k]) <= 0.12   # drops Landsat-7 SLC-off stripes and edge slivers
n_cand = [0, 0]

def pick(g, e):
    b = [y for y in range(e - 3, e) if ok((g, y))]; a = [y for y in range(e + 1, e + 4) if ok((g, y))]
    return (max(b), min(a)) if b and a else None

rows = []
pos = ev[(ev.n_forest_pts >= 10) & (ev.share >= 0.12) & ev.event_year.between(1988, 2005)].sort_values("share", ascending=False)
for g, r in pos.iterrows():
    p = pick(g, int(r.event_year)); n_cand[0] += 1; n_cand[1] += p is not None
    if p: rows.append(dict(gfe_id=g, truth=1, event_year=int(r.event_year), share=r.share, y_before=p[0], y_after=p[1]))
pos_df = pd.DataFrame(rows).head(24)
yrs = pos_df.event_year.values
ctrl = ev[(ev.share == 0) & (ev.n_forest_pts >= 10)].index.to_numpy().copy(); rng.shuffle(ctrl); rows = []
for g in ctrl:
    e = int(rng.choice(yrs)); p = pick(g, e)
    if p: rows.append(dict(gfe_id=g, truth=0, event_year=e, share=0.0, y_before=p[0], y_after=p[1]))
    if len(rows) == 24: break
df = pd.concat([pos_df, pd.DataFrame(rows)], ignore_index=True)
df["before_path"] = [img[(g, y)] for g, y in zip(df.gfe_id, df.y_before)]
df["after_path"] = [img[(g, y)] for g, y in zip(df.gfe_id, df.y_after)]
df["gap_years"] = df.y_after - df.y_before
df.to_parquet("reports/llm_disturbance_pilot/pairs.parquet"); print('event candidates with a usable pair:', n_cand[1], 'of', n_cand[0])
print(df.groupby("truth").agg(n=("gfe_id","size"), gap=("gap_years","mean"))); print(df.head(3).T)
