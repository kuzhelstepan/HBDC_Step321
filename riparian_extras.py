"""Exploratory descriptives for the riparian greenness experiment (run after the protocol results; nothing here changes them)."""
import json
import numpy as np
import pandas as pd
import riparian_lib as L

OUT = L.ROOT / "reports" / "riparian_greenness_experiment"
p = pd.read_parquet(OUT / "panel.parquet")
r = pd.read_csv(OUT / "results.csv").set_index("model")
h1 = r.loc["H1: NDVI ring ~ x"]
used = p.dropna(subset=["ndvi_ring", "x"])
ex = {}
ex["n_site_years"], ex["n_sites"] = int(len(used)), int(used.gfe_id.nunique())
ex["ndvi_ring_mean"], ex["ndvi_far_mean"] = float(used.ndvi_ring.mean()), float(used.ndvi_far.mean())
w = used.ndvi_ring - used.groupby("gfe_id").ndvi_ring.transform("mean")
ex["ndvi_within_site_sd"] = float(w.std())
xw = used.x - used.groupby("gfe_id").x.transform("mean")
ex["x_sd_total"], ex["x_sd_within_site"] = float(used.x.std()), float(xw.std())
ex["share_D3_zero"] = float((used.D3 == 0).mean())
ex["D3_median_positive_kg_per_m"] = float(used.D3[used.D3 > 0].median())
ex["D3_p90_kg_per_m"] = float(used.D3.quantile(0.9))
b, se = h1.beta, h1.se
ex["beta"], ex["se"], ex["ci"] = float(b), float(se), [float(h1.lo), float(h1.hi)]
ex["mde80_per_unit_x"] = float(2.8 * se)
ex["ndvi_per_within_sd_x"], ex["ci_ndvi_per_within_sd_x"] = float(b * ex["x_sd_within_site"]), [float(h1.lo * ex["x_sd_within_site"]), float(h1.hi * ex["x_sd_within_site"])]
ex["ci_pct_of_within_sd_ndvi"] = [float(100 * v / ex["ndvi_within_site_sd"]) for v in ex["ci_ndvi_per_within_sd_x"]]
for nm, m in (("central_coast_6_8", p.cc == 1), ("elsewhere", p.cc == 0)):
    res = L.fe_ols(p[m], "ndvi_ring", ["x"])["x"]
    ex[nm] = {k: res[k] for k in ("beta", "se", "p", "n", "sites", "lo", "hi")}
for nm, m in (("areas_6_7", p.area.isin(["6", "7"])),):
    res = L.fe_ols(p[m], "ndvi_ring", ["x"])["x"]
    ex[nm] = {k: res[k] for k in ("beta", "se", "p", "n", "sites", "lo", "hi")}
# how many ring points / how often the ring is mostly water
ex["years"] = [int(used.year.min()), int(used.year.max())]
(OUT / "extras.json").write_text(json.dumps(ex, indent=2))
print(json.dumps(ex, indent=1))
