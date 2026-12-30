"""Experiment 4: riparian greenness versus spawning salmon density (see the protocol in riparian_lib.py).

Usage:  python run_riparian_experiment.py [--dry-run]     (--dry-run scrambles the outcomes within site to test the code)
Outputs go to reports/riparian_greenness_experiment/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import riparian_lib as L

ROOT = Path(__file__).resolve().parent
SS = ROOT / "vegetationtraining" / "salmon_sites"
OUT = ROOT / "reports" / ("riparian_greenness_experiment_DRYRUN" if "--dry-run" in sys.argv else "riparian_greenness_experiment")
OUT.mkdir(parents=True, exist_ok=True)
YEARS = range(1984, 2025)
NPERM = 300


def read_years(folder: Path, cols):
    parts = []
    for y in YEARS:
        f = folder / f"landsat_features_{y}.parquet"
        if f.exists():
            parts.append(pd.read_parquet(f, columns=["sample_id", "year", *cols]))
    return pd.concat(parts, ignore_index=True)


def site_year(df, gid, label):
    """Median NDVI, TCG, NDMI over vegetated, adequately observed points; at least four points per site-year."""
    d = df[(df.ndvi >= 0.2) & (df.clear_obs_count >= 2)].copy()
    d["gfe_id"] = gid(d)
    g = d.groupby(["gfe_id", "year"])
    out = g[["ndvi", "tcg", "ndmi"]].median()
    out["npts"] = g.size()
    out = out[out.npts >= 4].drop(columns="npts").add_suffix(f"_{label}").reset_index()
    return out


# ---------------------------------------------------------------- build the panel
cols = ["ndvi", "tcg", "ndmi", "clear_obs_count"]
ring = site_year(read_years(SS / "ring" / "landsat_tabular", cols), lambda d: d.sample_id // 1000, "ring")
grid = read_years(SS / "landsat_tabular", cols)
grid["k"] = grid.sample_id % 100
far = grid[(grid.k // 5).isin([0, 4]) | (grid.k % 5).isin([0, 4])]
far = site_year(far, lambda d: d.sample_id // 100, "far")

sy = L.site_year_density(("Chum", "Pink"))
x3 = L.lagged_mean(sy, YEARS, [-3, -2, -1]).rename(columns={"D": "D3"})
xl = L.lagged_mean(sy, YEARS, [1, 2, 3]).rename(columns={"D": "D3_lead"})
x1 = L.lagged_mean(sy, YEARS, [-1]).rename(columns={"D": "D1"})
sa = L.site_year_density(("Chum", "Pink", "Coho", "Sockeye", "Chinook"))
xa = L.lagged_mean(sa, YEARS, [-3, -2, -1]).rename(columns={"D": "D3_all"})
panel = ring.merge(far, on=["gfe_id", "year"], how="left")
for t in (x3, xl, x1, xa):
    panel = panel.merge(t, on=["gfe_id", "year"], how="left")
for c, o in (("x", "D3"), ("x_lead", "D3_lead"), ("x1", "D1"), ("x_all", "D3_all")):
    panel[c] = np.log1p(panel[o])
riv = pd.read_parquet(ROOT / "cleandata" / "rivers.parquet", columns=["gfe_id", "area"]).drop_duplicates("gfe_id")
riv["area"] = riv.area.astype(str)
panel = panel.merge(riv, on="gfe_id", how="left")
panel["cell_year"] = panel.area + "_" + panel.year.astype(str)
panel["cc"] = panel.area.isin(L.CENTRAL_COAST_AREAS).astype(float)
panel["x_cc"] = panel.x * panel.cc
panel["d_ndvi"] = panel.ndvi_ring - panel.ndvi_far
panel["d_tcg"] = panel.tcg_ring - panel.tcg_far
clim = pd.read_parquet(ROOT / "cleandata" / "climate_features_1984_2024.parquet", columns=["gfe_id", "year", "clim_grow_temp_mean_c", "clim_grow_precip_mm", "clim_gdd5", "clim_grow_drought_z"])
panel = panel.merge(clim, on=["gfe_id", "year"], how="left")
if "--dry-run" in sys.argv:
    rng = np.random.default_rng(0)
    for c in ("ndvi_ring", "tcg_ring", "ndmi_ring", "d_ndvi", "d_tcg"):
        panel[c] = panel.groupby("gfe_id")[c].transform(lambda s: rng.permutation(s.to_numpy()))
panel.to_parquet(OUT / "panel.parquet", index=False)
print("panel", panel.shape, "sites", panel.gfe_id.nunique(), "with exposure", int(panel.x.notna().sum()))

# ---------------------------------------------------------------- models
rows = []


def add(name, hyp, res, key):
    r = res[key]
    rows.append({"model": name, "hypothesis": hyp, "term": key, **r})


m1 = L.fe_ols(panel, "ndvi_ring", ["x"])
add("H1: NDVI ring ~ x", "H1", m1, "x")
m2 = L.fe_ols(panel, "d_ndvi", ["x"])
add("H2: NDVI ring - far ~ x", "H2", m2, "x")
m3 = L.fe_ols(panel, "ndvi_ring", ["x", "x_cc"])
add("H3: NDVI ring ~ x + x*central coast", "H3", m3, "x_cc")
add("H3: central-coast slope (x)", "", m3, "x")

# Holm over H1-H3 (one-sided in the predicted positive direction)
one = {h: (r["p"] / 2 if r["beta"] > 0 else 1 - r["p"] / 2) for h, r in (("H1", m1["x"]), ("H2", m2["x"]), ("H3", m3["x_cc"]))}
order = sorted(one, key=one.get)
holm = {h: min(1.0, one[h] * (3 - i)) for i, h in enumerate(order)}
for h in order[1:]:
    holm[h] = max(holm[h], holm[order[order.index(h) - 1]])
for r in rows:
    if r["hypothesis"] in holm:
        r["p_one_sided"], r["p_holm"] = one[r["hypothesis"]], holm[r["hypothesis"]]

# falsification and robustness
pl = L.fe_ols(panel, "ndvi_ring", ["x_lead"]); add("Placebo: future exposure (t+1..t+3)", "", pl, "x_lead")
both = L.fe_ols(panel, "ndvi_ring", ["x", "x_lead"]); add("Joint: past exposure", "", both, "x"); add("Joint: future exposure", "", both, "x_lead")
for lbl, y in (("TCG ring", "tcg_ring"), ("NDMI ring", "ndmi_ring"), ("TCG ring - far", "d_tcg")):
    add(f"Secondary outcome: {lbl}", "", L.fe_ols(panel, y, ["x"]), "x")
add("Exposure: previous year only", "", L.fe_ols(panel, "ndvi_ring", ["x1"]), "x1")
add("Exposure: all five species", "", L.fe_ols(panel, "ndvi_ring", ["x_all"]), "x_all")
add("Cluster by DFO area", "", L.fe_ols(panel, "ndvi_ring", ["x"], cluster="area"), "x")
ctl = ["clim_grow_temp_mean_c", "clim_grow_precip_mm", "clim_gdd5", "clim_grow_drought_z"]
add("With Daymet growing-season controls", "", L.fe_ols(panel, "ndvi_ring", ["x"] + ctl), "x")
for lbl, m in (("1984-2001 only", panel.year <= 2001), ("2002-2024 only", panel.year >= 2002), ("excluding Landsat 7 SLC-off years 2003-2012", ~panel.year.between(2003, 2012))):
    add(f"Period: {lbl}", "", L.fe_ols(panel[m], "ndvi_ring", ["x"]), "x")

# dose bins on the chum+pink density (reference: lowest tertile of positive exposure)
pos = panel[panel.D3 > 0].D3
q1, q2 = pos.quantile([1 / 3, 2 / 3])
panel["b_zero"], panel["b_low"], panel["b_mid"], panel["b_high"] = [(panel.D3 == 0).astype(float), ((panel.D3 > 0) & (panel.D3 <= q1)).astype(float),
                                                                  ((panel.D3 > q1) & (panel.D3 <= q2)).astype(float), (panel.D3 > q2).astype(float)]
panel.loc[panel.D3.isna(), ["b_zero", "b_low", "b_mid", "b_high"]] = np.nan
db = L.fe_ols(panel, "ndvi_ring", ["b_zero", "b_mid", "b_high"])
for k in db:
    add(f"Dose bin vs lowest positive tertile: {k}", "", db, k)

# VRI-based outcomes from the extended panel (accumulated + generated 1984-2001), exploratory
ext = pd.read_parquet(ROOT / "vegetationtraining" / "runs" / "salmon_sites_v1" / "sites" / "vri_site_summary_extended_1984_2024.parquet",
                      columns=["gfe_id", "year", "height_mean_w", "crown_closure_mean_w", "age_mean_w", "source"])
pv = panel[["gfe_id", "year", "x", "cell_year"]].merge(ext, on=["gfe_id", "year"], how="inner")
for o in ("height_mean_w", "crown_closure_mean_w"):
    add(f"VRI extended panel (1984-2024): {o}", "", L.fe_ols(pv, o, ["x"]), "x")
    add(f"VRI observed years only (2002-2024): {o}", "", L.fe_ols(pv[pv.source == "observed"], o, ["x"]), "x")

res = pd.DataFrame(rows)
res.to_csv(OUT / "results.csv", index=False)

# permutation tests (circular shifts of each site's exposure series)
perm = {}
for name, y in (("H1", "ndvi_ring"), ("H2", "d_ndvi")):
    obs, null, p = L.circular_shift_permutation(panel, y, "x", n_perm=NPERM, seed=11)
    perm[name] = {"observed": obs, "null_sd": float(null.std()), "p_two_sided": p}
(OUT / "permutation.json").write_text(json.dumps(perm, indent=2))

# descriptive series for the report
desc = panel.groupby("year").agg(ndvi_ring=("ndvi_ring", "mean"), ndvi_far=("ndvi_far", "mean"), D3=("D3", "mean"), n=("ndvi_ring", "size"))
desc.to_csv(OUT / "yearly_means.csv")
print(res[["model", "beta", "se", "p", "n", "sites"]].round(4).to_string())
print(perm)
