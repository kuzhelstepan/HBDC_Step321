"""Builds reports/riparian_greenness_experiment_en.tex/.pdf from reports/riparian_greenness_experiment/."""
import json
import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import riparian_lib as L

ROOT = Path(__file__).resolve().parent
REP, D, FIG = ROOT / "reports", ROOT / "reports" / "riparian_greenness_experiment", ROOT / "reports" / "figures"
BLUE, ORANGE, SURF, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
res = pd.read_csv(D / "results.csv").set_index("model")
ex = json.loads((D / "extras.json").read_text())
perm = json.loads((D / "permutation.json").read_text())
panel = pd.read_parquet(D / "panel.parquet")
yearly = pd.read_csv(D / "yearly_means.csv")


def pm(x, d=4):
    return f"{x:+.{d}f}".replace("-", "$-$")


def pv(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------- figures
def standardized(model, ycol, xcol):
    r = res.loc[model]
    d = panel.dropna(subset=[ycol, xcol])
    sy = (d[ycol] - d.groupby("gfe_id")[ycol].transform("mean")).std()
    sx = (d[xcol] - d.groupby("gfe_id")[xcol].transform("mean")).std()
    f = 100 * sx / sy
    return r.beta * f, r.lo * f, r.hi * f


ROWS = [("H1: NDVI ring ~ x", "ndvi_ring", "x", "H1  stream-edge NDVI (primary)"),
        ("H2: NDVI ring - far ~ x", "d_ndvi", "x", "H2  edge minus 1.2--1.7 km"),
        ("Placebo: future exposure (t+1..t+3)", "ndvi_ring", "x_lead", "Placebo  future exposure"),
        ("Secondary outcome: TCG ring", "tcg_ring", "x", "TCG at the edge"),
        ("Secondary outcome: NDMI ring", "ndmi_ring", "x", "NDMI at the edge"),
        ("Secondary outcome: TCG ring - far", "d_tcg", "x", "TCG edge minus far"),
        ("Exposure: previous year only", "ndvi_ring", "x1", "Exposure: previous year"),
        ("Exposure: all five species", "ndvi_ring", "x_all", "Exposure: all species"),
        ("Cluster by DFO area", "ndvi_ring", "x", "Clustered by DFO area"),
        ("With Daymet growing-season controls", "ndvi_ring", "x", "With climate controls"),
        ("Period: 1984-2001 only", "ndvi_ring", "x", "1984--2001 only"),
        ("Period: 2002-2024 only", "ndvi_ring", "x", "2002--2024 only")]
fig, ax = plt.subplots(figsize=(7.8, 4.6), facecolor=SURF)
ax.set_facecolor(SURF)
for i, (m, y, x, lab) in enumerate(ROWS):
    b, lo, hi = standardized(m, y, x)
    ax.plot([lo, hi], [i, i], color=BLUE, lw=2, solid_capstyle="round")
    ax.plot(b, i, "o", color=BLUE, ms=6)
ax.axvline(0, color=MUTED, lw=1)
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels([r[3].replace("--", "-") for r in ROWS], fontsize=8.5, color=INK)
ax.invert_yaxis()
ax.set_xlabel("Change in outcome per within-site SD of exposure, as % of the outcome's within-site SD", color=MUTED, fontsize=8.5)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "riparian_forest.png", dpi=170, facecolor=SURF)
plt.close(fig)

# binned partial-residual plot for H1
d = panel.dropna(subset=["ndvi_ring", "x"]).copy()
d = d[d.groupby("cell_year").gfe_id.transform("nunique") >= 2]
M = L._demean(d[["ndvi_ring", "x"]].to_numpy(float), d.gfe_id.to_numpy(), d.cell_year.to_numpy())
d["ry"], d["rx"] = M[:, 0], M[:, 1]
d["bin"] = pd.qcut(d.rx, 20, duplicates="drop")
g = d.groupby("bin", observed=True).agg(rx=("rx", "mean"), ry=("ry", "mean"), sd=("ry", "std"), n=("ry", "size"))
g["se"] = g.sd / np.sqrt(g.n)
fig, ax = plt.subplots(figsize=(5.6, 3.8), facecolor=SURF)
ax.set_facecolor(SURF)
ax.errorbar(g.rx, g.ry, yerr=1.96 * g.se, fmt="o", color=BLUE, ms=4.5, lw=1.4, capsize=0)
xs = np.linspace(g.rx.min(), g.rx.max(), 2)
ax.plot(xs, res.loc["H1: NDVI ring ~ x"].beta * xs, color=ORANGE, lw=2, label="fitted slope")
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xlabel("Salmon exposure, log(1+kg/m), after removing site and area-year means", color=MUTED, fontsize=8.5)
ax.set_ylabel("Ring NDVI, same adjustment", color=MUTED, fontsize=8.5)
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG / "riparian_binned.png", dpi=170, facecolor=SURF)
plt.close(fig)

# ---------------------------------------------------------------- tables
H = []
for k, lab in (("H1: NDVI ring ~ x", r"H1: stream-edge NDVI rises with exposure"), ("H2: NDVI ring - far ~ x", r"H2: edge minus far-from-stream NDVI rises"),
               ("H3: NDVI ring ~ x + x*central coast", r"H3: effect larger in the central coast (interaction)")):
    r = res.loc[k]
    pr = perm.get(k[:2], {}).get("p_two_sided")
    H.append(f"{lab} & {pm(r.beta)} & [{pm(r.lo)}, {pm(r.hi)}] & {pv(r.p)} & {pv(r.p_one_sided)} & {pv(r.p_holm)} & {'--' if pr is None else pv(pr)} \\\\")
HTAB = "\n".join(H)

ROB = []
for k, lab in (("Placebo: future exposure (t+1..t+3)", "Placebo: exposure in the three years \\emph{after}"), ("Joint: past exposure", "Joint model: past exposure"),
               ("Joint: future exposure", "Joint model: future exposure"), ("Secondary outcome: TCG ring", "Outcome TCG (greenness index), edge"),
               ("Secondary outcome: NDMI ring", "Outcome NDMI (moisture index), edge"), ("Secondary outcome: TCG ring - far", "Outcome TCG, edge minus far"),
               ("Exposure: previous year only", "Exposure: previous year only"), ("Exposure: all five species", "Exposure: all five species"),
               ("Cluster by DFO area", "Standard errors clustered by DFO area"), ("With Daymet growing-season controls", "With four Daymet growing-season controls"),
               ("Period: 1984-2001 only", "Years 1984--2001 only"), ("Period: 2002-2024 only", "Years 2002--2024 only"),
               ("Period: excluding Landsat 7 SLC-off years 2003-2012", "Excluding Landsat 7 SLC-off years 2003--2012"),
               ("Dose bin vs lowest positive tertile: b_zero", "No chum or pink vs lowest positive third"),
               ("Dose bin vs lowest positive tertile: b_mid", "Middle third vs lowest positive third"),
               ("Dose bin vs lowest positive tertile: b_high", "Highest third vs lowest positive third")):
    r = res.loc[k]
    ROB.append(f"{lab} & {pm(r.beta)} & {pm(r.se)} & {pv(r.p)} & {int(r.sites):,} & {int(r.n):,} \\\\".replace(",", "{,}"))
ROBTAB = "\n".join(ROB)

VRI = []
for o, lab in (("height_mean_w", "Stand height (m)"), ("crown_closure_mean_w", "Crown closure (\\%)")):
    a, b = res.loc[f"VRI extended panel (1984-2024): {o}"], res.loc[f"VRI observed years only (2002-2024): {o}"]
    VRI.append(f"{lab} & {pm(a.beta, 3)} ({pm(a.se, 3)}) & {int(a.sites):,} & {pm(b.beta, 3)} ({pm(b.se, 3)}) & {int(b.sites):,} \\\\".replace(",", "{,}"))
VRITAB = "\n".join(VRI)

h1, h2, h3 = res.loc["H1: NDVI ring ~ x"], res.loc["H2: NDVI ring - far ~ x"], res.loc["H3: NDVI ring ~ x + x*central coast"]
pl, jb, jf = res.loc["Placebo: future exposure (t+1..t+3)"], res.loc["Joint: past exposure"], res.loc["Joint: future exposure"]
tcg = res.loc["Secondary outcome: TCG ring - far"]
cc, el = ex["central_coast_6_8"], ex["elsewhere"]
T = {
    "HTAB": HTAB, "ROBTAB": ROBTAB, "VRITAB": VRITAB,
    "NSY": f"{ex['n_site_years']:,}".replace(",", "{,}"), "NSITES": f"{ex['n_sites']:,}".replace(",", "{,}"),
    "NDVI_RING": f"{ex['ndvi_ring_mean']:.2f}", "NDVI_FAR": f"{ex['ndvi_far_mean']:.2f}", "NDVI_SD": f"{ex['ndvi_within_site_sd']:.3f}",
    "XSD": f"{ex['x_sd_within_site']:.2f}", "ZERO": f"{100 * ex['share_D3_zero']:.0f}", "DMED": f"{ex['D3_median_positive_kg_per_m']:.2f}", "DP90": f"{ex['D3_p90_kg_per_m']:.1f}",
    "H1B": pm(h1.beta), "H1LO": pm(h1.lo), "H1HI": pm(h1.hi), "H1P": pv(h1.p), "H1PERM": pv(perm["H1"]["p_two_sided"]),
    "H2B": pm(h2.beta), "H2P": pv(h2.p), "H2PERM": pv(perm["H2"]["p_two_sided"]),
    "H3B": pm(h3.beta), "H3P": pv(h3.p),
    "CCB": pm(cc["beta"]), "CCLO": pm(cc["lo"]), "CCHI": pm(cc["hi"]), "CCN": cc["sites"], "ELB": pm(el["beta"]), "ELLO": pm(el["lo"]), "ELHI": pm(el["hi"]), "ELN": f"{el['sites']:,}".replace(",", "{,}"),
    "PLB": pm(pl.beta), "PLP": pv(pl.p), "JB": pm(jb.beta), "JBP": pv(jb.p), "JF": pm(jf.beta), "JFP": pv(jf.p),
    "TCGB": pm(tcg.beta), "TCGP": pv(tcg.p),
    "PERWITHIN": f"{ex['ndvi_per_within_sd_x']:.4f}", "CILO": f"{ex['ci_pct_of_within_sd_ndvi'][0]:.1f}".replace("-", "$-$"), "CIHI": f"{ex['ci_pct_of_within_sd_ndvi'][1]:.1f}",
    "MDE": f"{ex['mde80_per_unit_x']:.4f}",
}
TEX = (ROOT / "riparian_report_template.tex").read_text()
for k, v in T.items():
    TEX = TEX.replace(f"@{k}@", str(v))
left = set(re.findall(r"@[A-Z0-9_]+@", TEX))
assert not left, left
(REP / "riparian_greenness_experiment_en.tex").write_text(TEX)
r = subprocess.run(["tectonic", "-X", "compile", "--keep-logs", "riparian_greenness_experiment_en.tex"], cwd=REP, capture_output=True, text=True)
print(r.stderr[-800:])
