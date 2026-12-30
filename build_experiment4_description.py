"""Builds reports/experiment4_description_en.tex/.pdf: a full description of the riparian greenness experiment."""
import json
import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import data_volume as DV
import riparian_lib as L

ROOT = Path(__file__).resolve().parent
REP, D, FIG = ROOT / "reports", ROOT / "reports" / "riparian_greenness_experiment", ROOT / "reports" / "figures"
BLUE, ORANGE, GREEN, SURF, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1b7f5c", "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
res = pd.read_csv(D / "results.csv").set_index("model")
ex = json.loads((D / "extras.json").read_text())
perm = json.loads((D / "permutation.json").read_text())
panel = pd.read_parquet(D / "panel.parquet")
yearly = pd.read_csv(D / "yearly_means.csv")
rings = pd.read_parquet(ROOT / "vegetationtraining" / "salmon_sites" / "ring_points.parquet")
sites = pd.read_parquet(ROOT / "vegetationtraining" / "salmon_sites" / "sites.parquet")


def pm(x, d=4):
    return f"{x:+.{d}f}".replace("-", "$-$")


def pv(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def th(n):
    return f"{int(n):,}".replace(",", "{,}")


def style(ax):
    ax.set_facecolor(SURF)
    ax.tick_params(colors=MUTED, length=0, labelsize=6.5)
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- figure 1: sampling geometry
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.1), facecolor=SURF)
off = (np.arange(5) - 2) * 600
gx, gy = np.meshgrid(off, off)
gx, gy = gx.ravel(), gy.ravel()
far = (np.abs(gx) == 1200) | (np.abs(gy) == 1200)
a.set_facecolor(SURF)
a.add_patch(Rectangle((-1500, -1500), 3000, 3000, fill=False, ec=MUTED, lw=1.2))
a.scatter(gx[far], gy[far], s=20, color=ORANGE, label="far points (16): 1.2--1.7 km", zorder=3)
a.scatter(gx[~far], gy[~far], s=14, color=GRID, ec=MUTED, lw=0.5, label="inner grid points (9): not used here", zorder=3)
a.scatter([0], [0], s=45, marker="*", color=INK, label="site coordinate", zorder=4)
a.set_xlim(-1700, 1700), a.set_ylim(-1700, 1700), a.set_aspect("equal")
a.set_title("3 km box: 25 grid points", loc="left", fontsize=8, color=INK)
a.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1)
a.set_xlabel("metres east of site", fontsize=7, color=MUTED), a.set_ylabel("metres north of site", fontsize=7, color=MUTED)
style(a)
b.set_facecolor(SURF)
ang = np.radians(np.arange(8) * 45)
for r, col in ((60, GREEN), (120, BLUE)):
    b.add_patch(Circle((0, 0), r, fill=False, ec=col, lw=1, ls="--"))
    b.scatter(r * np.cos(ang), r * np.sin(ang), s=22, color=col, label=f"ring at {r} m (8 points)", zorder=3)
b.scatter([0], [0], s=55, marker="*", color=INK, label="site coordinate", zorder=4)
for p in (30,):
    b.add_patch(Rectangle((-15, -15), 30, 30, fill=False, ec=MUTED, lw=0.8))
b.text(18, -28, "30 m Landsat pixel", fontsize=6, color=MUTED)
b.set_xlim(-150, 150), b.set_ylim(-150, 150), b.set_aspect("equal")
b.set_title("Stream edge: 16 points, two rings", loc="left", fontsize=8, color=INK)
b.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.24))
b.set_xlabel("metres east of site", fontsize=7, color=MUTED)
style(b)
fig.tight_layout()
fig.savefig(FIG / "exp4_geometry.png", dpi=170, facecolor=SURF)
plt.close(fig)

# ---------------------------------------------------------------- figure 2: data flow
fig, ax = plt.subplots(figsize=(7.1, 2.3), facecolor=SURF)
ax.set_xlim(0, 100), ax.set_ylim(0, 40), ax.axis("off")


def box(x, y, w, h, text, fc="#ffffff", ec=MUTED):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.4, color=INK)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, color=MUTED, lw=0.9))


box(1, 27, 20, 10, "NuSEDS escapement\nchum, pink (kg)\n1923--2025")
box(1, 8, 20, 10, "Landsat summer composites\nring + 3 km grid points\n1984--2024")
box(27, 27, 20, 10, "Exposure per site-year\nx = ln(1 + 3-yr mean\nkg per m of river)")
box(27, 8, 20, 10, "Greenness per site-year\nmedian NDVI of vegetated\npixels (ring; far)")
box(53, 17, 20, 11, "Panel\n1,557 rivers,\n32,072 site-years", fc="#f2f6f4")
box(79, 27, 20, 10, "H1, H2, H3\nsite + area-year FE\nclustered SEs", fc="#f2f6f4")
box(79, 8, 20, 10, "Checks: placebo,\npermutation, variants,\ninventory outcomes", fc="#f2f6f4")
for (x1, y1, x2, y2) in ((21.8, 32, 26.2, 32), (21.8, 13, 26.2, 13), (47.8, 32, 52.2, 24), (47.8, 13, 52.2, 20), (73.8, 24, 78.2, 31), (73.8, 20, 78.2, 14)):
    arrow(x1, y1, x2, y2)
fig.tight_layout()
fig.savefig(FIG / "exp4_flow.png", dpi=170, facecolor=SURF)
plt.close(fig)

# ---------------------------------------------------------------- figure 3: map and exposure
riv = pd.read_parquet(ROOT / "cleandata" / "rivers.parquet", columns=["gfe_id", "lat", "lon", "area"]).drop_duplicates("gfe_id")
used = panel.dropna(subset=["ndvi_ring", "x"])
ids = used.gfe_id.unique()
m = riv[riv.gfe_id.isin(ids)].copy()
m["cc"] = m.area.astype(str).isin(L.CENTRAL_COAST_AREAS)
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.7), facecolor=SURF, gridspec_kw={"width_ratios": [1.15, 1, 1.15]})
ax = axes[0]
ax.scatter(m.lon[~m.cc], m.lat[~m.cc], s=2.5, color=BLUE, alpha=0.6, label=f"other areas ({int((~m.cc).sum()):,})")
ax.scatter(m.lon[m.cc], m.lat[m.cc], s=4, color=ORANGE, label=f"DFO areas 6-8 ({int(m.cc.sum())})")
ax.set_title("Rivers in the analysis", loc="left", fontsize=8, color=INK)
ax.set_xlabel("longitude", fontsize=7, color=MUTED), ax.set_ylabel("latitude", fontsize=7, color=MUTED)
ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.22))
style(ax)
ax = axes[1]
pos = used.D3[used.D3 > 0]
ax.hist(np.log10(pos), bins=40, color=BLUE)
ax.set_title("Exposure (positive values)", loc="left", fontsize=8, color=INK)
ax.set_xlabel("log10 3-year mean density (kg/m)", fontsize=7, color=MUTED)
style(ax)
ax = axes[2]
y = yearly[yearly.n > 200]
ax.plot(y.year, y.D3, color=ORANGE, lw=1.5, label="mean exposure (kg/m, left)")
ax.set_ylabel("kg per m", fontsize=8, color=ORANGE)
ax2 = ax.twinx()
ax2.plot(y.year, y.ndvi_ring, color=GREEN, lw=1.3, label="edge NDVI")
ax2.plot(y.year, y.ndvi_far, color=BLUE, lw=1.3, label="far NDVI")
ax2.set_ylabel("NDVI", fontsize=7, color=MUTED)
ax.set_title("Means by year", loc="left", fontsize=8, color=INK)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
style(ax)
ax2.tick_params(colors=MUTED, length=0, labelsize=6.5)
for s in ax2.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "exp4_data.png", dpi=170, facecolor=SURF)
plt.close(fig)

# ---------------------------------------------------------------- figure 4: an example river (chosen by data completeness, not by result)
cand = used[used.area.isin(L.CENTRAL_COAST_AREAS)].groupby("gfe_id").size().sort_values(ascending=False)
sid = int(cand.index[0])
ex_p = panel[panel.gfe_id == sid].sort_values("year")
name = pd.read_parquet(ROOT / "cleandata" / "rivers.parquet", columns=["gfe_id", "waterbody"]).drop_duplicates("gfe_id").set_index("gfe_id").waterbody.get(sid, str(sid))
fig, ax = plt.subplots(figsize=(3.4, 2.5), facecolor=SURF)
ax.bar(ex_p.year, ex_p.D3, color=ORANGE, alpha=0.8, width=0.8, label="exposure (kg/m)")
ax.set_ylabel("kg per m of river", fontsize=8, color=ORANGE)
ax2 = ax.twinx()
ax2.plot(ex_p.year, ex_p.ndvi_ring, color=GREEN, marker="o", ms=2.2, lw=1, label="edge NDVI")
ax2.plot(ex_p.year, ex_p.ndvi_far, color=BLUE, marker="o", ms=2.2, lw=1, label="far NDVI")
ax2.set_ylabel("NDVI", fontsize=7, color=MUTED)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=5.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
style(ax)
ax2.tick_params(colors=MUTED, length=0, labelsize=6.5)
for s in ax2.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "exp4_example.png", dpi=170, facecolor=SURF)
plt.close(fig)

# ---------------------------------------------------------------- numbers and tables
h1r, h2r, h3r = res.loc["H1: NDVI ring ~ x"], res.loc["H2: NDVI ring - far ~ x"], res.loc["H3: NDVI ring ~ x + x*central coast"]
HT = []
for k, lab in (("H1: NDVI ring ~ x", "H1: edge NDVI rises with exposure"), ("H2: NDVI ring - far ~ x", "H2: edge minus far NDVI rises"),
               ("H3: NDVI ring ~ x + x*central coast", "H3: larger in the central coast (interaction)")):
    r = res.loc[k]
    pr = perm.get(k[:2], {}).get("p_two_sided")
    HT.append(f"{lab} & {pm(r.beta)} & [{pm(r.lo)}, {pm(r.hi)}] & {pv(r.p)} & {pv(r.p_holm)} & {'--' if pr is None else pv(pr)} \\\\")
n_ring_rows = int(panel.ndvi_ring.notna().sum())
n_far_rows = int(panel.ndvi_far.notna().sum())
ring_px = pd.read_parquet(ROOT / "vegetationtraining" / "salmon_sites" / "ring" / "landsat_tabular" / "landsat_features_2010.parquet", columns=["ndvi"])
veg_share = float((ring_px.ndvi >= 0.2).mean())
pl, jb, jf = res.loc["Placebo: future exposure (t+1..t+3)"], res.loc["Joint: past exposure"], res.loc["Joint: future exposure"]
cc, el = ex["central_coast_6_8"], ex["elsewhere"]
T = {
    "HT": "\n".join(HT), "EXNAME": str(name).title(),
    "NRING_PTS": th(len(rings)), "NSITES_ALL": th(len(sites)), "NRINGROWS": th(n_ring_rows), "NFARROWS": th(n_far_rows),
    "NPANEL": th(len(panel)), "NSY": th(ex["n_site_years"]), "NSITES": th(ex["n_sites"]),
    "VEGSHARE": f"{100 * veg_share:.0f}", "ZERO": f"{100 * ex['share_D3_zero']:.0f}", "DMED": f"{ex['D3_median_positive_kg_per_m']:.2f}", "DP90": f"{ex['D3_p90_kg_per_m']:.1f}",
    "NDVI_RING": f"{ex['ndvi_ring_mean']:.2f}", "NDVI_FAR": f"{ex['ndvi_far_mean']:.2f}", "NDVI_SD": f"{ex['ndvi_within_site_sd']:.3f}", "XSD": f"{ex['x_sd_within_site']:.2f}",
    "H1B": pm(h1r.beta), "H1LO": pm(h1r.lo), "H1HI": pm(h1r.hi), "H1P": pv(h1r.p), "H1PERM": pv(perm["H1"]["p_two_sided"]),
    "H2B": pm(h2r.beta), "H2P": pv(h2r.p), "H3B": pm(h3r.beta), "H3P": pv(h3r.p),
    "CCB": pm(cc["beta"]), "ELB": pm(el["beta"]), "CCN": cc["sites"],
    "PLB": pm(pl.beta), "PLP": pv(pl.p), "JB": pm(jb.beta), "JBP": pv(jb.p), "JF": pm(jf.beta), "JFP": pv(jf.p),
    "PERWITHIN": f"{ex['ndvi_per_within_sd_x']:.4f}", "CILO": f"{ex['ci_pct_of_within_sd_ndvi'][0]:.1f}".replace("-", "$-$"), "CIHI": f"{ex['ci_pct_of_within_sd_ndvi'][1]:.1f}",
    "MDE": f"{ex['mde80_per_unit_x']:.4f}", "NPERM": 300,
}
T.update(DV.tex_fields(DV.EXP4))
T.update(DV.raw_fields("site_ring", DV.EXP4))
_vol = {r[0]: r[1] for r in DV.volume(DV.EXP4)[0]}
_ring_rows, _grid_rows = (n for k, n in _vol.items() if k.startswith("Landsat"))
T["NGRIDREAD"], T["NFARUSED"], T["NLSUSED"] = th(_grid_rows), th(_grid_rows * 16 // 25), th(_ring_rows + _grid_rows * 16 // 25)
TEX = (ROOT / "experiment4_description_template.tex").read_text()
for k, v in T.items():
    TEX = TEX.replace(f"@{k}@", str(v))
left = set(re.findall(r"@[A-Z0-9_]+@", TEX))
assert not left, left
(REP / "experiment4_description_en.tex").write_text(TEX)
r = subprocess.run(["tectonic", "-X", "compile", "--keep-logs", "experiment4_description_en.tex"], cwd=REP, capture_output=True, text=True)
print(r.stderr[-800:])
