"""Builds poster-scale figures (drawn at the printed column width, so fonts are as printed) and compiles the two A1 posters in reports/."""
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import hindcast_report_exp as X
import hindcast_report_model as M

ROOT = Path(__file__).resolve().parent
REP, FIG = ROOT / "reports", ROOT / "reports" / "figures"
BLUE, ORANGE, GREEN, SURF, INK, MUTED, GRID = "#1b365d", "#8b1e24", "#2e8b8b", "#ffffff", "#1d2939", "#475467", "#e4e7ec"
WEST = ["#8b1e24", "#1b365d", "#2e8b8b", "#c58b1b", "#667085"]
W = 8.7  # inches: inner width of the centre column of the tikzposter layout
plt.rcParams.update({"font.size": 17, "axes.titlesize": 19, "axes.labelsize": 17, "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 16,
                     "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def clean(ax, grid="y"):
    ax.set_facecolor(SURF)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    if grid:
        getattr(ax, f"{grid}axis").grid(True, color=GRID, lw=1.2)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, facecolor=SURF)
    plt.close(fig)


# ------------------------------------------------------------------ Experiment 4
def exp4_geometry():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.4), facecolor=SURF)
    off = (np.arange(5) - 2) * 600
    gx, gy = np.meshgrid(off, off)
    gx, gy = gx.ravel(), gy.ravel()
    far = (np.abs(gx) == 1200) | (np.abs(gy) == 1200)
    a.add_patch(plt.Rectangle((-1500, -1500), 3000, 3000, fill=False, ec=MUTED, lw=2))
    a.scatter(gx[far], gy[far], s=110, color=ORANGE, zorder=3)
    a.scatter(gx[~far], gy[~far], s=70, color=GRID, ec=MUTED, lw=1, zorder=3)
    a.scatter([0], [0], s=300, marker="*", color=INK, zorder=4)
    a.set_xlim(-1650, 1650), a.set_ylim(-1650, 1650), a.set_aspect("equal")
    a.set_xticks([-1000, 0, 1000]), a.set_yticks([-1000, 0, 1000])
    a.set_title("Far reference", loc="left", color=ORANGE, fontweight="bold")
    a.set_xlabel("metres east"), clean(a, None)
    ang = np.radians(np.arange(8) * 45)
    for r, col in ((60, GREEN), (120, BLUE)):
        b.add_patch(plt.Circle((0, 0), r, fill=False, ec=col, lw=2, ls="--"))
        b.scatter(r * np.cos(ang), r * np.sin(ang), s=110, color=col, zorder=3)
    b.scatter([0], [0], s=300, marker="*", color=INK, zorder=4)
    b.set_xlim(-140, 140), b.set_ylim(-140, 140), b.set_aspect("equal")
    b.set_xticks([-100, 0, 100]), b.set_yticks([-100, 0, 100])
    b.set_title("Stream edge", loc="left", color=GREEN, fontweight="bold")
    b.set_xlabel("metres east"), clean(b, None)
    fig.tight_layout()
    save(fig, "poster_exp4_geometry.png")


def exp4_data():
    y = pd.read_csv(REP / "riparian_greenness_experiment" / "yearly_means.csv")
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 4.4), sharex=True, facecolor=SURF)
    a.plot(y.year, y.D3, color=ORANGE, lw=3.5)
    a.set_title("Exposure (kg per m of river)", loc="left", color=ORANGE, fontweight="bold")
    a.set_xlim(1984, 2024)
    b.plot(y.year, y.ndvi_far, color=BLUE, lw=3.5, label="far from stream")
    b.plot(y.year, y.ndvi_ring, color=GREEN, lw=3.5, label="stream edge")
    b.set_title("Mean NDVI", loc="left", color=INK, fontweight="bold")
    b.legend(frameon=False, loc="lower right", ncol=1)
    for ax in (a, b):
        clean(ax)
    fig.tight_layout()
    save(fig, "poster_exp4_data.png")


# ------------------------------------------------------------------ hindcast
def hind_skill():
    reg = [t for t in M.TARGETS if M.KIND[t] == "reg"]
    cols = WEST
    fig, ax = plt.subplots(figsize=(W, 3.2), facecolor=SURF)
    for k, t in enumerate(reg):
        ax.plot(M.BUCKETS, [M.skill(t, "delta_bucket", b) for b in M.BUCKETS], marker="o", ms=9, lw=3.5, color=cols[k], label=M.SHORT[t])
    ax.axhline(0, color=MUTED, lw=1.5)
    ax.set_xlabel("Years from target year to anchor year")
    ax.set_ylabel("Error reduction (%)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, fontsize=15, columnspacing=1.0, handlelength=1.2)
    clean(ax)
    fig.tight_layout()
    save(fig, "poster_hind_skill.png")


def hind_trend():
    d = pd.read_parquet(M.RUN / "hindcast" / "hindcast_vri_like_1984_2001.parquet", columns=["year", "bclcs_l2_pred", "opening_flag_pred", "crown_closure_pred", "proj_height_1_pred"])
    g = d.groupby("year").agg(treed=("bclcs_l2_pred", lambda x: 100 * (x == "T").mean()), opening=("opening_flag_pred", lambda x: 100 * x.mean()),
                              cc=("crown_closure_pred", "mean"), h=("proj_height_1_pred", "mean"))
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.2), facecolor=SURF)
    for ax, c, ttl in zip(axes.ravel(), ["treed", "opening", "cc", "h"], ["Treed (%)", "Openings (%)", "Crown closure (%)", "Height (m)"]):
        ax.plot(g.index, g[c], color=BLUE, lw=3.5)
        ax.set_title(ttl, loc="left", fontweight="bold", fontsize=18)
        ax.set_xticks([1985, 1995])
        ax.locator_params(axis="y", nbins=4)
        clean(ax)
    fig.tight_layout(w_pad=3.0, h_pad=1.5)
    save(fig, "poster_hind_trend.png")


def hind_site_backtest():
    import json  # noqa: F401
    sb = pd.read_csv(ROOT / "vegetationtraining" / "runs" / "salmon_sites_v1" / "sites" / "site_backtest_summary.csv").set_index("variable")
    names = {"forest_pct": "Forest cover", "conifer_pct": "Conifer cover", "broadleaf_pct": "Broadleaf cover", "mixed_pct": "Mixed cover",
             "non_treed_veg_pct": "Non-treed veg.", "water_pct": "Water", "non_veg_land_pct": "Non-veg. land", "opening_pct": "Openings",
             "age_mean_w": "Age, mean", "age_median": "Age, median", "height_mean_w": "Height, mean", "height_median": "Height, median",
             "crown_closure_mean_w": "Crown closure, mean", "crown_closure_median": "Crown closure, median", "basal_area_mean_w": "Basal area, mean",
             "basal_area_median": "Basal area, median", "live_volume_125_mean_w": "Live volume"}
    order = list(names)
    raw = np.clip([sb.loc[v, "raw_change_lambda1_tau05_odd_skill_pct"] for v in order], -30, 12)
    tuned = [sb.loc[v, "skill_odd_pct"] for v in order]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(W, 5.0), facecolor=SURF)
    ax.barh(y - 0.2, raw, height=0.38, color=ORANGE, label="Full modeled change")
    ax.barh(y + 0.2, tuned, height=0.38, color=BLUE, label="After tuning")
    ax.axvline(0, color=MUTED, lw=1.5)
    ax.set_yticks(y), ax.set_yticklabels([names[v] for v in order], color=INK, fontsize=16)
    ax.invert_yaxis()
    ax.set_xlabel("Error reduction (%)")
    clean(ax, "x")
    fig.tight_layout()
    save(fig, "poster_hind_site_backtest.png")


def hind_ablation():
    E1n = X.exp12(REP / "experiment_all_rivers_hindcast", REP / "experiment_all_rivers_hindcast" / "experiment_table.parquet")
    E2n = X.exp12(REP / "experiment_hindcast", REP / "experiment_hindcast" / "experiment_table.parquet")
    tg = list(dict.fromkeys(E1n["a"].target))
    fig, ax = plt.subplots(figsize=(W, 5.0), facecolor=SURF)
    for k, (col, e, lab) in enumerate(((BLUE, E1n, "Exp. 1: all rivers"), (ORANGE, E2n, "Exp. 2: 205 rivers"))):
        dy = (k - 0.5) * 0.3
        dd = e["a"][e["a"].split == "temporal_test"].set_index("target").reindex(tg)
        for i, t in enumerate(tg):
            if pd.isna(dd.loc[t, "rel_gain_pct"]):
                continue
            r = dd.loc[t]
            sig = bool(r.salmon_helps or r.salmon_hurts)
            ax.plot([100 * r.ci_low / r.S3_error, 100 * r.ci_high / r.S3_error], [i + dy] * 2, color=col, lw=3, zorder=2)
            ax.plot(r.rel_gain_pct, i + dy, "o", ms=10, mfc=col if sig else SURF, mec=col, mew=2.5, zorder=3, label=lab if i == 0 else None)
    ax.axvline(0, color=MUTED, lw=1.5)
    lab = [X.tlabel(t).replace("$t{+}1$", "t+1").replace("mean $t{+}1..3$", "t+1..3") for t in tg]
    ax.set_yticks(range(len(tg))), ax.set_yticklabels(lab, color=INK, fontsize=15)
    ax.set_xlim(-26, 9)
    ax.invert_yaxis()
    ax.set_xlabel("Error change (%)")
    clean(ax, "x")
    fig.tight_layout()
    save(fig, "poster_hind_ablation.png")


if __name__ == "__main__":
    exp4_geometry(), exp4_data(), hind_skill(), hind_trend(), hind_site_backtest(), hind_ablation()
    for tex in ("poster_experiment4_a1.tex", "poster_hindcast_a1.tex"):
        if (REP / tex).exists():
            r = subprocess.run(["tectonic", "-X", "compile", "--keep-logs", tex], cwd=REP, capture_output=True, text=True)
            print(tex, r.returncode, [l for l in r.stderr.splitlines() if "error" in l.lower()][:5])
