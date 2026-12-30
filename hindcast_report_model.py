"""Report parts about the hindcast model: backtest tables and figures from the vri_hindcast_v2 run."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "vegetationtraining" / "runs" / "vri_hindcast_v2"
FIG = ROOT / "reports" / "figures"
BLUE, ORANGE, GREEN, SURF, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1b7f5c", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

LABEL = {"bclcs_l2": "Land cover (treed / non-treed / land / water)", "bclcs_l4": "Cover detail (conifer / broadleaf / mixed / ...)",
         "opening": "Opening flag", "crown_closure": "Crown closure (\\%)", "proj_height_1": "Height (m)",
         "basal_area": "Basal area (m$^2$/ha)", "live_stand_vol_125": "Live volume (m$^3$/ha)", "proj_age_1": "Age (years)"}
SHORT = {"bclcs_l2": "Land cover", "bclcs_l4": "Cover detail", "opening": "Opening flag", "crown_closure": "Crown closure",
         "proj_height_1": "Height", "basal_area": "Basal area", "live_stand_vol_125": "Live volume", "proj_age_1": "Age"}
BUCKETS = ["1-5", "6-10", "11-15", "16+"]


def jl(p):
    return json.loads(Path(p).read_text())


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "$-$")


CFG = jl(RUN / "config.json")
TARGETS = CFG["targets"]
BASE = {t: jl(RUN / "baseline" / f"{t}.json") for t in TARGETS}
EVAL = {t: jl(RUN / "evaluate" / f"{t}.json") for t in TARGETS}
META_T = {t: jl(RUN / "train" / f"{t}.meta.json") for t in TARGETS}
META_F = {t: jl(RUN / "final_train" / f"{t}.meta.json") for t in TARGETS}
AUDIT = jl(RUN / "audit" / "audit.json")
KIND = {t: BASE[t]["kind"] for t in TARGETS}
MET = {t: ("mae" if KIND[t] == "reg" else "macro_f1") for t in TARGETS}


def get(d, *path):
    for k in path:
        d = d.get(k, {}) if isinstance(d, dict) else {}
    return d if not isinstance(d, dict) or d else None


def pair(t, *path):
    b = get(BASE[t]["backtest"], *path)
    m = get(EVAL[t]["backtest"], *path)
    return (b or {}).get(MET[t]), (m or {}).get(MET[t])


def skill(t, *path):
    b, m = pair(t, *path)
    if b is None or m is None:
        return np.nan
    return 100 * (1 - m / b) if KIND[t] == "reg" else 100 * (m - b)


def backtest_table():
    rows = []
    for t in TARGETS:
        fmt = (lambda x: f"{x:.3f}") if KIND[t] != "reg" else (lambda x: f"{x:.1f}")
        cells = []
        for path in (("overall",), ("disturbed", "undisturbed"), ("disturbed", "disturbed"), ("delta_bucket", "16+")):
            b, m = pair(t, *path)
            cells += ["--", "--"] if b is None else [fmt(b), r"\hl{" + fmt(m) + "}" if (m < b if KIND[t] == "reg" else m > b) else fmt(m)]
        n = BASE[t]["backtest"]["overall"]["n"]
        rows.append(f"{LABEL[t]} & {'MAE' if KIND[t] == 'reg' else 'macro-F1'} & {n:,} & " .replace(",", "{,}") + " & ".join(cells) + r" \\")
    return "\n".join(rows)


def fig_delta_skill():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), facecolor=SURF)
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    reg = [t for t in TARGETS if KIND[t] == "reg"]
    clf = [t for t in TARGETS if KIND[t] != "reg"]
    for ax, ts, ttl, yl in ((axes[0], reg, "Regression targets", "Error reduction vs persistence (%)"),
                            (axes[1], clf, "Classification targets", "Macro-F1 gain vs persistence (points)")):
        ax.set_facecolor(SURF)
        for k, t in enumerate(ts):
            y = [skill(t, "delta_bucket", b) for b in BUCKETS]
            ax.plot(BUCKETS, y, marker="o", lw=2, color=cols[k], label=SHORT[t])
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_title(ttl, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("Years between target year and VRI anchor year", color=MUTED, fontsize=9)
        ax.set_ylabel(yl, color=MUTED, fontsize=9)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "hindcast_skill_by_delta.png", dpi=170, facecolor=SURF)
    plt.close(fig)


def fig_province_trend():
    d = pd.read_parquet(RUN / "hindcast" / "hindcast_vri_like_1984_2001.parquet",
                        columns=["year", "bclcs_l2_pred", "opening_flag_pred", "crown_closure_pred", "proj_height_1_pred", "qa_flag"])
    g = d.groupby("year").agg(treed=("bclcs_l2_pred", lambda x: 100 * (x == "T").mean()), opening=("opening_flag_pred", lambda x: 100 * x.mean()),
                              cc=("crown_closure_pred", "mean"), h=("proj_height_1_pred", "mean"))
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 2.7), facecolor=SURF)
    for ax, c, ttl in zip(axes, ["treed", "opening", "cc", "h"], ["Treed share (%)", "Openings (%)", "Crown closure (%)", "Height (m)"]):
        ax.set_facecolor(SURF)
        ax.plot(g.index, g[c], color=BLUE, lw=2)
        ax.set_title(ttl, loc="left", fontsize=10, color=INK)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, length=0, labelsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "hindcast_province_trend.png", dpi=170, facecolor=SURF)
    plt.close(fig)
    qa = d.qa_flag.value_counts(normalize=True) * 100
    return g, qa


def facts():
    f = {}
    f["rounds"], f["lr"], f["leaves"] = CFG["rounds"], CFG["learning_rate"], CFG["num_leaves"]
    f["es"], f["min_leaf"] = CFG["early_stopping_rounds"], CFG["min_data_in_leaf"]
    f["n_train_l2"], f["n_val_l2"] = META_T["bclcs_l2"]["n_train"], META_T["bclcs_l2"]["n_val"]
    f["nf_train_l2"], f["nf_val_l2"] = META_F["bclcs_l2"]["n_train"], META_F["bclcs_l2"]["n_val"]
    f["n_feat"] = len(META_T["bclcs_l2"]["features"])
    f["matched"] = 100 * AUDIT["matched_rate"]
    f["n2y"], f["y2n"] = AUDIT["opening_N_to_Y_2002_2024"], AUDIT["opening_Y_to_N_2002_2024"]
    f["ref2002"], f["ref2012"] = AUDIT["ref_year_median_by_year"]["2002"], AUDIT["ref_year_median_by_year"]["2012"]
    return f
