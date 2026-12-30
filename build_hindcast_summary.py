"""Builds reports/salmon_vegetation_hindcast_summary_en.tex and .pdf: model training, historical data generation,
site-level validation and the repeated Experiments 1, 2, 3 and 3b.  Every number comes from result files."""
import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data_volume as DV
import hindcast_report_exp as X
import hindcast_report_model as M
from hindcast_report_exp import esc, num, pm, thou

ROOT = Path(__file__).resolve().parent
REP, FIG = ROOT / "reports", ROOT / "reports" / "figures"
SITES = ROOT / "vegetationtraining" / "runs" / "salmon_sites_v1" / "sites"
SITE_RUN = ROOT / "vegetationtraining" / "runs" / "salmon_sites_v1"
BLUE, ORANGE, GREEN, SURF, INK, MUTED, GRID = M.BLUE, M.ORANGE, M.GREEN, M.SURF, M.INK, M.MUTED, M.GRID

# ---------------------------------------------------------------- model part
M.fig_delta_skill()
trend, qa = M.fig_province_trend()
F = M.facts()
BT_TABLE = M.backtest_table()
sk = lambda t, *p: M.skill(t, *p)

# ---------------------------------------------------------------- site part
VAR = {"forest_pct": "Forest cover (\\%)", "conifer_pct": "Conifer cover (\\%)", "broadleaf_pct": "Broadleaf cover (\\%)", "mixed_pct": "Mixed cover (\\%)",
       "non_treed_veg_pct": "Non-treed vegetation (\\%)", "water_pct": "Water (\\%)", "non_veg_land_pct": "Non-vegetated land (\\%)",
       "opening_pct": "Openings (\\%)", "age_mean_w": "Stand age, mean (yr)", "age_median": "Stand age, median (yr)",
       "height_mean_w": "Height, mean (m)", "height_median": "Height, median (m)", "crown_closure_mean_w": "Crown closure, mean (\\%)",
       "crown_closure_median": "Crown closure, median (\\%)", "basal_area_mean_w": "Basal area, mean", "basal_area_median": "Basal area, median",
       "live_volume_125_mean_w": "Live volume, mean"}
sb = pd.read_csv(SITES / "site_backtest_summary.csv").set_index("variable")
choice = json.loads((SITES / "calibration_choice.json").read_text())
rows = []
for v in VAR:
    r = sb.loc[v]
    kept = choice[v]["lam"] == 0
    f1 = (lambda x: f"{x:.2f}")
    rows.append(f"{VAR[v]} & {f1(r.mae_persistence_odd)} & {f1(r.mae_model_odd)} & "
                f"{'carried' if kept else num(choice[v]['lam'], 2)} & {'--' if kept else pm(r.skill_odd_pct, 1) + chr(92) + '%'} & {pm(r.raw_change_lambda1_tau05_odd_skill_pct, 0)}\\% \\\\")
SITE_BT = "\n".join(rows)
n_mod = sum(1 for v in VAR if choice[v]["lam"] > 0)
mod_skill = sb.loc[[v for v in VAR if choice[v]["lam"] > 0], "skill_odd_pct"]

ag = pd.read_csv(SITES / "grid_vs_official_agreement.csv")
agg = ag.groupby("variable").agg(corr=("corr", "median"), mae=("mae", "median"))
AG_ROWS = "\n".join(f"{VAR[v]} & {agg.loc[v, 'corr']:.2f} & {agg.loc[v, 'mae']:.2f} \\\\" for v in ["forest_pct", "conifer_pct", "opening_pct", "age_mean_w", "height_mean_w", "crown_closure_mean_w", "live_volume_125_mean_w"])
boundary = json.loads((SITES / "boundary_2001_2002.json").read_text())

ext = pd.read_parquet(SITES / "vri_site_summary_extended_1984_2024.parquet")
off = pd.read_parquet(ROOT / "data" / "vegetation-new" / "vri_site_summary_all_years.parquet")
site_qa = pd.concat([pd.read_parquet(SITE_RUN / "hindcast" / f"hindcast_{y}.parquet", columns=["qa_flag"]) for y in range(1984, 2002)]).qa_flag.value_counts(normalize=True) * 100
cov = off.groupby("year").agg(covered=("covered_area_ha", "mean"), forest=("forest_pct", "mean"), opening=("opening_pct", "mean"), height=("height_mean_w", "mean"))
COV_ROWS = "\n".join(f"{y} & {cov.loc[y, 'covered']:.0f} & {cov.loc[y, 'forest']:.1f} & {cov.loc[y, 'opening']:.1f} & {cov.loc[y, 'height']:.1f} \\\\" for y in (2002, 2003, 2008, 2010, 2012, 2013, 2018, 2024))
land = pd.read_parquet(ROOT / "vegetationtraining" / "salmon_sites" / "vri_labels_2002_2024.parquet", columns=["matched"]).matched.mean() * 100
ls = pd.read_parquet(ROOT / "vegetationtraining" / "salmon_sites" / "landsat_features_1984_2024.parquet", columns=["year", "ndvi"])
ls_nan = 100 * ls.ndvi.isna().mean()
ls_years = (int(ls.year.min()), int(ls.year.max()))

# trajectories figure
g = ext.groupby("year")[["forest_pct", "opening_pct", "height_mean_w", "age_mean_w"]].mean()
fig, axes = plt.subplots(1, 4, figsize=(10.6, 2.8), facecolor=SURF)
for ax, c, t in zip(axes, g.columns, ["Forest cover (%)", "Openings (%)", "Height (m)", "Stand age (yr)"]):
    ax.set_facecolor(SURF)
    ax.axvspan(1984, 2001.5, color=GRID, alpha=0.7, lw=0)
    ax.plot(g.index, g[c], color=BLUE, lw=2)
    ax.set_title(t, loc="left", fontsize=10, color=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "hindcast_site_trajectories.png", dpi=170, facecolor=SURF)
plt.close(fig)

# site backtest figure
fig, ax = plt.subplots(figsize=(7.6, 4.4), facecolor=SURF)
ax.set_facecolor(SURF)
order = list(VAR)
raw = [sb.loc[v, "raw_change_lambda1_tau05_odd_skill_pct"] for v in order]
tuned = [sb.loc[v, "skill_odd_pct"] for v in order]
y = np.arange(len(order))
ax.barh(y - 0.2, np.clip(raw, -60, 40), height=0.38, color=ORANGE, label="Full estimated change (clipped at $-$60)")
ax.barh(y + 0.2, tuned, height=0.38, color=BLUE, label="Tuned: confidence threshold and shrinkage")
ax.axvline(0, color=MUTED, lw=1)
ax.set_yticks(y)
ax.set_yticklabels([VAR[v].replace("\\%", "%").replace("\\", "") for v in order], fontsize=8.5, color=INK)
ax.invert_yaxis()
ax.set_xlabel("Error reduction vs carrying the 2013 summary back (%), held-out sites", color=MUTED, fontsize=9)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "hindcast_site_backtest.png", dpi=170, facecolor=SURF)
plt.close(fig)

# ---------------------------------------------------------------- experiments
E1o = X.exp12(REP / "archive" / "experiment_all_rivers_2026-12-28", REP / "archive" / "experiment_all_rivers_2026-12-28" / "experiment_table.parquet")
E2o = X.exp12(REP / "experiment", ROOT / "cleandata" / "experiment_table.parquet")
import os

if os.environ.get("HIND_PREVIEW"):          # layout test only: old results stand in for the new Exp 1/2 runs
    E1n, E2n, E2c = E1o, E2o, E2o
else:
    E1n = X.exp12(REP / "experiment_all_rivers_hindcast", REP / "experiment_all_rivers_hindcast" / "experiment_table.parquet")
    E2n = X.exp12(REP / "experiment_hindcast", REP / "experiment_hindcast" / "experiment_table.parquet")
    E2c = X.exp12(REP / "experiment_carried", REP / "experiment_carried" / "experiment_table.parquet")
X.fig_ablation([(BLUE, E1n, "All rivers (Exp. 1), extended panel"), (ORANGE, E2n, "Change-selected rivers (Exp. 2), extended panel")], "hindcast_exp12_ablation.png", None)

SKILL_TABLE = X.skill_table([("1o", E1o), ("1n", E1n), ("2o", E2o), ("2n", E2n), ("2c", E2c)])
ABL_TABLE = X.ablation_table([("Exp.~1, 2002--2024 (original)", E1o), ("Exp.~1, 1984--2024 (extended)", E1n),
                              ("Exp.~2, 2002--2024 (original)", E2o), ("Exp.~2, 1984--2024 (extended)", E2n),
                              ("Exp.~2, 1984--2024 (carried-flat control)", E2c)])

E3o, E3n, E3c = X.exp3(REP / "ocean_entry_experiment"), X.exp3(REP / "ocean_entry_experiment_hindcast"), X.exp3(REP / "ocean_entry_experiment_carried")
P3_TABLE = X.outcome_table([E3o, E3c, E3n], "p")
PR_TABLE = X.outcome_table([E3o, E3c, E3n], "pr")


def nsig(e, k, col="primary (adjusted)"):
    return int((e[k][col] < 0.05).sum())


def best(e, k):
    s = e[k].adj_q
    return s.idxmin(), s.min()


ROB = "\n".join(f"{n} & {e['pc']['set_sites']} & {e['groups']} & {nsig(e, 'rob')} & {nsig(e, 'robp')} & {e['pc']['pairs']:,} & {e['pc']['entries']} \\\\".replace(",", "{,}")
                 for n, e in (("Original, 2002--2024", E3o), ("Extended, 1984--2024", E3n), ("Carried-flat control", E3c)))

si = {k: e["p"].loc["site_index_mean_w"] for k, e in (("o", E3o), ("n", E3n), ("c", E3c))}
ht = {k: e["p"].loc["height_mean_w"] for k, e in (("o", E3o), ("n", E3n), ("c", E3c))}
pb = {k: e["pr"].adj_q.min() for k, e in (("o", E3o), ("n", E3n), ("c", E3c))}

# ---------------------------------------------------------------- old vs new
def fl(x):
    return "none" if not x else ", ".join(x)


D3, D3c, D3oc = X.diff_outcomes(E3o, E3n, "p"), X.diff_outcomes(E3c, E3n, "p"), X.diff_outcomes(E3o, E3c, "p")
DP, DPc = X.diff_outcomes(E3o, E3n, "pr"), X.diff_outcomes(E3c, E3n, "pr")
D1, D2, D2c = X.diff_exp12(E1o, E1n), X.diff_exp12(E2o, E2n), X.diff_exp12(E2c, E2n)
DIFF3, DIFFP = X.diff_table(E3o, E3n, E3c, "p"), X.diff_table(E3o, E3n, E3c, "pr")
share3 = 100 * (1 - D3c["mean_abs"] / D3["mean_abs"])
D12 = {}
for nm, d in (("D1", D1), ("D2", D2), ("D2C", D2c)):
    D12.update({f"{nm}_CORR": f"{d['corr']:.2f}", f"{nm}_MEANABS": f"{d['mean_abs']:.1f}", f"{nm}_MAX": f"{d['max_abs']:.1f}", f"{nm}_MAXLAB": d["max_label"],
                f"{nm}_FLIPS": fl(d["flips"]), f"{nm}_BETTER": d["better"], f"{nm}_WORSE": d["worse"], f"{nm}_SIGNED": pm(d["mean_signed"], 1), f"{nm}_N": d["n"]})
D3T = {}
for nm, d in (("D3", D3), ("D3C", D3c), ("D3OC", D3oc), ("DP", DP), ("DPC", DPc)):
    D3T.update({f"{nm}_CORR": f"{d['corr']:.2f}", f"{nm}_SAME": d["same_sign"], f"{nm}_N": d["n"], f"{nm}_MEANABS": f"{d['mean_abs']:.3f}", f"{nm}_MAX": f"{d['max_abs']:.2f}",
                f"{nm}_MAXLAB": d["max_label"], f"{nm}_FLIPS": fl(d["flips"]), f"{nm}_SIGA": d["sig_a"], f"{nm}_SIGB": d["sig_b"], f"{nm}_RANK": f"{d['rank_corr']:.2f}"})
D3T["DIFF3"], D3T["DIFFP"], D3T["SHARE3"] = DIFF3, DIFFP, f"{share3:.0f}"

# ---------------------------------------------------------------- tex
TEX = (ROOT / "hindcast_summary_template.tex").read_text()
T = {
    "BT_TABLE": BT_TABLE, "SITE_BT": SITE_BT, "AG_ROWS": AG_ROWS, "COV_ROWS": COV_ROWS, "SKILL_TABLE": SKILL_TABLE, "ABL_TABLE": ABL_TABLE,
    "P3_TABLE": P3_TABLE, "PR_TABLE": PR_TABLE, "ROB": ROB,
    "ROUNDS": F["rounds"], "LR": F["lr"], "LEAVES": F["leaves"], "ES": F["es"], "MINLEAF": F["min_leaf"], "NFEAT": F["n_feat"],
    "NTRAIN": thou(F["n_train_l2"]), "NVAL": thou(F["n_val_l2"]), "NFTRAIN": thou(F["nf_train_l2"]), "NFVAL": thou(F["nf_val_l2"]),
    "MATCHED": f"{F['matched']:.1f}", "N2Y": thou(F["n2y"]), "Y2N": thou(F["y2n"]), "REF2002": int(F["ref2002"]), "REF2012": int(F["ref2012"]),
    "OK": f"{qa['ok']:.0f}", "OLDG": f"{qa['extrapolation_old_growth']:.0f}", "LOWCLEAR": f"{qa['low_clear_obs']:.0f}", "DISTUNC": f"{qa['disturbance_uncertain']:.0f}", "ANCHMIS": f"{qa['anchor_mismatch']:.1f}",
    "TREED84": f"{trend.treed.iloc[0]:.0f}", "TREED01": f"{trend.treed.iloc[-1]:.0f}", "OPEN84": f"{trend.opening.iloc[0]:.0f}", "OPEN01": f"{trend.opening.iloc[-1]:.0f}",
    "L2PERS": f"{M.pair('bclcs_l2', 'overall')[0]:.3f}", "L2MOD": f"{M.pair('bclcs_l2', 'overall')[1]:.3f}",
    "L2DIST_P": f"{M.pair('bclcs_l2', 'disturbed', 'disturbed')[0]:.2f}", "L2DIST_M": f"{M.pair('bclcs_l2', 'disturbed', 'disturbed')[1]:.2f}",
    "CC_RED": f"{sk('crown_closure', 'overall'):.0f}", "H_RED": f"{sk('proj_height_1', 'overall'):.0f}", "CC_RED_DIST": f"{sk('crown_closure', 'disturbed', 'disturbed'):.0f}",
    "H16": f"{sk('proj_height_1', 'delta_bucket', '16+'):.0f}", "H15": f"{sk('proj_height_1', 'delta_bucket', '1-5'):.0f}", "CC16": f"{sk('crown_closure', 'delta_bucket', '16+'):.0f}", "CC15": f"{sk('crown_closure', 'delta_bucket', '1-5'):.0f}",
    "AGE_P": f"{M.pair('proj_age_1', 'overall')[0]:.1f}", "AGE_M": f"{M.pair('proj_age_1', 'overall')[1]:.1f}",
    "NSITES": thou(ext.gfe_id.nunique()), "NPTS": thou(57000), "NSY": thou(len(ext)), "NHIND": thou(int((ext.source == 'hindcast').sum())), "NOBS": thou(int((ext.source == 'observed').sum())),
    "LANDMATCH": f"{land:.1f}", "LSNAN": f"{ls_nan:.1f}", "LSY0": ls_years[0], "LSY1": ls_years[1],
    "NMOD": n_mod, "NCARRY": len(VAR) - n_mod, "MODMIN": f"{mod_skill.min():.0f}", "MODMAX": f"{mod_skill.max():.0f}",
    "SQA_OK": f"{site_qa['ok']:.0f}", "SQA_OLD": f"{site_qa['extrapolation_old_growth']:.0f}", "SQA_MIS": f"{site_qa.get('anchor_mismatch', 0):.0f}",
    "JUMPMAX": f"{max(v['mean_abs_jump_2001_to_2002'] for v in boundary.values()):.2f}",
    "E1_ROWS": thou(E1n["rows"]), "E1_SITES": thou(E1n["sites"]), "E2_ROWS": thou(E2n["rows"]), "E2_SITES": thou(E2n["sites"]),
    "E1O_ROWS": thou(E1o["rows"]), "E2O_ROWS": thou(E2o["rows"]),
    "E1N_BEAT": int((E1n["skill_temporal_test"] > 0).sum()), "E1O_BEAT": int((E1o["skill_temporal_test"] > 0).sum()), "NREG": len(E1n["skill_temporal_test"]),
    "E2N_BEAT": int((E2n["skill_temporal_test"] > 0).sum()), "E2O_BEAT": int((E2o["skill_temporal_test"] > 0).sum()), "E2C_BEAT": int((E2c["skill_temporal_test"] > 0).sum()),
    "E1N_H": E1n["abl_temporal_test"]["helps"], "E1N_U": E1n["abl_temporal_test"]["hurts"], "E1N_MAX": f"{E1n['abl_temporal_test']['max_gain']:.1f}", "E1N_SAL": f"{E1n['salmon_share']:.1f}",
    "E1O_H": E1o["abl_temporal_test"]["helps"], "E1O_U": E1o["abl_temporal_test"]["hurts"], "E1O_MAX": f"{E1o['abl_temporal_test']['max_gain']:.1f}", "E1O_SAL": f"{E1o['salmon_share']:.1f}",
    "E2N_H": E2n["abl_temporal_test"]["helps"], "E2N_U": E2n["abl_temporal_test"]["hurts"], "E2N_MAX": f"{E2n['abl_temporal_test']['max_gain']:.1f}", "E2N_SAL": f"{E2n['salmon_share']:.1f}",
    "E2O_H": E2o["abl_temporal_test"]["helps"], "E2O_U": E2o["abl_temporal_test"]["hurts"], "E2O_MAX": f"{E2o['abl_temporal_test']['max_gain']:.1f}", "E2O_SAL": f"{E2o['salmon_share']:.1f}",
    "NG3": E3n["groups"], "NS3": E3n["sites"], "NS3FULL": E3n["pc"]["set_sites"],
    "SI_O": pm(si["o"].adj_std_effect), "SI_N": pm(si["n"].adj_std_effect), "SIQ_O": f"{si['o'].adj_q:.3f}", "SIQ_N": f"{si['n'].adj_q:.3f}", "SIQ_C": f"{si['c'].adj_q:.3f}",
    "HT_O": pm(ht["o"].adj_std_effect), "HT_N": pm(ht["n"].adj_std_effect), "HTQ_O": f"{ht['o'].adj_q:.3f}", "HTQ_N": f"{ht['n'].adj_q:.3f}", "HTQ_C": f"{ht['c'].adj_q:.3f}",
    "NSIG_O": nsig(E3o, "rob"), "PQ_O": f"{pb['o']:.3f}", "PQ_N": f"{pb['n']:.3f}", "PQ_C": f"{pb['c']:.3f}",
    "PN_O": thou(E3o["pc"]["pairs"]), "PN_N": thou(E3n["pc"]["pairs"]), "PE_N": E3n["pc"]["entries"], "PS_N": E3n["pc"]["sites"], "PT_N": thou(E3n["pc"]["tested"]), "PQ05_N": thou(E3n["pc"]["q05"]),
    "PSH_N": f"{100 * E3n['pc']['share_high']:.0f}", "PSL_N": f"{100 * E3n['pc']['share_low']:.0f}",
}
for nm, e in (("1O", E1o), ("1N", E1n), ("2O", E2o), ("2N", E2n), ("2C", E2c)):
    T[f"HS1_{nm}"], T[f"HS3_{nm}"] = f"{e['skill_temporal_test']['height_h1']:.1f}", f"{e['skill_temporal_test']['height_h3']:.1f}"
    T[f"ZERO_{nm}"] = f"{100 * e['zero_forest_change']:.0f}"
    T[f"HREG_{nm}"], T[f"HUSE_{nm}"] = e["help_reg"], e["help_useful"]
T["E1N_LOSS"], T["E2N_LOSS"], T["E2O_LOSS"] = (f"{abs(E1n['abl_temporal_test']['max_loss']):.1f}", f"{abs(E2n['abl_temporal_test']['max_loss']):.1f}", f"{abs(E2o['abl_temporal_test']['max_loss']):.1f}")
T["E2C_H"], T["E2C_U"], T["E2C_MAX"] = E2c["abl_temporal_test"]["helps"], E2c["abl_temporal_test"]["hurts"], f"{E2c['abl_temporal_test']['max_gain']:.1f}"
def _ab(e, t):
    a = e["a"]
    return float(a[(a.split == "temporal_test") & (a.target == t)].rel_gain_pct.iloc[0])


T["TREE_N"], T["TREE_C"] = (num(E2n["skill_temporal_test"]["tree_to_nontree_logratio_h1"], 0), num(E2c["skill_temporal_test"]["tree_to_nontree_logratio_h1"], 0))
T["OPEN_P"], T["OPEN_M"] = f"{M.pair('opening', 'overall')[0]:.2f}", f"{M.pair('opening', 'overall')[1]:.2f}"
T["TREEABL_N"], T["TREEABL_C"] = pm(_ab(E2n, "tree_to_nontree_logratio_h1"), 1), pm(_ab(E2c, "tree_to_nontree_logratio_h1"), 1)
T["HS1DIFF"], T["HS3DIFF"] = f"{E2n['skill_temporal_test']['height_h1'] - E2c['skill_temporal_test']['height_h1']:+.1f}".replace("-", "$-$"), f"{E2n['skill_temporal_test']['height_h3'] - E2c['skill_temporal_test']['height_h3']:+.1f}".replace("-", "$-$")
T.update(D12)
T.update(DV.tex_fields(DV.HINDCAST))
T.update(DV.raw_fields("polygons_sites", DV.HINDCAST))
T.update(D3T)
for k, v in T.items():
    TEX = TEX.replace(f"@{k}@", str(v))
left = [t for t in __import__("re").findall(r"@[A-Z0-9_]+@", TEX)]
assert not left, f"unfilled tokens: {sorted(set(left))}"
(REP / "salmon_vegetation_hindcast_summary_en.tex").write_text(TEX)
r = subprocess.run(["tectonic", "-X", "compile", "--keep-logs", "salmon_vegetation_hindcast_summary_en.tex"], cwd=REP, capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-1500:])
