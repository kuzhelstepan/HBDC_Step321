"""Builds reports/salmon_vegetation_experiments_summary_en.tex (+ figure) from the experiment result CSVs."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REP = ROOT / "reports"
E1 = REP / "archive" / "experiment_all_rivers_2026-12-28"
E2 = REP / "experiment"
E3 = REP / "ocean_entry_experiment"
FIG = REP / "figures"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, SURF, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def esc(s):
    return str(s).replace("\\", r"\textbackslash{}").replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("#", r"\#")


def pm(x, d=2):
    return f"{x:+.{d}f}".replace("-", "$-$")


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "$-$")


BASE = {"vegetated_nonwater_pct": "Vegetated non-water", "tree_to_nontree_logratio": "Tree : non-tree (log)", "conifer_share": "Conifer share",
        "broadleaf_share": "Broadleaf share", "forest_pct": "Forest cover", "crown_closure": "Crown closure", "height": "Canopy height", "opening_pct": "Openings"}


def tlabel(t):
    if t == "forest_loss_3yr":
        return "Forest loss over 3 yr"
    if t == "vegetation_decline_flag":
        return "Decline flag"
    if t == "disturbance_flag":
        return "Disturbance flag"
    b, h = t.rsplit("_h", 1)
    return f"{BASE[b]}, " + ("$t{+}1$" if h == "1" else "mean $t{+}1..3$")


# ---------------------------------------------------------------- experiments 1 and 2
r1, r2 = pd.read_csv(E1 / "results_regression_mae.csv"), pd.read_csv(E2 / "results_regression_mae.csv")
a1, a2 = pd.read_csv(E1 / "salmon_ablation.csv"), pd.read_csv(E2 / "salmon_ablation.csv")
c1, c2 = pd.read_csv(E1 / "results_classification.csv"), pd.read_csv(E2 / "results_classification.csv")
m1, m2 = pd.read_csv(E1 / "results_metrics.csv"), pd.read_csv(E2 / "results_metrics.csv")
g1, g2 = pd.read_csv(E1 / "feature_importance_by_group.csv", index_col=0), pd.read_csv(E2 / "feature_importance_by_group.csv", index_col=0)
sel = pd.read_csv(E2 / "salmon_presence_change_tests.csv")

SK = ["skill_S2_%", "skill_S3_%", "skill_S4_%"]


def best_skill(r, split):
    x = r[r.split == split].set_index("target")[SK].max(axis=1)
    return x


def beats(r, split):
    x = best_skill(r, split)
    return int((x > 0).sum()), len(x)


b1t, b1s, b2t, b2s = (best_skill(r1, "temporal_test"), best_skill(r1, "spatial_oof"), best_skill(r2, "temporal_test"), best_skill(r2, "spatial_oof"))
n1t, n1s, n2t, n2s = beats(r1, "temporal_test"), beats(r1, "spatial_oof"), beats(r2, "temporal_test"), beats(r2, "spatial_oof")


def cell(x):
    return "--" if pd.isna(x) else (r"\hl{" + f"{x:+.1f}".replace("-", "$-$") + "}" if x > 0 else f"{x:+.1f}".replace("-", "$-$"))


skill_rows = []
for t in sorted(b1t.index, key=lambda t: (t == "forest_loss_3yr", t)):
    skill_rows.append(f"{tlabel(t)} & {cell(b1t.get(t))} & {cell(b1s.get(t))} & {cell(b2t.get(t))} & {cell(b2s.get(t))} \\\\")
SKILL_TABLE = "\n".join(skill_rows)


def abl_counts(a):
    out = {}
    for s in ("temporal_test", "spatial_oof"):
        x = a[a.split == s]
        out[s] = (int(x.salmon_helps.sum()), int(x.salmon_hurts.sum()), len(x), float(x.rel_gain_pct.abs().max()), float(x[x.salmon_helps].rel_gain_pct.max()) if x.salmon_helps.any() else float("nan"))
    return out


ab1, ab2 = abl_counts(a1), abl_counts(a2)
worst2 = a2[a2.salmon_hurts].sort_values('rel_gain_pct').iloc[0]
ABL_TABLE = "\n".join([
    f"All rivers (Exp.~1) & {ab1['temporal_test'][0]} / {ab1['temporal_test'][1]} & {ab1['spatial_oof'][0]} / {ab1['spatial_oof'][1]} & {ab1['temporal_test'][2]} & {100 * g1.salmon.mean():.1f}\\% & {100 * g1.salmon.max():.1f}\\% \\\\",
    f"Change-selected rivers (Exp.~2) & {ab2['temporal_test'][0]} / {ab2['temporal_test'][1]} & {ab2['spatial_oof'][0]} / {ab2['spatial_oof'][1]} & {ab2['temporal_test'][2]} & {100 * g2.salmon.mean():.1f}\\% & {100 * g2.salmon.max():.1f}\\% \\\\"])


def auc_row(c, name):
    rows = []
    for tgt in ("vegetation_decline_flag", "disturbance_flag"):
        for split in ("temporal_test", "spatial_oof"):
            x = c[(c.target == tgt) & (c.split == split)].set_index("model").ROC_AUC
            rows.append(f"{name} & {tlabel(tgt)} & {'Temporal test' if split == 'temporal_test' else 'Spatial CV'} & {x.get('S1_persistence', np.nan):.2f} & {x.get('S3_plus_site', np.nan):.2f} & {x.get('S4_plus_salmon', np.nan):.2f} \\\\")
    return rows


CLF_TABLE = "\n".join(auc_row(c1, "Exp.~1") + [r"\midrule"] + auc_row(c2, "Exp.~2"))

# ablation figure: relative change in error from adding salmon, both experiments
fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.4), sharey=True, facecolor=SURF)
tg = list(dict.fromkeys(a1.target))
for ax, split, title in zip(axes, ("temporal_test", "spatial_oof"), ("Temporal test (2017 onward)", "Spatial block CV")):
    ax.set_facecolor(SURF)
    for k, (a, col, dy) in enumerate(((a1, BLUE, 0.17), (a2, ORANGE, -0.17))):
        d = a[a.split == split].set_index("target").reindex(tg)
        for i, t in enumerate(tg):
            if t not in d.index or pd.isna(d.loc[t, "rel_gain_pct"]):
                continue
            r = d.loc[t]
            lo, hi = 100 * r.ci_low / r.S3_error, 100 * r.ci_high / r.S3_error
            sig = bool(r.salmon_helps or r.salmon_hurts)
            ax.plot([lo, hi], [i + dy] * 2, color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(r.rel_gain_pct, i + dy, "o", ms=7, mfc=col if sig else SURF, mec=col, mew=2, zorder=3)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_title(title, color=INK, fontsize=10.5, loc="left")
    ax.set_xlabel("Error reduction from adding salmon history (%)", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
axes[0].set_yticks(range(len(tg)))
axes[0].set_yticklabels([tlabel(t).replace("$t{+}1$", "t+1").replace("mean $t{+}1..3$", "mean t+1..3") for t in tg], color=INK, fontsize=8.5)
axes[0].invert_yaxis()
h = [plt.Line2D([], [], marker="o", ls="-", color=BLUE, ms=7, lw=2, label="All rivers (Exp. 1)"),
     plt.Line2D([], [], marker="o", ls="-", color=ORANGE, ms=7, lw=2, label="Change-selected rivers (Exp. 2)"),
     plt.Line2D([], [], marker="o", ls="", color=MUTED, mfc=SURF, ms=7, mew=2, label="Hollow: interval includes 0")]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(FIG / "exp12_salmon_ablation.png", dpi=170, facecolor=SURF)
plt.close(fig)

# ---------------------------------------------------------------- experiment 2 selection
n_tested, n_sel = len(sel), int(sel.selected.sum())
s = sel[sel.selected]
n_lost, n_gain = int((s.change == "lost").sum()), int((s.change == "gained").sum())
pe = s.groupby("change")[["presence_early", "presence_late"]].mean()

# ---------------------------------------------------------------- experiment 3
p3 = pd.read_csv(E3 / "results_primary.csv")
bal = pd.read_csv(E3 / "balance_within_entry.csv")
rob = pd.read_csv(E3 / "robustness_std_effects.csv")
robq = pd.read_csv(E3 / "robustness_q_values.csv")
grp = pd.read_csv(E3 / "ocean_entry_groups.csv")
rob = rob.rename(columns={rob.columns[0]: "key", rob.columns[1]: "label"}).set_index("key")
robq = robq.rename(columns={robq.columns[0]: "key"}).set_index("key")
variants = [c for c in rob.columns if c != "label"]

BALN = {"clim_elevation_m": "Elevation", "gdd5": "Growing degree days", "grow_precip": "Growing-season precipitation", "winter_snow": "Winter snowfall",
        "log_river_length": "log river length", "river_stream_order_max": "Maximum stream order", "log_covered_area": "log covered area",
        "presence_share": "Presence share (defines the classes)", "n_surveyed": "Surveyed years"}
BAL_TABLE = "\n".join(f"{BALN[r.variable]} & {num(r.std_diff)} & \\mbox{{[{num(r.ci_low)}, {num(r.ci_high)}]}} & {r.p:.3f} \\\\" for r in bal.itertuples())

P3_TABLE = []
for kind in ("level", "change"):
    for r in p3[p3.kind == kind].sort_values("adj_std_effect", ascending=False).itertuples():
        mark = r"\hl{" if r.adj_q < 0.05 else ""
        close = "}" if mark else ""
        P3_TABLE.append(f"{esc(r.label)} & {mark}{pm(r.adj_std_effect)}{close} & \\mbox{{[{num(r.adj_std_low)}, {num(r.adj_std_high)}]}} & {r.adj_q:.3f} & {pm(r.unadj_std_effect)} & {r.unadj_q:.3f} & {r.adj_groups_agree}/{r.adj_groups_n} \\\\")
    if kind == "level":
        P3_TABLE.append(r"\midrule")
P3_TABLE = "\n".join(P3_TABLE)

prim = rob["primary (adjusted)"].astype(float)
NAMES = {"primary (adjusted)": "Primary (adjusted)", "pre-2002 exposure": "Exposure from survey years before 2002", "continuous presence (+0.3)": "Continuous presence share ($+0.3$)",
         "matched pairs <= 50 km": "Nearest pairs within 50 km", "stricter classes (95 / 70 %)": "Stricter classes (95 / 70\\%)",
         "entry: watershed code only": "Entry rule: watershed code only", "entry: inlet groups 25 km": "Entry rule: 25 km inlet groups"}
rows = []
for v in variants:
    x = rob[v].astype(float)
    same = int((np.sign(x) == np.sign(prim)).sum())
    nsig = int((robq[v] < 0.05).sum())
    rows.append(f"{NAMES.get(v, esc(v))} & {nsig} & {same} / 17 & {pm(x['site_index_mean_w'])} & {pm(x['height_mean_w'])} & {pm(x['tree_ratio_log'])} \\\\")
ROB_TABLE = "\n".join(rows)
n_same_all = int((np.sign(rob[variants].astype(float)).T.nunique() == 1).sum()) if False else int(rob[variants].astype(float).apply(lambda r: np.sign(r).nunique() == 1, axis=1).sum())

si = p3.set_index("outcome").loc["site_index_mean_w"]
ht = p3.set_index("outcome").loc["height_mean_w"]
tr = p3.set_index("outcome").loc["tree_ratio_log"]
n_groups3, n_sites3 = p3.adj_n_groups.max(), p3.adj_n_sites.max()


# ---------------------------------------------------------------- experiment 3, pair design
pr = pd.read_csv(E3 / "results_pairs.csv")
sp = pd.read_csv(E3 / "significant_pairs.csv")
pre = pd.read_csv(E3 / "robustness_pairs_std_effects.csv")
prq = pd.read_csv(E3 / "robustness_pairs_q_values.csv")
pre = pre.rename(columns={pre.columns[0]: "key"}).set_index("key")
prq = prq.rename(columns={prq.columns[0]: "key"}).set_index("key")
PAIR_N = {"primary (adjusted)": 3708, "no minimum gap": 3956, "pairs within 50 km": 1887, "gap >= 0.4": 2340, "every pair weighted equally": 3708}
PNAMES = {"primary (adjusted)": "Primary (gap $\\ge 0.2$, every entry weight 1)", "no minimum gap": "No minimum presence gap", "pairs within 50 km": "Pairs within 50 km",
          "gap >= 0.4": "Presence gap $\\ge 0.4$", "every pair weighted equally": "Every pair weighted equally$^{*}$"}
pprim = pre["primary (adjusted)"].astype(float)
PAIR_ROWS = []
for v in PAIR_N:
    x = pre[v].astype(float)
    PAIR_ROWS.append(f"{PNAMES[v]} & {PAIR_N[v]:,} & {int((prq[v] < 0.05).sum())} & {int((np.sign(x) == np.sign(pprim)).sum())} / 17 & {pm(x['site_index_mean_w'])} & {pm(x['height_mean_w'])} & {pm(x['tree_ratio_log'])} \\\\".replace(",", "{,}"))
PAIR_ROB = "\n".join(PAIR_ROWS)
pri = pr.set_index("outcome")
pbest = pr.sort_values("adj_q").iloc[0]

# ---------------------------------------------------------------- feature / label engineering facts
def table_facts(path):
    x = pd.read_parquet(path)
    z = lambda c, h: float(((x[h] - x[c]).dropna() == 0).mean())
    return dict(rows=len(x), sites=x.gfe_id.nunique(), n_h1=int(x.y_forest_pct_h1.notna().sum()), n_h3=int(x.y_forest_pct_h3.notna().sum()),
                dec=float(x.y_decline_flag.mean()), dist=float(x.y_disturbance_flag.mean()), zf=z("forest_pct", "y_forest_pct_h1"),
                zo=z("opening_pct", "y_opening_pct_h1"), zc=z("crown_closure_mean_w", "y_crown_closure_h1"), zh=z("height_mean_w", "y_height_h1"),
                surv=float(x.sal_cur_log.notna().mean()), surv5=float((x.sal_n_surveyed5 > 0).mean()))


F1 = table_facts(E1 / "experiment_table.parquet")
F2 = table_facts(ROOT / "cleandata" / "experiment_table.parquet")
ff = lambda v: f"{v:,}".replace(",", "{,}")

TEX = r"""\documentclass[11pt,a4paper]{article}
\usepackage[report]{style/bigdata}

\begin{document}

\reporttitle{Salmon--Vegetation Experiments}{Three experiments on whether salmon presence is linked to riparian vegetation}{British Columbia salmon census sites, NuSEDS escapement 1950--2024, VRI vegetation summaries 2002--2024 \quad|\quad 28 December 2026}

\callout{\lead{Summary.} Across three experiments, salmon information adds little that can be trusted to the prediction or explanation of vegetation.
\begin{itemize}
  \item \lead{Experiment 1} (all 2{,}280 rivers, forecasting vegetation from salmon history): the models beat ``no change'' for only @N1T@ of 17 regression targets on later years, almost entirely canopy height. Adding salmon history helped on @H1T@ and hurt on @U1T@ of 19 targets (temporal test), with significant gains of at most @MAX1@\%. Salmon features carry @SAL1@\% of the models' gain.
  \item \lead{Experiment 2} (only the @NSEL@ rivers with a significant change in salmon presence): same picture. Salmon helped on @H2T@ and hurt on @U2T@ of 19 targets (temporal test); no significant gain exceeds @MAX2@\%.
  \item \lead{Experiment 3} (different rivers that share an ocean entry): within @NG3@ ocean-entry groups, sites with consistent salmon presence have higher site index (@SI@ standard deviations, $q=@SIQ@$) than sites where salmon are intermittent or rare. This is the only outcome of 17 that passes a multiple-testing threshold, it weakens when sites are paired within 50~km, and the two classes also differ in river size.
  \item \lead{Experiment 3b} (pairs of rivers in the same ocean entry whose presence differs significantly, tested on the years both were surveyed): @PNP@ pairs in @PNE@ entries, @PSITES@ rivers. The direction matches Experiment~3 (higher site index and canopy height where presence is higher), but no outcome passes the correction (smallest $q=@PTRQ@$).
\end{itemize}}

\section{Data and common definitions}

All experiments (1, 2, 3 and 3b) use the same tables, built earlier in the project (see \fn{README.md}).

\begin{itemize}
  \item \lead{Salmon} (\fn{cleandata/salmon\_clean.parquet}): Fisheries and Oceans Canada NuSEDS escapement counts per site, species and year. Escapement is summed over species per site-year; counts flagged as outliers are treated as missing. A year without a survey stays missing and is never turned into zero. A site-year is \emph{present} when summed escapement is above zero.
  \item \lead{Vegetation} (\fn{data/vegetation-new}): annual summaries of the BC Vegetation Resource Inventory (VRI) for a $3\times3$~km landscape around each of 2{,}280 sites, 2002--2024: forest, conifer, broadleaf, non-treed vegetation and opening shares, stand height, age, crown closure, basal area, site index, volume and species shares. Derived variables follow the project report: vegetated non-water share, log tree-to-non-tree ratio, conifer and broadleaf shares of forest (missing when forest is zero).
  \item \lead{Climate}: Daymet daily temperature, precipitation and snow water at each site, summarised per year (current, previous-year and 3-year versions) and as anomalies against each site's 2002--2011 normal.
  \item \lead{Site attributes}: coordinates, DFO area, elevation, river length and maximum stream order from the BC Freshwater Atlas, covered area, and the Freshwater Atlas watershed code.
\end{itemize}

\lead{Scale limitation.} The vegetation data are landscape summaries, not narrow riparian buffers, which dilutes any effect confined to the stream edge. VRI values also change mostly through periodic re-inventory, so most year-to-year changes are exactly zero.

\begin{table}[H]
\tablestyle
\begin{tabularx}{\linewidth}{P{2.6cm}LP{3.2cm}P{3.0cm}}
\toprule
 & \thead{Question} & \thead{Sites} & \thead{Comparison} \\
\midrule
Exp.~1 & Do salmon features improve forecasts of vegetation? & All 2{,}280 & Same river over time; model with vs without salmon \\
Exp.~2 & Same, where salmon presence clearly changed & @NSEL@ with significant change & Same river over time; model with vs without salmon \\
Exp.~3 & Do rivers with consistent presence differ from rivers with intermittent presence at the same outlet? & @NS3@ in @NG3@ ocean-entry groups & Different rivers, same ocean entry; presence classes from thresholds \\
Exp.~3b & Same, for pairs of rivers whose presence differs \emph{significantly} & @PSITES@ in @PNE@ ocean entries & Different rivers, same ocean entry; paired test on common survey years \\
\bottomrule
\end{tabularx}
\caption{The three experiments.}
\end{table}

\section{Experiment 1: forecasting vegetation, all rivers}

\subsection{Design}
Salmon abundance is a \emph{predictor}, not a label. For each site-year $(i,t)$ the model sees salmon, climate, site and vegetation information up to year $t$ and predicts vegetation at $t{+}1$ and the mean over $t{+}1..t{+}3$ (missing if any of the three years is missing). There are 19 targets: eight vegetation variables at two horizons, three-year forest loss, and two flags (forest decline of at least 5 percentage points over three years; a disturbance flag for openings rising to at least 10\% from below 10\%, or by at least 5 points).

\begin{itemize}
  \item \lead{Feature sets.} S1 persistence (predict no change; the baseline). S2 current vegetation and climate (125 features). S3 adds site attributes (132). S4 adds 25 salmon-history features (157): current and lagged log escapement, 3- and 5-year means over surveyed years, presence share over the last 3 and 5 years, last observed abundance, years since the last survey and last presence, abundance relative to the site's own median, a 5-year trend, and per-species current and lagged abundance. Only years up to $t$ are used. \keyterm{S3 versus S4 is the salmon ablation.}
  \item \lead{Model.} LightGBM, learning rate 0.05, 31 leaves. Regression targets are modelled as the change from the current value with an L1 loss, because most changes are exactly zero and squared-error or Huber loss pulled predictions away from the best achievable absolute error (a first Huber run scored 10--30\% worse than persistence for that reason alone). Flags use a logistic loss.
  \item \lead{Validation.} \emph{Temporal}: train on $t\le2011$, early-stop on 2012--2016, report 2012--2016 and 2017 onward (test). \emph{Spatial}: 5-fold grouped cross-validation over whole $1^\circ$ latitude--longitude blocks, pooled out-of-fold predictions, so no block is in both training and testing. Every model and the baseline are scored on the same rows.
  \item \lead{Ablation.} Difference in mean absolute error (Brier score for flags) between S3 and S4, with a 95\% interval from a bootstrap over \emph{sites} (400 resamples) so that repeated years of one river do not inflate certainty.
\end{itemize}

\subsection{Results}
With all rivers, the models beat persistence for @N1T0@ of @N1T1@ regression targets on the temporal test and @N1S0@ of @N1S1@ in spatial cross-validation (Table~\ref{tab:skill}). The clear gain is canopy height (about +17 to +20\% lower error than persistence on the temporal test at both horizons). For forest, opening, conifer and broadleaf variables the best model is no better than ``no change''. For the disturbance flag the models separate events from non-events well (Table~\ref{tab:clf}).

\lead{Does salmon history help?} Barely (Table~\ref{tab:abl}, Figure~\ref{fig:abl}). On the temporal test, adding salmon significantly lowered error for @H1T@ targets and significantly raised it for @U1T@; in spatial cross-validation the counts are @H1S@ and @U1S@. No significant gain exceeds @MAX1@\% of the error, and salmon features hold on average @SAL1@\% of the model gain (vegetation @VEG1@\%, climate @CLI1@\%, site @SIT1@\%).

\section{Experiment 2: rivers with a significant change in salmon presence}

\subsection{Selection}
The question here is whether the signal appears when salmon \emph{presence actually changed}. For each site with at least 10 surveyed years in 1950--2024 and presence that is not constant, a two-sided Kendall trend test of annual presence (surveyed years only) against year gives a p-value; p-values are adjusted across all tested sites with Benjamini--Hochberg and a river is kept when $q<0.05$.

\begin{table}[H]
\tablestyle
\begin{tabularx}{\linewidth}{lRRRR}
\toprule
 & \thead{Sites} & \thead{Presence, early half} & \thead{Presence, late half} & \thead{Median surveyed years} \\
\midrule
Tested (at least 10 surveyed years, presence not constant) & @NTEST@ & -- & -- & -- \\
Selected ($q<0.05$) & @NSEL@ & -- & -- & @MEDN@ \\
\quad presence lost & @NLOST@ & @LE@\% & @LL@\% & -- \\
\quad presence gained & @NGAIN@ & @GE@\% & @GL@\% & -- \\
\bottomrule
\end{tabularx}
\caption{Experiment 2 site selection. Early and late halves split each site's surveyed years at their median year.}
\end{table}

Restricting the test to 1980 onward or later leaves almost no site significant after correction (4 sites from 1980, 1 from 1990, none from 2002), so the full record is used. Selection therefore uses salmon records through 2024, including the test years; it decides which rivers enter and does not supply salmon values to the model. The result is 4{,}715 site-years in 56 blocks. The model and validation are those of Experiment~1.

\subsection{Results}
The selected rivers give the same picture (Table~\ref{tab:skill}). The models beat persistence for @N2T0@ of @N2T1@ regression targets on the temporal test and @N2S0@ of @N2S1@ in spatial cross-validation, again led by canopy height. The salmon ablation (Table~\ref{tab:abl}) gives @H2T@ helped and @U2T@ hurt on the temporal test, @H2S@ helped and @U2S@ hurt in spatial cross-validation, with no significant gain above @MAX2@\% (the largest significant loss is @LOSS2@\%: @LOSS2T@). Salmon features hold @SAL2@\% of the gain on average (up to @SALMAX2@\%). Selecting rivers where salmon presence changed did not make salmon history more useful. The smaller sample (205 sites) makes small effects harder to detect.

\begin{table}[H]
\tablestyle
\begin{tabularx}{\linewidth}{lRRRR}
\toprule
 & \multicolumn{2}{c}{\thead{Exp.~1: all rivers}} & \multicolumn{2}{c}{\thead{Exp.~2: change-selected}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
\thead{Target} & Temporal & Spatial & Temporal & Spatial \\
\midrule
@SKILL@
\bottomrule
\end{tabularx}
\caption{Error reduction (\%) of the best model (S2, S3 or S4) relative to the persistence baseline, mean absolute error; positive values (bold) beat persistence. ``Temporal'' is the 2017+ test, ``Spatial'' is pooled out-of-fold over held-out $1^\circ$ blocks.}
\label{tab:skill}
\end{table}

\begin{table}[H]
\tablestyle
\begin{tabularx}{\linewidth}{lRRRRR}
\toprule
 & \thead{Temporal: helps / hurts} & \thead{Spatial: helps / hurts} & \thead{Targets} & \thead{Salmon share of gain, mean} & \thead{max} \\
\midrule
@ABL@
\bottomrule
\end{tabularx}
\caption{Salmon ablation (S4 versus S3): number of targets where the 95\% bootstrap interval of the error difference lies entirely on the side of ``salmon helps'' or ``salmon hurts'', and the share of the S4 models' gain attributed to salmon features.}
\label{tab:abl}
\end{table}

\begin{figure}[H]
\plotfig{full}{figures/exp12_salmon_ablation.png}
\caption{Percentage change in error from adding salmon-history features (positive: salmon helps), with 95\% intervals from a bootstrap over sites. Filled markers have intervals that exclude zero.}
\label{fig:abl}
\end{figure}

\begin{table}[H]
\tablestyle
\begin{tabularx}{\linewidth}{llXRRR}
\toprule
 & \thead{Flag} & \thead{Evaluation} & \thead{S1 persistence} & \thead{S3} & \thead{S4 (+salmon)} \\
\midrule
@CLF@
\bottomrule
\end{tabularx}
\caption{ROC AUC for the two flags. Adding salmon history never raises AUC by more than 0.01 and often lowers it.}
\label{tab:clf}
\end{table}

\section{Experiment 3: same ocean entry, different salmon presence}

\subsection{Idea}
Experiments 1 and 2 follow the same river through time. Experiment 3 compares \emph{different rivers at the same time}: rivers whose water reaches the ocean at the same place, so they share regional climate and marine access, but differ in how consistently salmon are present. If salmon subsidise riparian forest, sites with consistent presence should differ in vegetation from sites where salmon are intermittent or rare, within the same ocean entry.

\subsection{Design}
\begin{itemize}
  \item \lead{Ocean entry.} Large systems whose watershed code has a \fn{000000} mainstem (Fraser, Skeena, \dots) are one entry per first code segment, because all tributaries reach the sea through one mouth. Coastal streams each have their own mouth, so neighbouring streams are merged into an \emph{inlet group} when they are in the same DFO marine area and all lie within 10~km of each other (complete linkage, so groups cannot chain along a coast). 33 of the 36 sites without a watershed code join the nearest coded site's entry (same area, within 25~km). The project has no coastline layer, so this is a distance proxy for a shared inlet. A vision model was not used: the only images are $3$~km tiles around each site and do not show river mouths.
  \item \lead{Salmon presence class} (1950--2024, at least 10 surveyed years, 1{,}844 sites): \emph{present} if escapement is above zero in at least 90\% of surveyed years (1{,}132 sites); \emph{intermittent or rare} if at most 60\% (195 sites); the 517 sites in between are left out. Only groups containing both classes enter the comparison: 602 sites in 56 groups, of which 586 sites in 53 groups have complete controls and enter the adjusted models.
  \item \lead{Outcomes.} 17 vegetation summaries per site: 12 levels averaged over 2002--2024 and 5 changes from 2002--04 to 2022--24 (stand age is excluded from changes because it jumps at re-inventory).
  \item \lead{Estimator.} Outcome on the class indicator with ocean-entry fixed effects, i.e.\ the average present-minus-intermittent difference inside groups. The adjusted model adds elevation, climate normals (growing degree days, growing-season precipitation, winter snowfall), log river length, maximum stream order and log covered area. Standard errors are clustered by ocean entry ($t$ with groups$-1$ degrees of freedom); effects are divided by the within-group standard deviation of the outcome so that different units share an axis; a within-group label permutation test (5{,}000 shuffles) is run for the unadjusted estimate; $q$-values control the false-discovery rate across the 17 outcomes.
\end{itemize}

\begin{table}[H]
\tablestyle
\begin{tabularx}{\linewidth}{lRRRR}
\toprule
\thead{Entry rule} & \thead{Groups with both classes} & \thead{Sites} & \thead{Present} & \thead{Intermittent / rare} \\
\midrule
Watershed code only & 33 & 520 & 386 & 134 \\
Inlet groups, 10 km (primary) & 56 & 602 & 436 & 166 \\
Inlet groups, 25 km & 66 & 744 & 553 & 191 \\
\bottomrule
\end{tabularx}
\caption{Size of the comparison set under each ocean-entry rule. The supply of intermittent sites (195 in total) caps how far any rule can enlarge the comparison.}
\end{table}

\subsection{Are the classes comparable?}
Inside the same ocean entry, sites with consistent presence are on larger rivers: river length and maximum stream order are about 0.4 standard deviations higher (Table~\ref{tab:bal}). They also have slightly more growing degree days. This is why the adjusted model is the one to read.

\begin{table}[H]
\tablestyle
\begin{tabularx}{\linewidth}{lRRR}
\toprule
\thead{Variable} & \thead{Std.\ difference (present $-$ intermittent)} & \thead{95\% interval} & \thead{$p$} \\
\midrule
@BAL@
\bottomrule
\end{tabularx}
\caption{Within-group balance of site characteristics in the comparison set (602 sites in 56 ocean-entry groups; a site with a missing value is dropped for that row).}
\label{tab:bal}
\end{table}

\subsection{Results}
Only \keyterm{site index} passes the false-discovery threshold: it is @SI@ within-group standard deviations higher at sites with consistent presence (95\% interval @SILO@ to @SIHI@, $q=@SIQ@$). Canopy height is higher by @HT@ standard deviations and the tree-to-non-tree ratio lower by @TR@, but neither passes ($q=@HTQ@$ for both). All five change outcomes are within noise. The within-group permutation test agrees with the clustered tests (for site index $p=@SIPERM@$).

\begin{table}[H]
\tablestyle
\begin{tabular}{@{}p{5.3cm}GrGlGrGrGrGr@{}}
\toprule
 & \multicolumn{3}{c}{\thead{Adjusted}} & \multicolumn{2}{c}{\thead{Unadjusted}} & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
\thead{Outcome} & Effect & 95\% interval & $q$ & Effect & $q$ & \thead{Groups agree} \\
\midrule
@P3@
\bottomrule
\end{tabular}
\caption{Present minus intermittent / rare, in within-group standard deviations (level outcomes above the rule, change outcomes below). Bold: $q<0.05$. ``Groups agreeing'' counts groups where present sites have the higher mean.}
\label{tab:p3}
\end{table}

\begin{figure}[H]
\plotfig{inset}{ocean_entry_experiment/forest_plot_primary.png}
\caption{Standardised difference between consistent-presence and intermittent / rare sites inside the same ocean entry, with 95\% intervals clustered by ocean entry. Filled markers pass $q<0.05$; blue is unadjusted, orange adds terrain and climate controls.}
\end{figure}

\subsection{Robustness}
Each variant changes one thing and keeps the adjusted model (Table~\ref{tab:rob}). The site-index difference keeps its sign in every variant (@SIMIN@ to @SIMAX@ standard deviations) but is significant after correction in only some, and nearest-neighbour pairs within 50~km, the cleanest comparison, leave no outcome significant. In total @NSAMEALL@ of 17 outcomes keep the same sign in the primary model and in every variant.

\begin{table}[H]
\tablestyle
\begin{tabularx}{\linewidth}{lRRRRR}
\toprule
\thead{Variant} & \thead{Outcomes with $q<0.05$} & \thead{Same sign as primary} & \thead{Site index} & \thead{Canopy height} & \thead{Tree : non-tree} \\
\midrule
@ROB@
\bottomrule
\end{tabularx}
\caption{Robustness of the adjusted within-group estimate (standardised effects).}
\label{tab:rob}
\end{table}

\subsection{Pairs of rivers with a significant difference in presence (Experiment 3b)}
The classes above come from fixed thresholds, not from a test. Experiment 3b tests the difference directly. For every pair of sites in the same ocean entry that were both surveyed in at least 10 years, presence is compared \emph{on the years both were surveyed}, so the era (for example the decline of presence after 1990) cancels out, with an exact McNemar test: among the years in which exactly one of the two sites had fish, is it the same site more often than chance? Of 19{,}716 pairs in 287 entries, 3{,}956 have $q<0.05$ (Benjamini--Hochberg over all pairs). Requiring in addition a presence gap of at least 0.2 on the common years, so that a trivial difference in a long record does not count, leaves @PNP@ pairs in @PNE@ entries and @PSITES@ distinct sites. In these pairs the higher-presence site has fish in @PSH@\% of common years and the lower in @PSL@\% (median @PCY@ common years, median distance @PKM@~km).

The unit of analysis is the vegetation difference \emph{high minus low} within a pair. Each ocean entry has total weight one, because otherwise Shuswap (about 1{,}000 pairs) and the Fraser (about 740) would decide the result; standard errors are clustered by entry; the adjusted model adds the high-minus-low difference in each control; and a sign-flip test on entry means (5{,}000 flips) does not rely on a normal approximation.

\lead{Result.} The direction matches Experiment~3 but nothing passes the correction. The adjusted differences are @PSI@ standard deviations for site index ($q=@PSIQ@$), @PHT@ for canopy height ($q=@PHTQ@$) and @PTR@ for the tree-to-non-tree ratio ($q=@PTRQ@$, the smallest $q$ of the 17 outcomes). Giving each ocean entry equal weight makes the result weaker than in Experiment~3, where large, well-populated entries counted for more. Sign-flip $p$-values agree with the clustered ones (for example @PFLIPSI@ for site index, unadjusted).

\begin{figure}[H]
\plotfig{inset}{ocean_entry_experiment/forest_plot_pairs.png}
\caption{Standardised vegetation difference between the higher- and lower-presence site of significantly different pairs, with 95\% intervals clustered by ocean entry. No marker is filled, i.e.\ no outcome has $q<0.05$.}
\end{figure}

\begin{table}[H]
\tablestylefine
\begin{tabularx}{\linewidth}{lRRRRRR}
\toprule
\thead{Variant} & \thead{Pairs} & \thead{Outcomes $q<0.05$} & \thead{Same sign as primary} & \thead{Site index} & \thead{Canopy height} & \thead{Tree : non-tree} \\
\midrule
@PROB@
\bottomrule
\end{tabularx}
\caption{Robustness of the pair design (adjusted, standardised effects). $^{*}$With pair weights, Shuswap and the Fraser dominate and the effective number of independent groups is small, so the clustered standard errors are too optimistic and its five ``significant'' outcomes should not be trusted; effects there also change sign for several outcomes.}
\label{tab:probs}
\end{table}

\Needspace{14\baselineskip}
\section{Conclusions and limitations}

\begin{enumerate}
  \item \lead{Forecasting.} Salmon history does not reliably improve vegetation forecasts, either for all rivers or for rivers where presence changed significantly. Gains are at most about 2\% of the error, are not consistent between the temporal and spatial evaluations, and are matched by comparable losses. Vegetation and climate carry the predictive signal; only canopy height is forecast better than ``no change''.
  \item \lead{Cross-sectional contrast.} There is a modest, partly consistent association between consistent salmon presence and higher site index (and, less clearly, canopy height) within the same ocean entry. Because consistent-presence rivers are larger, the association weakens in the closest comparisons, and a direct test of pairs with significantly different presence (Experiment~3b) leaves no outcome significant, it cannot be called an effect of salmon.
  \item \lead{Limits shared by all three.} Landscape-scale ($3\times3$~km) vegetation, not riparian buffers; salmon surveys are patchy (in the 205 change-selected rivers only about a third of site-years have a survey in year $t$ and about half have one in the last five years); VRI changes are dominated by re-inventory timing; observational data, so associations only; Experiments 2, 3 and 3b select sites or pairs using the whole salmon record.
  \item \lead{Next steps that would sharpen the test.} Recompute VRI at 30, 100 and 300~m riparian buffers; add a coastline layer and river-mouth positions to define ocean entry exactly; add barrier or gradient data so that rivers that salmon cannot reach are separated from rivers they rarely use; match rivers on size before comparing.
\end{enumerate}

\Needspace{14\baselineskip}
\section{How features and labels were engineered}

This section documents how every model input and every target was built. Experiments~1 and~2 share one modelling table with one row per site and feature year $t$ (@F1ROWS@ site-years for all rivers, @F2ROWS@ for the change-selected rivers) and 182 columns; Experiments~3 and~3b use site-level summaries of the same sources (Section~6.7).

\subsection{Principles}
\begin{itemize}
  \item \lead{Time.} A feature for year $t$ uses only information from years $\le t$. A label uses only years $>t$. Lagged and rolling features are computed within each site and never cross sites.
  \item \lead{Missing is not zero.} A year without a salmon survey, a forest share of a polygon with no forest, or an incomplete weather window stays missing. LightGBM handles missing values natively, so nothing is imputed. Counts of surveyed years are provided as features so the model can tell ``not surveyed'' from ``surveyed and absent''.
  \item \lead{Rates over raw counts.} Where a quantity is only meaningful relative to another (conifer relative to forest, height relative to age), the ratio is built explicitly.
\end{itemize}

\subsection{Vegetation state features (34) and change features (22)}
The source is the annual VRI summary for the $3\times3$~km window around each site (shares of land cover, plus area-weighted stand attributes, written with the suffix \fn{\_w}). Derived variables are:
\begin{itemize}
  \item \fn{veg\_nonwater\_pct} $=100\,(\text{forest}+\text{non-treed vegetation})/(\text{forest}+\text{non-treed vegetation}+\text{non-vegetated land})$, i.e.\ vegetation among land cover excluding water.
  \item \fn{tree\_ratio\_log} $=\ln\big((\text{forest}+1)/(\text{non-treed}+1)\big)$: a symmetric, bounded measure of tree dominance.
  \item \fn{conifer\_share}, \fn{broadleaf\_share} $=100\times$ conifer (broadleaf) / forest; missing when forest is zero.
  \item Structure ratios: height, crown closure and basal area divided by age; quadratic mean diameter $=\sqrt{40000\,\text{BA}/(\pi\,\text{stems per ha})}$ in cm, and its ratio to age and to height. Zero or missing age, height and stem counts give missing values rather than infinities.
  \item Diversity from the species-share table, with shares re-normalised inside each site-year: species richness and Shannon index $-\sum p\ln p$; plus the dominant-species share and the dominant-species code (categorical).
\end{itemize}
\lead{Change features.} For 11 key variables (forest, conifer share, broadleaf share, non-treed, openings, vegetated non-water, tree ratio, height, crown closure, age, basal area) the one-year change $x_t-x_{t-1}$ and the three-year change $x_t-x_{t-3}$ (22 features). \keyterm{Inventory-age features.} \fn{ref\_lag} $=t-$ the median reference (photo) year of the site's polygons, which measures how stale the inventory is, and \fn{ref\_updated}, equal to one when that reference year changed since the previous year. These matter because VRI values move mainly when a polygon is re-inventoried, not when the forest changes.

\subsection{Salmon features (25)}
A site $\times$ year matrix $A$ of $\ln(1+\text{escapement})$ is built from escapement summed over species for 1950--2024; outliers are set to missing and unsurveyed years stay missing. A presence matrix is $1$ where escapement is above zero and missing where unsurveyed. For each feature year $t$ the features are taken from columns $\le t$ of these matrices:
\begin{itemize}
  \item \lead{Level:} current, lag-1 and lag-2 log escapement; 3- and 5-year means over surveyed years; the number of surveyed years in the last 5.
  \item \lead{Presence:} presence in year $t$; share of surveyed years that were present over the last 3 and over the last 5 years.
  \item \lead{Recency:} last observed log escapement; years since the last survey; years since the last year with fish.
  \item \lead{Relative level and trend:} last observation minus the site's own median up to $t$; least-squares slope over the last five years (needs at least three surveyed years) and its sign.
  \item \lead{Species:} current and lag-1 log escapement for Chinook, Chum, Coho, Pink and Sockeye (10 features).
\end{itemize}

\subsection{Climate features (66)}
Daily maximum and minimum temperature, precipitation and snow water equivalent come from Daymet (1~km) at each site's coordinates; Dec~31 of leap years, which Daymet omits, is filled. Reference evapotranspiration is estimated with the Hargreaves--Samani formula. From these, 20 ecological summaries are computed per year, each only when its window is complete: growing-season (Jun--Sep) mean temperature, precipitation, hot days (above the site's 95th percentile of summer maxima), longest dry run and minimum 30-day precipitation; growing degree days above 5\,\textdegree C (Apr--Oct); winter (Dec--Feb, assigned to the year in which it ends) mean and minimum temperature, freeze--thaw days, precipitation and new snowfall; rain-on-snow days (Nov--Apr); snow-cover days and maximum snow water equivalent over the hydrological year (Oct--Sep); extreme-rain days and the maximum one-day precipitation; the largest autumn 3-day rain; the annual temperature range; growing-season water balance (precipitation minus ET) and its standardised form (\fn{clim\_grow\_drought\_z}). Each of the 20 also appears as a previous-year (\fn{\_lag1}) and a three-year-mean (\fn{\_roll3}) version (60 features). Six variables (growing-season temperature, degree days, winter temperature, growing-season and winter precipitation, winter snowfall) are also given as \emph{anomalies} against the site's 2002--2011 normal (6 features), so the normal uses only training-period years. Elevation is reported by Daymet and enters as a site feature.

\subsection{Site features (7)}
Latitude, longitude, DFO area (categorical), elevation, river length and maximum stream order from the Freshwater Atlas, and covered area. A $1^\circ$ latitude--longitude block is derived only to group cross-validation folds; it is never a predictor.

\begin{table}[H]
\tablestyle
\begin{tabularx}{\linewidth}{P{3.1cm}RP{10.5cm}}
\toprule
\thead{Feature group} & \thead{Count} & \thead{Built from} \\
\midrule
Vegetation state & 34 & VRI cover shares, stand attributes, structure ratios, diversity \\
Vegetation change and inventory age & 25 & 1- and 3-year changes of 11 variables (22); reference lag and update flag (2); dominant species code (1) \\
Climate & 66 & 20 Daymet summaries $\times$ (current, lag-1, 3-year mean) (60) + 6 anomalies against the 2002--2011 normal \\
Site & 7 & coordinates, DFO area, elevation, river length, stream order, covered area \\
Salmon history & 25 & escapement and presence up to year $t$, recency, trend, per-species values \\
\midrule
S2 / S3 / S4 & 125 / 132 / 157 & S2 = vegetation + climate; S3 = S2 + site; S4 = S3 + salmon \\
\bottomrule
\end{tabularx}
\caption{Feature groups in Experiments~1 and~2. Vegetation state, change and inventory-age features together are the 59 ``vegetation'' features.}
\end{table}

\subsection{Labels (targets) for Experiments 1 and 2}
For horizon $h=1$ the label is the value in year $t{+}1$; for $h=3$ it is the mean over $t{+}1..t{+}3$, missing if any of the three years is missing. Eight vegetation variables at two horizons give 16 regression labels. They are modelled as the \emph{change} from the current value (the prediction is current plus predicted change), because most year-to-year changes are exactly zero: @ZF1@\% for forest cover, @ZO1@\% for openings and @ZC1@\% for crown closure in the all-river table (@ZF2@, @ZO2@ and @ZC2@\% in the change-selected rivers), whereas canopy height changes almost every year (only @ZH1@\% zeros). Three further labels describe loss and disturbance.

\begin{table}[H]
\tablestyle
\begin{tabularx}{\linewidth}{P{3.5cm}LP{3.6cm}}
\toprule
\thead{Label} & \thead{Definition} & \thead{Baseline S1} \\
\midrule
Level at $t{+}1$, mean $t{+}1..t{+}3$ (16) & forest cover, vegetated non-water, tree ratio, conifer share, broadleaf share, crown closure, height, openings; modelled as the change from the value in year $t$ & the value in year $t$ (no change) \\
Forest loss, 3 yr & $\text{forest}_t-\text{mean}(\text{forest}_{t+1..t+3})$, in percentage points (positive means loss) & zero loss \\
Decline flag & 1 when the 3-year forest loss is at least 5 points; prevalence @DEC1@\% (@DEC2@\% in selected rivers) & the previous 3-year window's flag \\
Disturbance flag & 1 when the mean of openings over $t{+}1..t{+}3$ is at least 10\% while openings in $t$ were below 10\%, or when it exceeds openings in $t$ by at least 5 points; prevalence @DIS1@\% (@DIS2@\% in selected rivers) & the previous 3-year window's flag \\
\bottomrule
\end{tabularx}
\caption{The 19 targets of Experiments~1 and~2.}
\end{table}

A target's rows are those with a label and a baseline value, so models and baseline are always scored on the same rows. Rows with labels: @F1H1@ at horizon 1 and @F1H3@ at horizon 3 for all rivers (@F2H1@ and @F2H3@ for the selected rivers). A target is skipped if any of the training, validation or test parts has fewer than 200 rows. The regression loss is L1 (median) for this reason: with so many exact zeros, squared-error and Huber losses pull predictions away from the best achievable absolute error, and a first Huber run was 10--30\% worse than persistence.

\subsection{Selection labels and site-level variables for Experiments 2, 3 and 3b}
\begin{itemize}
  \item \lead{Presence change (Experiment 2).} Annual presence per site (0/1, surveyed years only) is tested against year with a Kendall trend test; a site is labelled ``changed'' when the Benjamini--Hochberg-adjusted $q<0.05$, and ``lost'' or ``gained'' by the sign of $\tau$.
  \item \lead{Vegetation outcomes (Experiments 3, 3b).} For each site, the mean over 2002--2024 of 12 variables (levels) and the change between the mean of 2002--04 and the mean of 2022--24 for 5 variables (forest, vegetated non-water, openings, height, crown closure); stand age is excluded from change outcomes because it jumps at re-inventory. Effects are divided by the within-ocean-entry standard deviation of each outcome.
  \item \lead{Controls.} Elevation, 2002--2024 means of growing degree days, growing-season precipitation and winter snowfall, log river length, maximum stream order and log covered area; each is standardised before use, and in the pair design entered as the high-minus-low difference.
  \item \lead{Presence classes and ocean entry.} Presence share = share of surveyed years (1950--2024, at least 10 surveyed years) with escapement above zero; classes \emph{present} ($\ge 90\%$) and \emph{intermittent or rare} ($\le 60\%$). The ocean-entry key combines the watershed code with 10~km inlet clusters (Section~4.2).
  \item \lead{Pair labels (Experiment 3b).} For every pair in one entry with at least 10 common surveyed years, the counts of years where only one site had fish feed an exact McNemar test; the site with the higher presence share on the common years is labelled \emph{high}, the other \emph{low}; the outcome difference is high minus low.
\end{itemize}

\subsection{Known leakage and design caveats}
\begin{itemize}
  \item The drought index \fn{clim\_grow\_drought\_z} standardises a site's water balance over its whole 2002--2024 record, so each value carries information about that site's later years. This affects one of 157 features.
  \item Spatial cross-validation pools all years, so a model can be trained on later years of other places when scoring earlier years; it tests transfer across space, not forecasting. The temporal split is the forecasting test.
  \item Experiments 2, 3 and 3b select rivers or pairs from the full salmon record up to 2024, including the test years. The selection decides which rivers enter; the salmon features of Experiments~1 and~2 are still limited to years $\le t$.
  \item VRI values change mostly through re-inventory, so labels measure ``a polygon was updated'' as much as ``forest changed''; \fn{ref\_lag} and \fn{ref\_updated} are included to let the models see this.
\end{itemize}

\section*{Reproducibility}
\appendixstyle
Experiments~1 and~2: \nolinkurl{salmon_vegetation_experiment.ipynb}; results in \nolinkurl{reports/experiment/}; the all-rivers run is archived in \nolinkurl{reports/archive/experiment_all_rivers_2026-12-28/}. Set \fn{SELECT\_CHANGE\_SITES = False} in section 0b to rerun on all rivers.

Experiments~3 and~3b: \nolinkurl{ocean_entry_experiment.ipynb}, generated by \nolinkurl{build_ocean_entry_notebook.py}; results in \nolinkurl{reports/ocean_entry_experiment/}.

This document: \nolinkurl{build_experiments_summary.py}. Earlier related reports: \nolinkurl{reports/salmon_vegetation_experiment_en.pdf} (design) and \nolinkurl{reports/vri_ml_hindcasting_en.pdf}.

\end{document}
"""

sim = rob.loc["site_index_mean_w", variants].astype(float)
fill = {
    "N1T": n1t[0], "N1T0": n1t[0], "N1T1": n1t[1], "N1S0": n1s[0], "N1S1": n1s[1], "N2T0": n2t[0], "N2T1": n2t[1], "N2S0": n2s[0], "N2S1": n2s[1],
    "H1T": ab1["temporal_test"][0], "U1T": ab1["temporal_test"][1], "H1S": ab1["spatial_oof"][0], "U1S": ab1["spatial_oof"][1],
    "H2T": ab2["temporal_test"][0], "U2T": ab2["temporal_test"][1], "H2S": ab2["spatial_oof"][0], "U2S": ab2["spatial_oof"][1],
    "MAX1": f"{max(ab1['temporal_test'][4], ab1['spatial_oof'][4]):.1f}", "MAX2": f"{max(ab2['temporal_test'][4], ab2['spatial_oof'][4]):.1f}",
    "LOSS2": f"{-worst2.rel_gain_pct:.1f}", "LOSS2T": f"{tlabel(worst2.target)}, {'temporal test' if worst2.split == 'temporal_test' else 'spatial CV'}",
    "SAL1": f"{100 * g1.salmon.mean():.1f}", "SAL2": f"{100 * g2.salmon.mean():.1f}", "SALMAX2": f"{100 * g2.salmon.max():.1f}",
    "VEG1": f"{100 * g1.vegetation.mean():.0f}", "CLI1": f"{100 * g1.climate.mean():.0f}", "SIT1": f"{100 * g1.site.mean():.0f}",
    "NSEL": n_sel, "NTEST": f"{n_tested:,}".replace(",", "{,}"), "NLOST": n_lost, "NGAIN": n_gain, "MEDN": f"{s.n_surveyed.median():.0f}",
    "LE": f"{100 * pe.loc['lost', 'presence_early']:.0f}", "LL": f"{100 * pe.loc['lost', 'presence_late']:.0f}",
    "GE": f"{100 * pe.loc['gained', 'presence_early']:.0f}", "GL": f"{100 * pe.loc['gained', 'presence_late']:.0f}",
    "NG3": n_groups3, "NS3": n_sites3, "NSITES3": n_sites3,
    "SI": pm(si.adj_std_effect), "SIQ": f"{si.adj_q:.3f}", "SILO": num(si.adj_std_low), "SIHI": num(si.adj_std_high), "SIPERM": f"{si.unadj_perm_p:.3f}",
    "HT": pm(ht.adj_std_effect), "TR": pm(tr.adj_std_effect), "HTQ": f"{ht.adj_q:.3f}",
    "SIMIN": num(sim.min()), "SIMAX": num(sim.max()), "NSAMEALL": n_same_all,
    "PNP": f"{len(sp):,}".replace(",", "{,}"), "PNE": sp.entry.nunique(), "PSITES": len(set(sp.high) | set(sp.low)),
    "PSH": f"{100 * sp.share_high.mean():.0f}", "PSL": f"{100 * sp.share_low.mean():.0f}", "PCY": f"{sp.n_common.median():.0f}", "PKM": f"{sp.km.median():.0f}",
    "PSI": pm(pri.loc["site_index_mean_w", "adj_std_effect"]), "PSIQ": f"{pri.loc['site_index_mean_w', 'adj_q']:.2f}",
    "PHT": pm(pri.loc["height_mean_w", "adj_std_effect"]), "PHTQ": f"{pri.loc['height_mean_w', 'adj_q']:.2f}",
    "PTR": pm(pri.loc["tree_ratio_log", "adj_std_effect"]), "PTRQ": f"{pri.loc['tree_ratio_log', 'adj_q']:.3f}",
    "PFLIPSI": f"{pri.loc['site_index_mean_w', 'unadj_flip_p']:.3f}", "PROB": PAIR_ROB,
    "F1ROWS": ff(F1["rows"]), "F2ROWS": ff(F2["rows"]), "F1H1": ff(F1["n_h1"]), "F1H3": ff(F1["n_h3"]), "F2H1": ff(F2["n_h1"]), "F2H3": ff(F2["n_h3"]),
    "ZF1": f"{100 * F1['zf']:.0f}", "ZO1": f"{100 * F1['zo']:.0f}", "ZC1": f"{100 * F1['zc']:.0f}", "ZH1": f"{100 * F1['zh']:.0f}",
    "ZF2": f"{100 * F2['zf']:.0f}", "ZO2": f"{100 * F2['zo']:.0f}", "ZC2": f"{100 * F2['zc']:.0f}",
    "DEC1": f"{100 * F1['dec']:.1f}", "DEC2": f"{100 * F2['dec']:.1f}", "DIS1": f"{100 * F1['dist']:.1f}", "DIS2": f"{100 * F2['dist']:.1f}",
    "SKILL": SKILL_TABLE, "ABL": ABL_TABLE, "CLF": CLF_TABLE, "BAL": BAL_TABLE, "P3": P3_TABLE, "ROB": ROB_TABLE,
}
for k in sorted(fill, key=len, reverse=True):
    TEX = TEX.replace(f"@{k}@", str(fill[k]))
import re
assert not re.search(r"@[A-Z0-9]+@", TEX), re.findall(r"@[A-Z0-9]+@", TEX)
(REP / "salmon_vegetation_experiments_summary_en.tex").write_text(TEX)
print("tex written;", {k: fill[k] for k in ("N1T", "H1T", "U1T", "NSEL", "NG3", "NS3", "SI", "SIQ")})
