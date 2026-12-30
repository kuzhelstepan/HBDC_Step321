"""Builds reports/dennert_thesis_comparison_en.tex/.pdf: how Experiments 1, 2, 3 and 3b relate to Dennert (2023), etd22477.pdf."""
import subprocess
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
REP = ROOT / "reports"


def pm(x, d=2):
    return f"{x:+.{d}f}".replace("-", "$-$")


# ---------------------------------------------------------------- numbers from our results
po = pd.read_csv(REP / "ocean_entry_experiment" / "results_primary.csv").set_index("outcome")
pe = pd.read_csv(REP / "ocean_entry_experiment_hindcast" / "results_primary.csv").set_index("outcome")
pp = pd.read_csv(REP / "ocean_entry_experiment" / "results_pairs.csv").set_index("outcome")
bal = pd.read_csv(REP / "ocean_entry_experiment" / "balance_within_entry.csv").set_index("variable")
rob = pd.read_csv(REP / "ocean_entry_experiment" / "robustness_std_effects.csv")
rob = rob.rename(columns={rob.columns[0]: "key", rob.columns[1]: "label"}).set_index("key").drop(columns="label").astype(float)
chg = pd.read_csv(REP / "experiment" / "salmon_presence_change_tests.csv")
sel = chg[chg.selected]


def eff(p, o):
    r = p.loc[o]
    return f"{pm(r.adj_std_effect)} [{pm(r.adj_std_low)}, {pm(r.adj_std_high)}], $q={r.adj_q:.3f}$"


def abl(d):
    a = pd.read_csv(REP / d / "salmon_ablation.csv")
    a = a[a.split == "temporal_test"]
    g = pd.read_csv(REP / d / "feature_importance_by_group.csv", index_col=0)
    return int(a.salmon_helps.sum()), int(a.salmon_hurts.sum()), 100 * g.salmon.mean()


a1o, a1n, a2o, a2n = (abl("archive/experiment_all_rivers_2026-12-28"), abl("experiment_all_rivers_hindcast"),
                      abl("experiment"), abl("experiment_hindcast"))

# descriptive regional check (not adjusted for anything)
riv = pd.read_parquet(ROOT / "cleandata" / "rivers.parquet")
sal = pd.read_parquet(ROOT / "cleandata" / "salmon_clean.parquet", columns=["gfe_id", "analysis_yr", "escapement", "is_outlier"])
sal["e"] = sal.escapement.astype(float).where(~sal.is_outlier.astype(bool))
sy = sal.groupby(["gfe_id", "analysis_yr"]).e.sum(min_count=1).dropna().reset_index()
sy["pr"] = (sy.e > 0).astype(int)
ps = sy.groupby("gfe_id").agg(n=("pr", "size"), share=("pr", "mean"))
ps = ps[ps.n >= 10]
v = pd.read_parquet(ROOT / "data" / "vegetation-new" / "vri_site_summary_all_years.parquet", columns=["gfe_id", "site_index_mean_w", "height_mean_w"])
d = ps.join(v.groupby("gfe_id").mean()).join(riv.set_index("gfe_id")[["area"]]).dropna()
d["area"] = d.area.astype(str)
reg = {}
for nm, m in (("bc", d.area == d.area), ("cc", d.area.isin(["6", "7", "8"]))):
    x = d[m]
    reg[nm] = (len(x), *spearmanr(x.share, x.site_index_mean_w), *spearmanr(x.share, x.height_mean_w))

T = {
    "SI_O": eff(po, "site_index_mean_w"), "SI_N": eff(pe, "site_index_mean_w"),
    "HT_O": eff(po, "height_mean_w"), "HT_N": eff(pe, "height_mean_w"),
    "TR_O": eff(po, "tree_ratio_log"), "BR_O": eff(po, "broadleaf_share"), "CO_O": eff(po, "conifer_share"),
    "SI_AG": f"{int(po.loc['site_index_mean_w', 'adj_groups_agree'])} of {int(po.loc['site_index_mean_w', 'adj_groups_n'])}",
    "HT_AG": f"{int(po.loc['height_mean_w', 'adj_groups_agree'])} of {int(po.loc['height_mean_w', 'adj_groups_n'])}",
    "SI_ROB_MIN": f"{rob.loc['site_index_mean_w'].min():.2f}", "SI_ROB_MAX": f"{rob.loc['site_index_mean_w'].max():.2f}",
    "HT_ROB_MIN": f"{rob.loc['height_mean_w'].min():.2f}", "HT_ROB_MAX": f"{rob.loc['height_mean_w'].max():.2f}",
    "LEN": pm(bal.loc["log_river_length", "std_diff"]), "ORD": pm(bal.loc["river_stream_order_max", "std_diff"]),
    "SIP": eff(pp, "site_index_mean_w"), "HTP": eff(pp, "height_mean_w"),
    "NSEL": len(sel), "NLOST": int((sel.change == "lost").sum()), "NGAIN": int((sel.change == "gained").sum()),
    "LE": f"{100 * sel[sel.change == 'lost'].presence_early.mean():.0f}", "LL": f"{100 * sel[sel.change == 'lost'].presence_late.mean():.0f}",
    "A1H": a1o[0], "A1U": a1o[1], "A1S": f"{a1o[2]:.1f}", "A1NH": a1n[0], "A1NU": a1n[1],
    "A2H": a2o[0], "A2U": a2o[1], "A2S": f"{a2o[2]:.1f}", "A2NH": a2n[0], "A2NU": a2n[1],
    "N_BC": reg["bc"][0], "R_SI_BC": f"{reg['bc'][1]:.2f}", "R_HT_BC": f"{reg['bc'][3]:.2f}",
    "N_CC": reg["cc"][0], "R_SI_CC": f"{reg['cc'][1]:.2f}", "R_HT_CC": f"{reg['cc'][3]:.2f}",
}

TEX = r"""\documentclass[11pt,a4paper]{article}
\usepackage[report]{style/bigdata}

\begin{document}

\reporttitle{Do the Salmon--Vegetation Experiments\\Confirm or Contradict Dennert (2023)?}{Comparison of Experiments 1, 2, 3 and 3b with the SFU doctoral thesis \worktitle{The influence of salmon-derived nutrients in coastal plant communities} (etd22477)}{29 December 2026}

\callout{\lead{Verdict.} Nothing in our experiments contradicts the thesis, and nothing confirms its central results, because the two measure different things. The thesis shows that riparian \emph{leaves} are larger and richer in marine nitrogen along streams with more spawning salmon, using plots of $1~\mathrm{m}^2$ on 14 central-coast streams. Our experiments look at \emph{3~km landscape summaries of forest inventory data}.
\begin{itemize}
  \item \lead{Consistent in direction (Experiments 3 and 3b).} Where salmon are consistently present, site index is higher (adjusted effect @SI_O@, in within-group standard deviations), canopy height is higher (@HT_O@), and tree cover relative to non-tree vegetation is lower (@TR_O@). This fits the thesis's mechanism and the tree-growth literature it cites, but it is an association between rivers that also differ in size, and only site index passes the multiple-testing correction.
  \item \lead{No detectable signal over time (Experiments 1 and 2).} Salmon-history features carry @A1S@\% and @A2S@\% of the models' gain and give no consistent useful improvement. This does not contradict the thesis: inventory data are updated about once a decade and cannot show year-to-year changes in leaf size or tree growth.
  \item \lead{Shared caution.} The thesis warns that salmon--plant associations can be confounded by geomorphology and soils. Our consistent-presence rivers are larger (river length @LEN@, stream order @ORD@ standard deviations), which is the same problem.
  \item \lead{The reconstructed 1984--2001 vegetation changes none of this.}
\end{itemize}}

\section{What the thesis claims}
Dennert (2023) has three data chapters from the central coast of British Columbia (Heiltsuk territory).
\begin{enumerate}
  \item \lead{Chapter 2, carcass experiment in an estuary meadow.} Adding pink salmon carcasses raised leaf $\delta^{15}$N in all species and, depending on species and year, leaf area, floral display size and seed set. Foliar percent nitrogen did not change. The effects are described as species- and context-dependent.
  \item \lead{Chapter 3, pollinators.} Carcass addition increased floral availability and, indirectly, insect visits (up to four additional visits to a $1~\mathrm{m}^2$ area in 10 minutes).
  \item \lead{Chapter 4, 14 watersheds.} In 2019, 856 leaves of four riparian species were measured along streams with spawning density from 0 to 31.2~kg of salmon per metre of stream (three-year mean, 2016--2018). Leaf $\delta^{15}$N was higher on denser streams in all four species, leaf area in three of four, and leaf mass per area in salmonberry only; percent nitrogen and leaf greenness did not respond. The author reads this as support for a mechanism by which nitrophilic species are more common on productive salmon streams.
\end{enumerate}
\lead{Caveats the thesis itself states.} Isotope signals can be confounded by watershed geomorphology, soil and geology (Schindler and Smits 2017); nitrogen signals are often decoupled from biological effects; observational work needs experiments to establish cause; and chum returns on the central coast have collapsed (a 5-year mean about 50\% below the 15-year mean), which may weaken effects measured earlier. The introduction also cites studies that link salmon to tree-ring growth, forest productivity and forest greenness seen from satellites (Reimchen and Fox 2013; Quinn et al. 2018; Brown et al. 2020; Kieran et al. 2021).

\section{What our experiments can and cannot test}
\begin{table}[h]
\tablestyle
\begin{tabularx}{\linewidth}{P{2.7cm}LL}
\toprule
 & \thead{Thesis} & \thead{Our experiments} \\
\midrule
Outcome & Leaf $\delta^{15}$N, area, mass per area, greenness; flowers and seeds & Annual forest-inventory summaries: forest and opening shares, canopy height, crown closure, stand age, basal area, site index, volume \\
Spatial scale & $1~\mathrm{m}^2$ quadrats on the stream bank; 14 streams & $3\times3$~km box around each of 2{,}280 sites across the BC coast and interior \\
Salmon exposure & Spawning density (kg per m of stream), mean of the last three years & Presence (any escapement) in 1950--2024; abundance history only as forecast features \\
Species & Chum and pink & Chinook, chum, coho, pink, sockeye \\
Design & Experiment plus a cross-stream survey in one year & Forecasting over time (1, 2) and comparison of rivers within an ocean entry (3, 3b) \\
Time & One field season per chapter & Inventory values change mostly at re-inventory; the median survey year behind a 2002 label is 1991 \\
\bottomrule
\end{tabularx}
\caption{The main differences between the thesis and our experiments.}
\end{table}

The consequence: effects on leaf traits are plot-scale and annual, while our outcomes are stand-scale and mostly changed by inventory updates. A null result in Experiments 1 and 2 therefore says little about the thesis. Equally, a positive association between rivers in Experiment 3 is not the same as the leaf-level response measured in Chapter 4.

\section{Claim by claim}
{\longtablestyle
\begin{longtable}{P{4.3cm}P{8.2cm}P{3.3cm}}
\toprule
\thead{Thesis claim} & \thead{Our evidence} & \thead{Verdict} \\
\midrule
\endhead
Marine nitrogen enters riparian plants ($\delta^{15}$N) & We have no isotope or leaf data. & Cannot test \\
Plants grow larger leaves and more reproductive structures near more salmon (Ch.\,2, 4) & No leaf or flower outcomes. Nearest proxies: canopy height @HT_O@ in Experiment 3 (original panel), @HT_N@ on the extended panel; crown closure is not higher ($-0.17$, $q=0.37$). & Direction consistent for height; not a test \\
Nitrophilic species are more common on productive streams (community shift) & Closest proxies: tree to non-tree ratio @TR_O@, broadleaf share @BR_O@, conifer share @CO_O@. Directions match a shift toward shrubs and broadleaves, but none is significant after correction, and the inventory does not resolve understory species. & Weakly consistent, inconclusive \\
Salmon raise forest productivity and tree growth (cited literature) & Experiment 3: site index @SI_O@ (significant; $q=0.018$ on the extended panel), height as above. Experiments 1 and 2: salmon-history features carry @A1S@\% and @A2S@\% of model gain; helps/hurts @A1H@/@A1U@ and @A2H@/@A2U@ of 19 targets (@A1NH@/@A1NU@ and @A2NH@/@A2NU@ on the extended panel). & Consistent between rivers; not detected over time \\
Effects depend on species and context & For site index, @SI_AG@ ocean-entry groups agree in sign, for height @HT_AG@; the adjusted effect ranges from @SI_ROB_MIN@ to @SI_ROB_MAX@ (site index) and @HT_ROB_MIN@ to @HT_ROB_MAX@ (height) across the primary model and six robustness variants. & Consistent, not specific \\
Observational links can be confounded (geology, geomorphology) & Consistent-presence rivers are larger (length @LEN@, stream order @ORD@ standard deviations); the paired design, which uses rivers with a significant presence difference, gives a weaker site-index effect (@SIP@) and nothing passes the correction. & Supports the caution \\
Declining chum runs may weaken effects & Of the @NSEL@ rivers with a significant change in presence, @NLOST@ lost and @NGAIN@ gained presence (lost rivers: @LE@\% to @LL@\% of surveyed years). We find no vegetation response to these changes, but inventory data are too slow and coarse to expect one. & Cannot test \\
\bottomrule
\end{longtable}}

\section{Analysis}

\subsection{Experiments 3 and 3b: the closest analogue}
Comparing rivers at the same ocean entry is the nearest thing in our work to the thesis's cross-stream survey. The direction of the three most relevant outcomes agrees with the thesis. The site-index result is stable: the unadjusted and adjusted estimates are almost equal, and the effect stays between @SI_ROB_MIN@ and @SI_ROB_MAX@ standard deviations in every robustness variant, including classes built only from salmon years before 2002. Canopy height is less certain: it passes the correction only on the extended panel ($q=0.026$), and the carried-flat control shows that this comes from added constant years, not from modeled data.

Three differences keep this from being a confirmation. First, \emph{presence} is a coarse exposure. A river with a few fish and one with tens of thousands are both ``present'', whereas the thesis finds effects that scale with the logarithm of spawning density. Second, site index and height describe stands of trees that grow over decades, while the thesis measures current-year leaves; a river with more salmon now says little about nutrients received when the stand was established. Third, rivers with consistent salmon are larger, and large valleys tend to have deeper, more fertile alluvial soil and better stand growth for reasons unrelated to fish. The adjusted models control elevation, climate, river length, stream order and covered area but not soil or geology, the very factors the thesis names as confounders.

\subsection{Experiments 1 and 2: no detectable temporal signal}
Forecasting vegetation from a river's own salmon history asks whether more or fewer fish in recent years predict later vegetation changes. We find no consistent useful gain. This does not contradict the thesis, which predicts leaf-level effects within a season, and it does not contradict the annual forest-greenness studies it cites, because our outcomes are not annual measurements of greenness or growth. The forecasts that work at all are for canopy height, and salmon features add at most about one percent to them. In Experiment 2 the selected rivers had clear presence changes (mostly losses), so the data contain the kind of contrast the thesis's decline narrative implies, yet the inventory shows no response. That is the expected outcome for slow, infrequently updated stand attributes.

\subsection{An exploratory regional check}
The thesis was done in the central coast, where riparian soils are poor in nitrogen and phosphorus, so a subsidy is more likely to matter. As a quick descriptive check (not part of the experiments, not adjusted for anything), I correlated each river's presence share with its mean site index and mean height. Across all @N_BC@ rivers with at least ten surveyed years the Spearman correlations are @R_SI_BC@ for site index and @R_HT_BC@ for height. In DFO areas 6 to 8, which include the central coast (@N_CC@ rivers), they are @R_SI_CC@ and @R_HT_CC@. The association is larger in the thesis's region, which fits the idea that subsidies matter most on nutrient-poor soils. It is a hint only: no confounder is controlled, neighbouring rivers are not independent, and the p-values are not corrected for either. A proper test would repeat Experiment 3 within the region with soil and geology covariates.

\subsection{The reconstructed 1984--2001 data}
The extended panel did not change these conclusions (see the main report). The modeled data are flat for cover shares and carry only stand-structure changes, so they cannot test the thesis's claims either, although 1984--2001 precedes the recent collapse of chum returns that the thesis describes.

\section{Assessment and a better test}
\begin{enumerate}
  \item \lead{Confirm or contradict?} Neither, strictly. The thesis's central findings concern leaf traits and plot-scale responses that our data cannot see. Where the two overlap in direction (site index, height, a possible shift toward non-tree vegetation), our results are consistent with the thesis but would be equally expected from larger rivers having better growing conditions.
  \item \lead{Where we agree with the thesis's own caution.} Both works find that observational salmon--vegetation links are modest, species- or context-dependent and open to confounding. Our results support its call for experiments and for measuring biological response rather than relying on a single indicator.
  \item \lead{What would test the thesis better.}
  \begin{itemize}
    \item Replace presence with spawning density per metre of stream and use chum and pink separately (river length is available).
    \item Measure vegetation in a riparian strip, for example annual Landsat greenness in a 50--100~m band along the stream, as the satellite studies the thesis cites do, rather than in a 3~km box.
    \item Restrict to the nutrient-poor coastal rainforest zone and add soil and geology covariates.
    \item Use the 14 thesis watersheds as an external check: if their salmon densities and leaf traits are available, our greenness or site-index measures there should rank in the same order.
  \end{itemize}
\end{enumerate}

\lead{Reference.} Dennert, A. M. (2023). \worktitle{The influence of salmon-derived nutrients in coastal plant communities}. PhD thesis, Simon Fraser University. All thesis figures above are quoted from Chapters 1, 4 and 5; our numbers come from the result files in \fn{reports/}.

\end{document}
"""
for k, v in T.items():
    TEX = TEX.replace(f"@{k}@", str(v))
import re

assert not re.findall(r"@[A-Z0-9_]+@", TEX), set(re.findall(r"@[A-Z0-9_]+@", TEX))
(REP / "dennert_thesis_comparison_en.tex").write_text(TEX)
r = subprocess.run(["tectonic", "-X", "compile", "--keep-logs", "dennert_thesis_comparison_en.tex"], cwd=REP, capture_output=True, text=True)
print(r.stderr[-1200:])
