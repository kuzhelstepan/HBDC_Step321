"""Builds reports/inc/llm_validation.tex (report section) and reports/inc/llm_validation_poster.tex (poster block body)
from the pilot result files in reports/llm_disturbance_pilot/ and reports/llm_bear_pilot/. Run before the report builders."""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
D, BP, INC = ROOT / "reports" / "llm_disturbance_pilot", ROOT / "reports" / "llm_bear_pilot", ROOT / "reports" / "inc"
INC.mkdir(exist_ok=True)

# ---- forest-loss screening
RUNS = [("results_two_images.csv", "Local (gemma4:26b)", "two images"), ("results_side.csv", "Local (gemma4:26b)", "side by side"),
        ("results_deepseek_two_images.csv", "Vendor (DeepSeek)", "two images"), ("results_deepseek_side.csv", "Vendor (DeepSeek)", "side by side")]
dist = []
for f, model, fmt in RUNS:
    d = pd.read_csv(D / f)
    tp = int(((d.pred) & (d.truth == 1)).sum()); fp = int(((d.pred) & (d.truth == 0)).sum())
    dist.append(dict(model=model, fmt=fmt, n1=int((d.truth == 1).sum()), n0=int((d.truth == 0).sum()), tp=tp, fp=fp, auc=roc_auc_score(d.truth, d.frac),
                     auc_nbr=roc_auc_score(d.truth, -d.dnbr)))
nbr_auc = dist[0]["auc_nbr"]
best = max(dist, key=lambda r: (r["tp"] - r["fp"]))

# ---- land cover
lc = {b: json.load(open(D / f"landcover_results_{b}.json")) for b in ("ollama", "deepseek")}
# ---- bear pilot
bear = {b: json.load(open(BP / f"results_{b}.json")) for b in ("ollama", "deepseek")}
g = lambda x, n=2: f"{x:.{n}f}"
pv = lambda p: ("$p<0.01$" if p < 0.01 else f"$p={p:.2f}$")


def table_dist():
    rows = "\n".join(f"{r['model']} & {r['fmt']} & {r['tp']} of {r['n1']} & {r['fp']} of {r['n0']} & {g(r['auc'])} \\\\" for r in dist)
    return (r"\begin{table*}[!t]" "\n" r"\tablestylefine" "\n" r"\tablegap{snug}" "\n" r"\begin{tabular}{@{}llccc@{}}" "\n" r"\toprule" "\n"
            r"\thead{Model} & \thead{Prompt} & \thead{Events found} & \thead{False alarms} & \thead{AUC} \\" "\n" r"\midrule" "\n" + rows + "\n"
            rf"Spectral reference (NBR, not independent) & & & & {g(nbr_auc)} \\" "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"
            r"\caption{Forest-loss screening on before/after Landsat tile pairs: sites with a persistent drop in vegetation index over forested grid points (events) and sites without one (controls). AUC ranks tiles by the model's own estimate of the share of the tile lost.}" "\n"
            r"\label{tab:llmdist}" "\n" r"\end{table*}")


def table_lc():
    cl = [("forest", "Forest"), ("water", "Water"), ("open_vegetation_or_cleared", "Open or cleared"), ("bare_or_built", "Bare or built")]
    head = " & ".join(rf"\thead{{{n}}}" for _, n in cl)
    def row(label, key, src):
        return label + " & " + " & ".join(g(src["classes"][c][key]) for c, _ in cl) + " & " + g(src["overall"][{"mae_llm": "llm", "mae_spectral": "spectral", "mae_mean": "predict_mean"}[key]]) + r" \\"
    return (r"\begin{table*}[!t]" "\n" r"\tablestylefine" "\n" r"\tablegap{snug}" "\n" r"\begin{tabular}{@{}lccccc@{}}" "\n" r"\toprule" "\n"
            rf"\thead{{Method}} & {head} & \thead{{All}} \\" "\n" r"\midrule" "\n"
            + row(rf"Local model ($n={lc['ollama']['n_sites']}$)", "mae_llm", lc["ollama"]) + "\n"
            + row("Spectral rule, same sites", "mae_spectral", lc["ollama"]) + "\n"
            + row(rf"Vendor model ($n={lc['deepseek']['n_sites']}$)", "mae_llm", lc["deepseek"]) + "\n"
            + row("Spectral rule, same sites", "mae_spectral", lc["deepseek"]) + "\n"
            + row("Predict the average, local sites", "mae_mean", lc["ollama"]) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"
            r"\caption{Mean absolute error of the estimated land-cover shares of 3~km tiles from Sentinel-2 imagery, against the BC inventory classes at the 25 grid points of each site (2017). The spectral rule uses untuned thresholds on Landsat. Four vendor-model answers could not be parsed.}" "\n"
            r"\label{tab:llmlc}" "\n" r"\end{table*}")


def table_bear():
    o, d = bear["ollama"], bear["deepseek"]
    def r(label, f):
        return f"{label} & {f(o)} & {f(d)} \\\\"
    auc = lambda b: f"{g(b['site_auc_llm'][0])} [{g(b['site_auc_llm'][1])}, {g(b['site_auc_llm'][2])}]"
    esc = lambda b: g(b["site_auc_log_escapement"][0])
    spot = lambda b, k: f"{b[f'median_dist_m_llm_vs_{k}'][0]:.0f} vs {b[f'median_dist_m_llm_vs_{k}'][1]:.0f} m, {pv(b[f'wilcoxon_p_llm_vs_{k}'])}"
    rows = "\n".join([
        r("Tiles answered (of 60)", lambda b: str(b["n_tiles"])),
        r("Tile-level AUC, bear sightings vs matched controls", auc),
        r("AUC of salmon escapement alone", esc),
        r("Suggested spots vs random points (whole tile)", lambda b: spot(b, "random_uniform")),
        r("Suggested spots vs random points (central 1.5 km)", lambda b: spot(b, "random_central")),
        r("Upstream path returned", lambda b: f"{100 * b['upstream_path_returned']:.0f}\\%"),
        r("Correlation of suitability with riparian greenness contrast", lambda b: f"{g(b['spearman_suit_vs_riparian_ndvi_contrast'][0])} ({pv(b['spearman_suit_vs_riparian_ndvi_contrast'][1])})")])
    return (r"\begin{table*}[!t]" "\n" r"\tablestylefine" "\n" r"\tablegap{snug}" "\n" r"\begin{tabularx}{\textwidth}{@{}Xcc@{}}" "\n" r"\toprule" "\n"
            r"\thead{Check} & \thead{Local} & \thead{Vendor} \\" "\n" r"\midrule" "\n" + rows + "\n" r"\bottomrule" "\n" r"\end{tabularx}" "\n"
            rf"\caption{{Bear feeding-spot pilot: {bear['deepseek']['n_pos']} tiles with at least two salmon-season bear sightings (GBIF, almost all iNaturalist) and {bear['deepseek']['n_neg']} controls from the same DFO areas. Spot distances compare the median distance from each sighting to the nearest suggested spot ({bear['deepseek']['spot_obs']} sightings in {bear['deepseek']['spot_tiles']} tiles for the vendor model).}}" "\n"
            r"\label{tab:llmbear}" "\n" r"\end{table*}")


ds_side = dist[3]; gm_two = dist[0]
body = rf"""\section{{Validation of LLM image screening}}\label{{sec:llmval}}
\lead{{Purpose.}} A language model that can read satellite images might clean up the inputs before a model is trained: it could outline forest, water, grass and built-up areas, flag forest lost to fire or cutting, and point to river reaches where bears are most likely to feed on salmon and carry carcasses into the forest. We tested these three ideas on small samples with a local model (\fn{{gemma4:26b}} through Ollama) and a vendor model (\fn{{deepseek-flash}} through its API). The screening is a pilot. None of its output is used as a feature or a filter in the experiments reported above.

\subsection{{Flagging forest loss}}
\lead{{Test.}} For {ds_side['n1']} sites with a persistent drop in vegetation index over at least three forested grid points between 1988 and 2005 (events) and {ds_side['n0']} sites without one (controls), the model saw the Landsat tile one to three years before and after the event year and was asked whether forest had been cut, burned or lost to a slide. Pairs with more than 12\% missing pixels, mostly Landsat~7 stripe gaps, were dropped; this removed 51 of 98 candidate event sites.

\lead{{Result.}} The vendor model with both dates in one labelled image finds {ds_side['tp']} of {ds_side['n1']} events with {ds_side['fp']} false alarm in {ds_side['n0']} controls (AUC {g(ds_side['auc'])}). Shown the two dates as separate images, the local model finds only {gm_two['tp']} events; the vendor model handles both formats ({dist[2]['tp']} of {dist[2]['n1']} events, {dist[2]['fp']} false alarms, with separate images), while the local model needs both dates in one image to reach {dist[1]['tp']} of {dist[1]['n1']} at the cost of {dist[1]['fp']} false alarms. The reference is built from the same vegetation index, so the agreement with it (AUC {g(nbr_auc)} for the index alone) is not independent evidence; we checked the misses and false alarms by eye. Two choices were made after seeing first results and should be counted as tuning: an open-water mask on the reference (the first version counted coastal water as forest) and the side-by-side prompt, tried once.

{table_dist()}

\subsection{{Outlining land cover}}
\lead{{Test.}} For 40 random sites the model estimated the shares of forest, water, open or cleared land, and bare or built ground in a Sentinel-2 tile. The reference is the inventory class at the site's 25 grid points.

\lead{{Result.}} The vendor model estimates forest slightly better than a simple spectral rule ({g(lc['deepseek']['classes']['forest']['mae_llm'], 3)} against {g(lc['deepseek']['classes']['forest']['mae_spectral'], 3)}) but water worse ({g(lc['deepseek']['classes']['water']['mae_llm'], 3)} against {g(lc['deepseek']['classes']['water']['mae_spectral'], 3)}), and overall it does not beat the rule ({g(lc['deepseek']['overall']['llm'], 3)} against {g(lc['deepseek']['overall']['spectral'], 3)}); the local model is worse ({g(lc['ollama']['overall']['llm'], 3)} against {g(lc['ollama']['overall']['spectral'], 3)}). Neither separates bare or built ground, which is nearly absent in these tiles. A language model adds nothing here that the Landsat bands do not already give, so land cover should be derived from the bands or the inventory.

{table_lc()}

\subsection{{Tracing the river and locating bear feeding spots}}
\lead{{Test.}} We asked each model to trace the main channel upstream from the site, rate the tile for bear fishing, and mark up to five likely feeding spots. Known feeding spots at this resolution are not published, so we used bear sightings in the salmon season (August to November; GBIF, {int(bear['deepseek']['spot_obs'])} within 150~m accuracy) inside the 3~km site tiles as a proxy and compared them with tiles from the same DFO areas without any sighting. Sightings come almost entirely from a citizen-science app and follow where people go, so this proxy is biased toward accessible places.

\lead{{Result.}} The idea is not supported. Tile ratings do not separate tiles with sightings from controls (AUC {g(bear['deepseek']['site_auc_llm'][0])} and {g(bear['ollama']['site_auc_llm'][0])}, intervals include 0.5), and salmon escapement alone does about as well. Suggested spots lie closer to sightings than the tile centre does, but no closer than random points placed in the central 1.5~km around the river. The channel trace was returned for most tiles, but flow direction is often ``unclear'' and the trace was not scored against a mapped river. Rated suitability is unrelated to the riparian greenness contrast of Experiment~4.

{table_bear()}

\subsection{{What this means for training}}
\begin{{itemize}}
  \item \lead{{Use as a screen only.}} Vendor-model flags of forest loss can pre-select pairs for review, but each flag needs a check against a fire or harvest layer or a vegetation-index drop, because 1~in~{ds_side['n0']} controls was still flagged and the reference is partly circular.
  \item \lead{{Do not use for land cover.}} The spectral bands and the inventory give the same shares at lower cost and without parse failures.
  \item \lead{{Do not use for bear feeding spots}} until a mapped set of feeding sites exists (for example camera or telemetry records), and until the channel trace is scored against a river layer.
\end{{itemize}}
\lead{{Limits.}} Samples are small (48 tile pairs, 40 sites, 60 tiles), the results are for one prompt per task, and the vendor model reasons before answering, so its output varies slightly between runs. Pilot scripts and answers are in \fn{{reports/llm\_disturbance\_pilot}} and \fn{{reports/llm\_bear\_pilot}}.
"""
(INC / "llm_validation.tex").write_text(body)

o, d = bear["ollama"], bear["deepseek"]
poster = rf"""\begin{{itemize}}
  \item \lead{{Forest loss:}} the vendor model, given both dates in one image, finds \keyterm{{{ds_side['tp']} of {ds_side['n1']}}} events with {ds_side['fp']} false alarm in {ds_side['n0']} controls; the local model with two images finds {gm_two['tp']}. Use as a screen with a second check.
  \item \lead{{Land cover:}} error {g(lc['deepseek']['overall']['llm'], 3)} (vendor), {g(lc['ollama']['overall']['llm'], 3)} (local) against {g(lc['deepseek']['overall']['spectral'], 3)} for a spectral rule: \keyterm{{no gain}}.
  \item \lead{{Bear feeding spots:}} tile AUC {g(d['site_auc_llm'][0])} and {g(o['site_auc_llm'][0])}: \keyterm{{not supported}}.
\end{{itemize}}
"""
(INC / "llm_validation_poster.tex").write_text(poster)
print("wrote", INC / "llm_validation.tex", INC / "llm_validation_poster.tex")
