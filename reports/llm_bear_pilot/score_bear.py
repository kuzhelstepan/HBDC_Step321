"""Score the bear-feeding-spot pilot. Usage: score_bear.py <backend>  (reads answers_<backend>.jsonl, writes results_<backend>.json)."""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
from sklearn.metrics import roc_auc_score

B = sys.argv[1] if len(sys.argv) > 1 else "deepseek"
D = "reports/llm_bear_pilot/"
rng = np.random.default_rng(0)
s = pd.read_parquet(D + "sample.parquet")
a = {}
for l in open(D + f"answers_{B}.jsonl"):
    r = json.loads(l); a[r["gfe_id"]] = r["ans"]
s["ans"] = s.gfe_id.map(a)
s["ok"] = s.ans.map(lambda x: isinstance(x, dict) and x.get("bear_feeding_suitability") is not None)
print(f"[{B}] tiles answered: {int(s.ok.sum())}/{len(s)}")
s = s[s.ok].copy()
s["suit"] = s.ans.map(lambda x: float(x["bear_feeding_suitability"]))
s["spots"] = s.ans.map(lambda x: [(float(p["x"]), float(p["y"]), float(p.get("score", 0))) for p in (x.get("spots") or []) if isinstance(p, dict) and "x" in p and "y" in p])
s["path"] = s.ans.map(lambda x: [(float(p[0]), float(p[1])) for p in (x.get("upstream_path") or []) if isinstance(p, (list, tuple)) and len(p) == 2])


def auc_ci(y, score, n=2000):
    y, score = np.asarray(y), np.asarray(score)
    pt = roc_auc_score(y, score); bs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: bs.append(roc_auc_score(y[i], score[i]))
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


res = {"backend": B, "n_tiles": int(len(s)), "n_pos": int(s.truth.sum()), "n_neg": int((1 - s.truth).sum())}
res["site_auc_llm"] = auc_ci(s.truth, s.suit)
res["site_auc_log_escapement"] = auc_ci(s.truth, np.log1p(s.total_escapement.fillna(0)))
res["suit_mean_pos_neg"] = [float(s[s.truth == 1].suit.mean()), float(s[s.truth == 0].suit.mean())]
print("site-level AUC  LLM %.2f [%.2f, %.2f] | salmon escapement baseline %.2f [%.2f, %.2f]" % (*res["site_auc_llm"], *res["site_auc_log_escapement"]))
print("mean suitability  tiles with bear obs %.2f | area-matched controls %.2f" % tuple(res["suit_mean_pos_neg"]))

# ---- spot level: distance from each qualified bear observation to the nearest LLM spot
o = pd.read_parquet(D + "bear_obs_in_tiles.parquet")
o = o[o.month.between(8, 11) & (o.unc.isna() | (o.unc <= 150))]
rows = []
for r in s[s.truth == 1].itertuples():
    ob = o[o.gfe_id == r.gfe_id]
    if ob.empty or not r.spots: continue
    W = 3000.0
    ox = (ob.lon.values - r.bbox_west) / (r.bbox_east - r.bbox_west); oy = (r.bbox_north - ob.lat.values) / (r.bbox_north - r.bbox_south)
    pts = np.array([(x, y) for x, y, _ in r.spots]); k = len(pts)
    d_llm = np.array([np.hypot(pts[:, 0] - x, pts[:, 1] - y).min() * W for x, y in zip(ox, oy)])
    d_cen = np.hypot(ox - .5, oy - .5) * W
    sims = []
    for _ in range(300):
        rp = rng.random((k, 2)); sims.append([np.hypot(rp[:, 0] - x, rp[:, 1] - y).min() * W for x, y in zip(ox, oy)])
    d_rnd = np.mean(sims, axis=0)
    # random points restricted to the central 1.5 km box (where the site/river normally is)
    sims = []
    for _ in range(300):
        rp = .25 + .5 * rng.random((k, 2)); sims.append([np.hypot(rp[:, 0] - x, rp[:, 1] - y).min() * W for x, y in zip(ox, oy)])
    d_rnd_c = np.mean(sims, axis=0)
    rows.append(dict(gfe_id=r.gfe_id, n_obs=len(ob), k=k, d_llm=d_llm.mean(), d_center=d_cen.mean(), d_rand=d_rnd.mean(), d_rand_central=d_rnd_c.mean(),
                     within150_llm=(d_llm <= 150).mean(), within150_rand=np.mean([(np.array(x) <= 150).mean() for x in [[1]]]) if False else np.nan))
t = pd.DataFrame(rows); res["spot_tiles"] = int(len(t)); res["spot_obs"] = int(t.n_obs.sum())
if len(t) >= 5:
    for name, col in (("random_uniform", "d_rand"), ("random_central", "d_rand_central"), ("tile_center", "d_center")):
        w = wilcoxon(t.d_llm, t[col]); res[f"median_dist_m_llm_vs_{name}"] = [float(t.d_llm.median()), float(t[col].median())]
        res[f"wilcoxon_p_llm_vs_{name}"] = float(w.pvalue); res[f"tiles_llm_closer_{name}"] = int((t.d_llm < t[col]).sum())
        print(f"spot-level (n={len(t)} tiles, {res['spot_obs']} obs): median dist LLM {t.d_llm.median():.0f} m vs {name} {t[col].median():.0f} m | LLM closer in {(t.d_llm < t[col]).sum()}/{len(t)} tiles, Wilcoxon p={w.pvalue:.3f}")

# ---- exploratory: link suitability to the riparian greenness contrast used in Experiment 4
p = pd.read_parquet("reports/riparian_greenness_experiment/panel.parquet", columns=["gfe_id", "year", "d_ndvi"])
g = p[p.year.between(2013, 2024)].groupby("gfe_id").d_ndvi.mean()
s["d_ndvi"] = s.gfe_id.map(g); z = s.dropna(subset=["d_ndvi"])
if len(z) > 10:
    rho = spearmanr(z.suit, z.d_ndvi); res["spearman_suit_vs_riparian_ndvi_contrast"] = [float(rho.statistic), float(rho.pvalue), int(len(z))]
    print("exploratory: Spearman(suitability, riparian-minus-far NDVI) = %.2f (p=%.2f, n=%d)" % (rho.statistic, rho.pvalue, len(z)))
res["upstream_path_returned"] = float((s.path.map(len) >= 4).mean()); res["flow_direction_unclear"] = float(s.ans.map(lambda x: str(x.get("flow_direction", "")).lower().startswith("unclear")).mean())
print("upstream path returned for %.0f%% of tiles; flow direction 'unclear' in %.0f%%" % (100 * res["upstream_path_returned"], 100 * res["flow_direction_unclear"]))
json.dump(res, open(D + f"results_{B}.json", "w"), indent=1, default=float)
t.to_csv(D + f"spot_distances_{B}.csv", index=False)
