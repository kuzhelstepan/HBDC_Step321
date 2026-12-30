import sys, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
d = pd.read_parquet("reports/llm_disturbance_pilot/pairs.parquet")
a = pd.DataFrame([json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "reports/llm_disturbance_pilot/llm_answers.jsonl")]).drop_duplicates("gfe_id", keep="last")
d = d.merge(a, on="gfe_id"); print("errors:", d.err.notna().sum())
d["pred"] = d.ans.map(lambda x: bool(x and x.get("forest_loss")))
d["conf"] = d.ans.map(lambda x: float(x.get("confidence", 0)) if x else 0)
d["frac"] = d.ans.map(lambda x: float(x.get("loss_fraction_of_tile", 0) or 0) if x else 0)
d["type"] = d.ans.map(lambda x: x.get("type") if x else None)
tp = ((d.pred) & (d.truth == 1)).sum(); fp = ((d.pred) & (d.truth == 0)).sum()
fn = ((~d.pred) & (d.truth == 1)).sum(); tn = ((~d.pred) & (d.truth == 0)).sum()
print(f"LLM  TP={tp} FP={fp} FN={fn} TN={tn}  recall={tp/(tp+fn):.2f} precision={tp/max(tp+fp,1):.2f} specificity={tn/(tn+fp):.2f} acc={(tp+tn)/len(d):.2f}")
sc = d.frac.where(d.pred, 0); print("AUC (loss_fraction):", round(roc_auc_score(d.truth, d.frac), 2))
# NBR baseline: change in site-grid NBR between the two image years (no LLM)
R = "vegetationtraining/salmon_sites"
pts = pd.read_parquet(f"{R}/site_points.parquet")[["sample_id", "gfe_id"]]
ls = pd.read_parquet(f"{R}/landsat_features_1984_2024.parquet", columns=["sample_id", "year", "nbr"]).merge(pts, on="sample_id")
ls["nbr"] -= ls.groupby("year").nbr.transform("median")
g = ls.groupby(["gfe_id", "year"]).nbr.apply(lambda s: s.quantile(0.1)).unstack()   # 10th pct = worst patch
d["dnbr"] = [g.loc[i, a_] - g.loc[i, b_] for i, a_, b_ in zip(d.gfe_id, d.y_after, d.y_before)]
print("AUC (grid 10th-pct dNBR, deterministic):", round(roc_auc_score(d.truth, -d.dnbr), 2))
print(d.groupby("truth").agg(n=("pred", "size"), flagged=("pred", "sum"), mean_frac=("frac", "mean")))
print(d[d.truth == 1].groupby(pd.cut(d.share, [0, .3, .4, 1])).pred.agg(["size", "mean"]).rename(columns={"mean": "recall"}))
print(d.loc[d.pred, "type"].value_counts().to_dict())
d.drop(columns=["raw"]).to_csv(sys.argv[2] if len(sys.argv) > 2 else "reports/llm_disturbance_pilot/results.csv", index=False)
print(d[(d.pred != (d.truth == 1))][["gfe_id", "truth", "y_before", "y_after", "share", "type", "conf"]].to_string())
