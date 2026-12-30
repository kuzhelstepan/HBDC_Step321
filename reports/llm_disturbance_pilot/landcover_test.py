"""Q1: can the local VLM estimate land-cover shares? Compare with VRI 2017 at the 25 grid points per site."""
import os, json, sys, requests, numpy as np, pandas as pd
sys.path.insert(0, "."); from pathlib import Path
from analyze_images_ollama import encode_image, extract_json, OLLAMA_URL, DEFAULT_MODEL
R = "vegetationtraining/salmon_sites"; CLS = ["forest", "water", "open_vegetation_or_cleared", "bare_or_built"]
pts = pd.read_parquet(f"{R}/site_points.parquet")[["sample_id", "gfe_id"]]
v = pd.read_parquet(f"{R}/vri_labels_2002_2024.parquet", columns=["sample_id", "year", "bclcs_l2"]); v = v[(v.year == 2017) & v.bclcs_l2.notna()].merge(pts, on="sample_id")
v["c"] = v.bclcs_l2.map({"T": "forest", "W": "water", "N": "open_vegetation_or_cleared", "L": "bare_or_built"})
truth = v.groupby("gfe_id").c.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=CLS, fill_value=0)
truth = truth[v.groupby("gfe_id").size() >= 20]
ls = pd.read_parquet(f"{R}/landsat_features_1984_2024.parquet", columns=["sample_id", "year", "green", "swir1", "ndvi"]); ls = ls[ls.year == 2017].merge(pts, on="sample_id")
mn = (ls.green - ls.swir1) / (ls.green + ls.swir1)
ls["c"] = np.select([mn > 0, ls.ndvi >= 0.55, ls.ndvi >= 0.3], ["water", "forest", "open_vegetation_or_cleared"], "bare_or_built")   # untuned thresholds
spec = ls.groupby("gfe_id").c.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=CLS, fill_value=0)
m = pd.read_parquet("cleandata/images_metadata.parquet"); m = m[(m.status == "downloaded") & (m.analysis_yr == 2017)].set_index("gfe_id").image_path
ids = sorted(set(truth.index) & set(m.index) & set(spec.index)); ids = list(np.random.default_rng(7).choice(ids, 40, replace=False))
PROMPT = """This is a 3 km x 3 km Sentinel-2 true-colour tile (10 m pixels, north up) in British Columbia. Estimate the share of the tile area covered by each class; shares must sum to 1.0. Black or transparent pixels are missing data: exclude them.
Classes: "forest" (trees, dark green canopy), "water" (rivers, lakes, ocean), "open_vegetation_or_cleared" (grass, shrub, wetland, farmland, clearcuts, young regrowth), "bare_or_built" (rock, gravel bars, roads, buildings, bare ground, snow).
Return only JSON: {"forest": 0-1, "water": 0-1, "open_vegetation_or_cleared": 0-1, "bare_or_built": 0-1}"""
DS = os.environ.get("BACKEND") == "deepseek"
out = Path("reports/llm_disturbance_pilot/landcover_answers_deepseek.jsonl" if DS else "reports/llm_disturbance_pilot/landcover_answers.jsonl"); done = {json.loads(l)["gfe_id"] for l in out.read_text().splitlines()} if out.exists() else set()
for g in ids:
    if g in done: continue
    if DS:
        from reports.llm_disturbance_pilot.deepseek_client import chat
        try: a = extract_json(chat(PROMPT, [encode_image(Path(m[g]))]))
        except Exception as e: a = None
        with out.open("a") as f: f.write(json.dumps({"gfe_id": int(g), "ans": a}) + "\n")
        continue
    pl = {"model": DEFAULT_MODEL, "stream": False, "think": False, "options": {"temperature": 0, "seed": 42}, "messages": [{"role": "user", "content": PROMPT, "images": [encode_image(Path(m[g]))]}]}
    try: a = extract_json(requests.post(f"{OLLAMA_URL}/api/chat", json=pl, timeout=900).json()["message"]["content"])
    except Exception as e: a = None
    with out.open("a") as f: f.write(json.dumps({"gfe_id": int(g), "ans": a}) + "\n")
A = {json.loads(l)["gfe_id"]: json.loads(l)["ans"] for l in out.read_text().splitlines()}
rows = []
for g in ids:
    if not A.get(g): continue
    s = np.array([float(A[g].get(c, 0) or 0) for c in CLS]); s = s / s.sum() if s.sum() > 0 else s
    rows.append((g, s, truth.loc[g, CLS].values, spec.loc[g, CLS].values))
mean = truth.loc[ids, CLS].mean().values
print("n sites:", len(rows)); print("class          LLM_MAE spec_MAE mean_MAE  LLM_r  spec_r  truth_mean")
for i, c in enumerate(CLS):
    t = np.array([r[2][i] for r in rows]); l = np.array([r[1][i] for r in rows]); sp = np.array([r[3][i] for r in rows])
    cor = lambda x: np.corrcoef(x, t)[0, 1] if x.std() > 0 and t.std() > 0 else np.nan
    print(f"{c:<27}{np.abs(l-t).mean():.3f}  {np.abs(sp-t).mean():.3f}  {np.abs(mean[i]-t).mean():.3f}   {cor(l):.2f}   {cor(sp):.2f}   {t.mean():.2f}")
print("overall MAE  LLM %.3f | spectral rule %.3f | predict-mean %.3f" % (np.mean([np.abs(r[1]-r[2]).mean() for r in rows]), np.mean([np.abs(r[3]-r[2]).mean() for r in rows]), np.mean([np.abs(mean-r[2]).mean() for r in rows])))

out_json = {"backend": "deepseek" if DS else "ollama", "n_sites": len(rows), "classes": {}}
for i, c in enumerate(CLS):
    t = np.array([r[2][i] for r in rows]); l = np.array([r[1][i] for r in rows]); sp = np.array([r[3][i] for r in rows])
    cor = lambda x: float(np.corrcoef(x, t)[0, 1]) if x.std() > 0 and t.std() > 0 else None
    out_json["classes"][c] = dict(mae_llm=float(np.abs(l - t).mean()), mae_spectral=float(np.abs(sp - t).mean()), mae_mean=float(np.abs(mean[i] - t).mean()),
                                  r_llm=cor(l), r_spectral=cor(sp), truth_mean=float(t.mean()))
out_json["overall"] = dict(llm=float(np.mean([np.abs(r[1] - r[2]).mean() for r in rows])), spectral=float(np.mean([np.abs(r[3] - r[2]).mean() for r in rows])),
                           predict_mean=float(np.mean([np.abs(mean - r[2]).mean() for r in rows])))
json.dump(out_json, open(f"reports/llm_disturbance_pilot/landcover_results_{out_json['backend']}.json", "w"), indent=1)
