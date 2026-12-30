"""Ask the local VLM whether forest was removed between two Landsat tiles. Blind to truth; resumable."""
import json, sys, time, requests, pandas as pd
sys.path.insert(0, ".")
from analyze_images_ollama import encode_image, extract_json, OLLAMA_URL, DEFAULT_MODEL
from pathlib import Path
import os, io, base64
from PIL import Image, ImageDraw
SIDE = os.environ.get("VARIANT") == "side"
OUT = Path("reports/llm_disturbance_pilot/llm_answers_side.jsonl" if SIDE else "reports/llm_disturbance_pilot/llm_answers.jsonl")
from reports.llm_disturbance_pilot.prompts import PROMPT, PROMPT_SIDE, side_image
done = {json.loads(l)["gfe_id"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
pairs = pd.read_parquet("reports/llm_disturbance_pilot/pairs.parquet").sample(frac=1, random_state=1)  # shuffled order
lim = int(sys.argv[1]) if len(sys.argv) > 1 else len(pairs)
for r in pairs.head(lim).itertuples():
    if r.gfe_id in done: continue
    t0 = time.time()
    payload = {"model": DEFAULT_MODEL, "stream": False, "think": False, "options": {"temperature": 0, "seed": 42},
               "messages": [{"role": "user", "content": PROMPT_SIDE.format(y0=r.y_before, y1=r.y_after) if SIDE else PROMPT,
                             "images": [side_image(r.before_path, r.after_path, r.y_before, r.y_after)] if SIDE else [encode_image(Path(r.before_path)), encode_image(Path(r.after_path))]}]}
    try:
        txt = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=900).json()["message"]["content"]
        ans = extract_json(txt); err = None
    except Exception as e:
        ans, txt, err = None, None, f"{type(e).__name__}: {e}"[:200]
    with OUT.open("a") as f: f.write(json.dumps({"gfe_id": int(r.gfe_id), "raw": txt, "ans": ans, "err": err, "sec": round(time.time() - t0, 1)}) + "\n")
    print(r.gfe_id, round(time.time() - t0, 1), "s", ans and ans.get("forest_loss"), err or "", flush=True)
