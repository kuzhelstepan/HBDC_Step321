"""Same disturbance test as run_llm.py, but with the DeepSeek API. VARIANT=side|two. Resumable, 4 parallel calls."""
import json, os, sys, time, pandas as pd
sys.path.insert(0, ".")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from analyze_images_ollama import encode_image, extract_json
from reports.llm_disturbance_pilot.prompts import PROMPT, PROMPT_SIDE, side_image
from reports.llm_disturbance_pilot.deepseek_client import chat
SIDE = os.environ.get("VARIANT", "side") == "side"
OUT = Path(f"reports/llm_disturbance_pilot/llm_answers_deepseek_{'side' if SIDE else 'two_images'}.jsonl")
done = {json.loads(l)["gfe_id"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
pairs = pd.read_parquet("reports/llm_disturbance_pilot/pairs.parquet").sample(frac=1, random_state=1)
lim = int(sys.argv[1]) if len(sys.argv) > 1 else len(pairs)

def one(r):
    t0 = time.time()
    try:
        if SIDE: txt = chat(PROMPT_SIDE.format(y0=r.y_before, y1=r.y_after), [side_image(r.before_path, r.after_path, r.y_before, r.y_after)])
        else: txt = chat(PROMPT, [encode_image(Path(r.before_path)), encode_image(Path(r.after_path))])
        ans, err = extract_json(txt), None
    except Exception as e:
        txt, ans, err = None, None, f"{type(e).__name__}: {e}"[:200]
    return {"gfe_id": int(r.gfe_id), "raw": txt, "ans": ans, "err": err, "sec": round(time.time() - t0, 1)}

todo = [r for r in pairs.head(lim).itertuples() if r.gfe_id not in done]
with ThreadPoolExecutor(4) as ex, OUT.open("a") as f:
    for rec in ex.map(one, todo):
        f.write(json.dumps(rec) + "\n"); f.flush(); print(rec["gfe_id"], rec["sec"], "s", rec["ans"] and rec["ans"].get("forest_loss"), rec["err"] or "", flush=True)
