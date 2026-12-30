"""Ask a VLM to rate bear salmon-feeding suitability of a river tile and mark candidate spots + upstream path. BACKEND=deepseek|ollama."""
import json, os, sys, time, requests, pandas as pd
sys.path.insert(0, ".")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from analyze_images_ollama import encode_image, extract_json, OLLAMA_URL, DEFAULT_MODEL
BACKEND = os.environ.get("BACKEND", "deepseek")
OUT = Path(f"reports/llm_bear_pilot/answers_{BACKEND}.jsonl")
PROMPT = """This is a 3 km x 3 km Sentinel-2 true-colour tile, north up, centred on a salmon census site on a river in British Columbia. Image coordinates: x from 0 (west edge) to 1 (east edge), y from 0 (north edge) to 1 (south edge).

Task: judge where bears (grizzly or black) would most likely fish for spawning salmon and leave carcasses on the forest floor. Good spots are typically shallow riffles and gravel bars, braided or narrow channels, log jams, confluences with tributaries, and pools below falls/cascades, with forest close to the bank so carcasses are carried into the riparian zone.

Return only JSON:
{"salmon_stream_visible": true | false,
 "flow_direction": "compass direction the main river flows TOWARD, or unclear",
 "upstream_path": [[x, y], ...] (4 to 8 points tracing the main channel from the tile centre upstream to the tile edge),
 "bear_feeding_suitability": 0.0 to 1.0 (overall suitability of this tile),
 "spots": [{"x": 0-1, "y": 0-1, "type": "riffle|gravel_bar|log_jam|confluence|falls_pool|narrow_channel|other", "score": 0-1}] (up to 5, best first),
 "reason": "one short sentence"}"""


def call(text, img_b64):
    if BACKEND == "deepseek":
        from reports.llm_disturbance_pilot.deepseek_client import chat
        return chat(text, [img_b64])
    pl = {"model": DEFAULT_MODEL, "stream": False, "think": False, "options": {"temperature": 0, "seed": 42},
          "messages": [{"role": "user", "content": text, "images": [img_b64]}]}
    return requests.post(f"{OLLAMA_URL}/api/chat", json=pl, timeout=900).json()["message"]["content"]


def one(r):
    t0 = time.time()
    try:
        txt = call(PROMPT, encode_image(Path(r.image_path), 768)); ans, err = extract_json(txt), None
    except Exception as e:
        ans, err = None, f"{type(e).__name__}: {e}"[:200]
    return {"gfe_id": int(r.gfe_id), "ans": ans, "err": err, "sec": round(time.time() - t0, 1)}


s = pd.read_parquet("reports/llm_bear_pilot/sample.parquet").sample(frac=1, random_state=3)
done = {json.loads(l)["gfe_id"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
lim = int(sys.argv[1]) if len(sys.argv) > 1 else len(s)
todo = [r for r in s.head(lim).itertuples() if r.gfe_id not in done]
with ThreadPoolExecutor(4 if BACKEND == "deepseek" else 1) as ex, OUT.open("a") as f:
    for rec in ex.map(one, todo):
        f.write(json.dumps(rec) + "\n"); f.flush()
        print(rec["gfe_id"], rec["sec"], "s", rec["ans"] and rec["ans"].get("bear_feeding_suitability"), rec["err"] or "", flush=True)
