"""Analyse every river satellite tile with a local Ollama vision model and add the results to cleandata/.

    .venv/bin/python analyze_images_ollama.py --limit 5        # smoke test
    .venv/bin/python analyze_images_ollama.py                  # full run, resumable (Ctrl-C is safe)
    .venv/bin/python analyze_images_ollama.py --merge-only     # just rebuild the cleandata columns

Raw model answers are appended to cleandata/image_llm_features.jsonl (one line per image, the source of truth
for resuming). The flattened `llm_*` columns are then written to cleandata/image_llm_features.{parquet,csv} and
merged on `gfe_id` into rivers, images_metadata, salmon_clean and salmon_clean_wide.
"""

import argparse
import base64
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:26b"

ENUMS = {
    "image_quality": ["clear", "partial_occlusion", "heavy_cloud_or_shadow", "unusable"],
    "riparian_vegetation_density": ["none", "sparse", "moderate", "dense", "unclear"],
    "canopy_color_vigor": ["low_green_or_senescent", "mixed", "high_green", "unclear"],
    "bare_bank_or_gravel_extent": ["none", "small", "moderate", "large", "unclear"],
}
BOOL_FIELDS = ["water_visible", "shoreline_visible"]
TRISTATE_FIELD = "human_or_disturbance_present"  # true | false | "unclear"
UNCLEAR_FALLBACK = {"image_quality": "unusable"}
GAMMA = 0.6        # fixed brightening: the 0-3000 reflectance PNGs are very dark; same curve for every site
GAMMA_LUT = [round(255 * (i / 255) ** GAMMA) for i in range(256)] * 3   # one table per RGB channel
MERGE_EVERY = 500   # refresh cleandata/ columns after this many new images

PROMPT = """This is a 1 km x 1 km Sentinel-2 true-colour tile (10 m pixels, north up) centred on a salmon census site. Black or transparent areas are missing data, not water.

Inspect this shoreline/riparian image and extract structured visual features relevant to comparing shore vegetation across sites or time periods.

Return a JSON object with these exact keys:
{
  "image_quality": "clear" | "partial_occlusion" | "heavy_cloud_or_shadow" | "unusable",
  "water_visible": true | false,
  "shoreline_visible": true | false,
  "riparian_vegetation_density": 0.0 to 1.0 | null,
  "canopy_color_vigor": "low_green_or_senescent" | "mixed" | "high_green" | "unclear",
  "bare_bank_or_gravel_extent": "none" | "small" | "moderate" | "large" | "unclear",
  "human_or_disturbance_present": true | false | "unclear",
  "disturbance_types": ["none"],
  "key_observations": "1-2 concise factual sentences describing visible water, banks, and vegetation."
}

Rules:
- Set "riparian_vegetation_density" to a float from 0.0 to 1.0 estimating the fraction of the visible shoreline/riparian corridor covered by vegetation (e.g., 0.0 = no vegetation, 0.25 = sparse, 0.5 = moderate, 0.85+ = dense). Round to 2 decimal places.
- Use null for "riparian_vegetation_density" and "unclear" for categorical fields if clouds, shadows, missing data, low resolution, or framing prevents reliable judgment.
- Only include non-"none" items in "disturbance_types" (e.g., "road", "logging_clearing", "agriculture", "urban", "reservoir_or_dam") if visually evident.
- Keep "key_observations" strictly factual and concise."""


FEATURE_COLS = [f"llm_{k}" for k in [*ENUMS, *BOOL_FIELDS, TRISTATE_FIELD, "disturbance_types", "key_observations"]]
META_COLS = ["llm_model", "llm_status", "llm_error", "llm_analyzed_at"]
MERGE_TARGETS = ["rivers", "images_metadata", "salmon_clean", "salmon_clean_wide"]


def encode_image(path: Path, size: int = 512) -> str:
    """PNG -> brightened, upscaled RGB base64 (transparent no-data pixels become black)."""
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
    bg.alpha_composite(im)
    rgb = bg.convert("RGB").point(GAMMA_LUT).resize((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def extract_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def normalise(raw: dict) -> dict:
    """Coerce a model answer into the fixed vocabulary; anything off-spec becomes 'unclear'/None."""
    out = {}
    for key, allowed in ENUMS.items():
        v = str(raw.get(key, "")).strip().lower()
        out[key] = v if v in allowed else UNCLEAR_FALLBACK.get(key, "unclear")
    for key in BOOL_FIELDS:
        v = raw.get(key)
        out[key] = v if isinstance(v, bool) else (str(v).strip().lower() == "true" if v is not None else None)
    v = raw.get(TRISTATE_FIELD)
    out[TRISTATE_FIELD] = {True: "true", False: "false"}.get(v) if isinstance(v, bool) else (
        str(v).strip().lower() if str(v).strip().lower() in ("true", "false") else "unclear")
    types = raw.get("disturbance_types") or []
    if isinstance(types, str):
        types = [types]
    types = sorted({re.sub(r"\s+", "_", str(t).strip().lower()) for t in types} - {"", "none"})
    out["disturbance_types"] = ";".join(types)
    out["key_observations"] = str(raw.get("key_observations", "")).strip()
    return out


def analyse_one(session: requests.Session, model: str, gfe_id: int, image_path: Path, retries: int = 3) -> dict:
    rec = {"gfe_id": int(gfe_id), "image_path": str(image_path.relative_to(ROOT)), "llm_model": model}
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            payload = {
                "model": model, "stream": False, "think": False,
                "options": {"temperature": 0, "seed": 42},
                "messages": [{"role": "user", "content": PROMPT, "images": [encode_image(image_path)]}],
            }
            r = session.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=600)
            r.raise_for_status()
            content = r.json()["message"]["content"]
            rec.update(llm_status="ok", llm_error=None, raw=content, result=normalise(extract_json(content)))
            break
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:300]}"
            time.sleep(2 * attempt)
    else:
        rec.update(llm_status="error", llm_error=last_err, raw=None, result=None)
    rec["llm_analyzed_at"] = pd.Timestamp.now("UTC").isoformat(timespec="seconds")
    return rec


def load_cache(path: Path) -> dict[int, dict]:
    """Read the JSONL progress log; a truncated last line (killed mid-write) is ignored."""
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
                cache[rec["gfe_id"]] = rec   # later lines win
            except (json.JSONDecodeError, KeyError):
                continue
    return cache


def flatten(cache: dict[int, dict]) -> pd.DataFrame:
    rows = []
    for gfe_id, rec in cache.items():
        row = {"gfe_id": gfe_id, "llm_model": rec["llm_model"], "llm_status": rec["llm_status"],
               "llm_error": rec["llm_error"], "llm_analyzed_at": rec["llm_analyzed_at"]}
        row.update({f"llm_{k}": v for k, v in (rec["result"] or {}).items()})
        rows.append(row)
    df = pd.DataFrame(rows, columns=["gfe_id", *FEATURE_COLS, *META_COLS])
    for c in ["llm_water_visible", "llm_shoreline_visible"]:
        df[c] = df[c].astype("boolean")
    str_cols = [c for c in df.columns if c not in ("gfe_id", "llm_water_visible", "llm_shoreline_visible")]
    df[str_cols] = df[str_cols].astype("string")
    df["gfe_id"] = df["gfe_id"].astype("int64")
    return df.sort_values("gfe_id").reset_index(drop=True)


def merge_into_cleandata(clean_dir: Path, feats: pd.DataFrame, quiet: bool = False) -> None:
    feats.to_parquet(clean_dir / "image_llm_features.parquet", index=False)
    feats.to_csv(clean_dir / "image_llm_features.csv", index=False)
    for name in MERGE_TARGETS:
        pq = clean_dir / f"{name}.parquet"
        if not pq.exists():
            print(f"  skip {name}: not found")
            continue
        df = pd.read_parquet(pq)
        df = df.drop(columns=[c for c in df.columns if c.startswith("llm_")]).merge(feats, on="gfe_id", how="left")
        df.to_parquet(pq, index=False)
        df.to_csv(pq.with_suffix(".csv"), index=False)
        if not quiet:
            print(f"  {name:<18} {len(df):>8,} rows | rows with llm_status=ok: {(df.llm_status == 'ok').sum():,}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--clean-dir", type=Path, default=ROOT / "cleandata")
    ap.add_argument("--limit", type=int, help="analyse at most N pending images (smoke test)")
    ap.add_argument("--workers", type=int, default=1, help="parallel requests (only helps if OLLAMA_NUM_PARALLEL > 1)")
    ap.add_argument("--skip-errors", action="store_true", help="do not retry images whose last status was 'error'")
    ap.add_argument("--overwrite", action="store_true", help="re-analyse every image")
    ap.add_argument("--merge-only", action="store_true", help="skip analysis, only rebuild cleandata columns")
    args = ap.parse_args()

    jsonl = args.clean_dir / "image_llm_features.jsonl"
    cache = load_cache(jsonl)

    if not args.merge_only:
        try:
            tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()["models"]
        except Exception as e:
            sys.exit(f"Ollama is not reachable at {OLLAMA_URL} ({e}). Start it with `ollama serve`.")
        if args.model not in {m["name"] for m in tags}:
            sys.exit(f"Model {args.model!r} not installed. Run `ollama pull {args.model}`.")

        reg = pd.read_parquet(args.clean_dir / "images_registry.parquet")[["gfe_id", "image_path"]]
        reg = reg.drop_duplicates("gfe_id")
        done = set() if args.overwrite else {g for g, r in cache.items()
                                              if r["llm_status"] == "ok" or (r["llm_status"] == "error" and args.skip_errors)}
        pending = reg[~reg.gfe_id.isin(done)]
        todo = pending.head(args.limit) if args.limit else pending
        print(f"{len(reg):,} images | {len(reg) - len(pending):,} already done | "
              f"{len(todo):,} to analyse with {args.model}  (Ctrl-C is safe; re-run to continue)")

        t0, n, errors, interrupted = time.time(), 0, 0, False
        batch_size = max(args.workers * 2, 2)
        session = requests.Session()
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool, jsonl.open("a") as out:
                for start in range(0, len(todo), batch_size):
                    batch = todo.iloc[start:start + batch_size]
                    futures = [pool.submit(analyse_one, session, args.model, r.gfe_id, ROOT / r.image_path)
                               for r in batch.itertuples(index=False)]
                    try:
                        for fut in as_completed(futures):
                            rec = fut.result()
                            out.write(json.dumps(rec) + "\n"); out.flush()
                            cache[rec["gfe_id"]] = rec
                            n += 1
                            errors += rec["llm_status"] == "error"
                            if n % 10 == 0 or n == len(todo) or n <= 3:
                                rate = n / (time.time() - t0)
                                print(f"[{n:>5}/{len(todo)}] {1/rate:5.1f}s/img  eta {(len(todo) - n) / rate / 60:6.1f} min  errors={errors}",
                                      flush=True)
                            if n % MERGE_EVERY == 0:
                                merge_into_cleandata(args.clean_dir, flatten(cache), quiet=True)
                    except KeyboardInterrupt:
                        interrupted = True
                        for f in futures:
                            f.cancel()
                        for f in futures:   # keep results of requests that were already running
                            if f.done() and not f.cancelled():
                                rec = f.result()
                                if rec["gfe_id"] not in cache or cache[rec["gfe_id"]] is not rec:
                                    out.write(json.dumps(rec) + "\n"); out.flush(); cache[rec["gfe_id"]] = rec
                        break
        except KeyboardInterrupt:
            interrupted = True
        finally:
            session.close()
        if interrupted:
            print("\nInterrupted - progress is saved. Re-run the same command to continue.")

    print("\nMerging into cleandata/ ...")
    merge_into_cleandata(args.clean_dir, flatten(cache))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
