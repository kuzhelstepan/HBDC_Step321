"""Quality-check every downloaded satellite tile with a local Ollama vision model and re-download bad ones.

    .venv/bin/python check_and_redownload_images.py --check-only --limit 20     # look only, change nothing
    .venv/bin/python check_and_redownload_images.py --limit 20                  # check + repair 20 images
    .venv/bin/python check_and_redownload_images.py --source landsat --collection LE07 --years 2003-2012
    .venv/bin/python check_and_redownload_images.py                             # everything, resumable (Ctrl-C is safe)
    .venv/bin/python check_and_redownload_images.py --sync-only                 # just rebuild indices / clean tables

Per image:
  1. Pixel checks (no model): PNG decodes, expected size, share of black/transparent (missing-data) pixels.
  2. Ollama vision check: complete? cloud / shadow / haze fractions, overall quality.
  3. If it fails:
       * decode/size problem  -> download the same scene again (up to --redownload-tries times);
       * clouds, shadows, missing data (e.g. Landsat 7 SLC-off stripes) -> shift to another scene of the SAME
         survey year: other dates in June-September first, then the window widened by --widen-months, ranked by
         full footprint coverage and cloud cover. Scenes already tried are never tried again.
     The first candidate that passes replaces the image; if none passes, the best candidate replaces the original
     only when it is clearly better (score +--min-improvement), otherwise the original is kept.
  Replacing updates the PNG (old file removed), the folder's registry and status file (Landsat: images_landsat.csv /
  site_landsat.json, Sentinel-2: images.csv / site.json), the global registry /
  metadata, and the clean tables (image_path via sync_river_image_metadata, hist_image_path for Landsat).

Every decision is appended to cleandata/image_quality_checks.jsonl (the resume log); the latest verdict per image is
written to cleandata/image_quality.{parquet,csv}.
"""

import argparse
import base64
import calendar
import datetime
import io
import json
import os
import random
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

from analyze_images_ollama import DEFAULT_MODEL, GAMMA_LUT, OLLAMA_URL, extract_json

ROOT = Path(__file__).resolve().parent
CLEAN = ROOT / "cleandata"
LOG = CLEAN / "image_quality_checks.jsonl"

GEE_PROJECT = "yolo-dataset-ipeline"
KEY_FILE = ROOT / "earth-engine-key.json"
SERVICE_ACCOUNT_EMAIL = "earth-engine-runner@yolo-dataset-ipeline.iam.gserviceaccount.com"
BUFFER_M = 1500
IMAGE_SIZE_PX = 768
CUTOFF_DATE = "2017-06-23"

# collection -> (first year, last year, RGB bands). Landsat 5 ends 2012, Landsat 8 starts 2013.
LANDSAT = {
    "LANDSAT/LC08/C02/T1_L2": (2013, 2016, ["SR_B4", "SR_B3", "SR_B2"]),
    "LANDSAT/LE07/C02/T1_L2": (1999, 2016, ["SR_B3", "SR_B2", "SR_B1"]),
    "LANDSAT/LT05/C02/T1_L2": (1984, 2012, ["SR_B3", "SR_B2", "SR_B1"]),
}
S2 = "COPERNICUS/S2_SR_HARMONIZED"
S2_BANDS = ["B4", "B3", "B2"]
SOURCES = {
    "landsat": dict(root="riverdatabase", registry="images_registry_pre_s2", metadata="images_metadata_pre_s2",
                    year_col="matched_year", prefix="hist", registry_csv="images_landsat.csv", site_json="site_landsat.json"),
    "s2": dict(root="riverdatabase", registry="images_registry", metadata="images_metadata",
               year_col="dataset_year", prefix="s2", registry_csv="images.csv", site_json="site.json"),
}
QUALITY_RANK = {"clear": 3, "partial_occlusion": 2, "heavy_cloud_or_shadow": 1, "unusable": 0}

QA_PROMPT = """This is a 3 km x 3 km true-colour satellite tile (north up, brightened for visibility) centred on a salmon census site. Black or transparent pixels are missing data, not water. White or very bright grey patches are usually clouds (or snow); dark patches beside them are cloud shadows.

Judge whether this tile is a complete, good-quality image for measuring shoreline vegetation. Return a JSON object with these exact keys:
{
  "complete": true | false,
  "missing_data_fraction": 0.0 to 1.0,
  "cloud_cover_fraction": 0.0 to 1.0,
  "cloud_shadow_fraction": 0.0 to 1.0,
  "haze_or_smoke": true | false,
  "image_quality": "clear" | "partial_occlusion" | "heavy_cloud_or_shadow" | "unusable",
  "issues": ["none"],
  "summary": "one short factual sentence"
}

Rules:
- "complete" is false if the picture is cut off, mostly blank, has black diagonal stripes or large black blocks inside the frame, or does not fill the frame with imagery.
- Thin black wedges or borders along the outer edges (under about 10% of the frame) come from the satellite's rotated footprint and are normal: they do NOT make the tile incomplete.
- Very dark blue or black-green areas that show water texture or shoreline are deep water, not missing data.
- Estimate each fraction over the whole frame, rounded to 2 decimals.
- "issues" may contain: "clouds", "cloud_shadow", "haze_or_smoke", "missing_data_stripes", "black_or_blank_areas", "cut_off", "snow_or_ice", "blurry_or_artifacts". Use ["none"] if none apply.
- Be strict: "clear" means at most a few percent cloud or shadow and no missing data."""


# ---------------------------------------------------------------------------------------------------------------
# Pixel checks and verdict
# ---------------------------------------------------------------------------------------------------------------
def pixel_stats(data: bytes) -> dict:
    """Decode the PNG and measure it. Never raises."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            fmt, size = img.format, img.size
            has_alpha = "A" in img.getbands()
            rgba = np.asarray(img.convert("RGBA"))
    except Exception as e:  # truncated / corrupt file
        return {"corrupt": True, "wrong_size": False, "error": f"{type(e).__name__}: {str(e)[:120]}",
                "missing_frac": 1.0, "bright_frac": 0.0}
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3]
    # Earth Engine writes no-data as transparent pixels; very dark but opaque pixels are real (deep water).
    visible = alpha > 0 if has_alpha else rgb.max(axis=2) > 3
    bright = visible & (rgb.min(axis=2) >= 230)
    wrong = fmt != "PNG" or max(size) != IMAGE_SIZE_PX or min(size) < IMAGE_SIZE_PX * 0.95
    return {"corrupt": False, "wrong_size": bool(wrong), "error": None, "size": list(size),
            "missing_frac": round(float(1 - visible.mean()), 4), "bright_frac": round(float(bright.mean()), 4)}


def judge(px: dict, llm: dict | None, max_missing: float, max_cloud: float) -> dict:
    """Combine pixel stats and the model's answer into pass/fail, the failure reasons and a 0-1 score."""
    reasons = []
    if px["corrupt"] or px["wrong_size"]:
        reasons.append("bad_download")
    if px["missing_frac"] > max_missing:
        reasons.append("missing_data")
    cloudy = 0.0
    quality = None
    if llm is not None:
        quality = llm["image_quality"]
        cloudy = min(1.0, llm["cloud_cover_fraction"] + llm["cloud_shadow_fraction"])
        # the model's "incomplete" is only trusted when the pixels back it up: it over-reads thin footprint borders
        if not llm["complete"] and px["missing_frac"] >= max_missing / 2:
            reasons.append("incomplete")
        if cloudy > max_cloud or quality in ("heavy_cloud_or_shadow", "unusable"):
            reasons.append("clouds")
    score = 0.0 if px["corrupt"] or quality == "unusable" else (1 - px["missing_frac"]) * (1 - cloudy)
    return {"passed": not reasons and llm is not None, "reasons": reasons, "score": round(score, 4),
            "cloud_total": round(cloudy, 3)}


# ---------------------------------------------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------------------------------------------
def encode_for_llm(data: bytes, size: int = 512) -> str:
    im = Image.open(io.BytesIO(data)).convert("RGBA")
    bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
    bg.alpha_composite(im)
    rgb = bg.convert("RGB").point(GAMMA_LUT).resize((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _frac(v) -> float:
    try:
        return min(1.0, max(0.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


def normalise_llm(raw: dict) -> dict:
    quality = str(raw.get("image_quality", "")).strip().lower()
    issues = raw.get("issues") or []
    issues = [issues] if isinstance(issues, str) else issues
    return {
        "complete": raw.get("complete") is True or str(raw.get("complete")).strip().lower() == "true",
        "missing_data_fraction": _frac(raw.get("missing_data_fraction")),
        "cloud_cover_fraction": _frac(raw.get("cloud_cover_fraction")),
        "cloud_shadow_fraction": _frac(raw.get("cloud_shadow_fraction")),
        "haze_or_smoke": raw.get("haze_or_smoke") is True,
        "image_quality": quality if quality in QUALITY_RANK else "unusable",
        "issues": sorted({str(i).strip().lower() for i in issues} - {"", "none"}),
        "summary": str(raw.get("summary", "")).strip()[:300],
    }


def ask_llm(session: requests.Session, model: str, data: bytes, retries: int = 3) -> dict:
    """Return the normalised answer; raise RuntimeError if the model could not be used."""
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = session.post(f"{OLLAMA_URL}/api/chat", timeout=600, json={
                "model": model, "stream": False, "think": False, "options": {"temperature": 0, "seed": 42},
                "messages": [{"role": "user", "content": QA_PROMPT, "images": [encode_for_llm(data)]}]})
            r.raise_for_status()
            return normalise_llm(extract_json(r.json()["message"]["content"]))
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(2 * attempt)
    raise RuntimeError(f"Ollama check failed: {last}")


def check_bytes(session, model, data: bytes, args) -> dict:
    """Pixel checks first; the model is only asked when the tile decodes and is not mostly empty."""
    px = pixel_stats(data)
    llm = None
    if not px["corrupt"] and not px["wrong_size"] and px["missing_frac"] <= 0.5:
        llm = ask_llm(session, model, data)
    return {"px": px, "llm": llm, **judge(px, llm, args.max_missing_frac, args.max_cloud_frac)}


# ---------------------------------------------------------------------------------------------------------------
# Earth Engine (same scenes, rendering and throttling as the download notebooks)
# ---------------------------------------------------------------------------------------------------------------
class Throttle:
    def __init__(self, per_sec: float):
        self.interval, self._lock, self._next, self._pause = 1.0 / per_sec, threading.Lock(), 0.0, 0.0

    def wait(self):
        while True:
            with self._lock:
                now = time.time()
                start = max(now, self._next, self._pause)
                if start <= now:
                    self._next = now + self.interval
                    return
            time.sleep(min(start - now, 5.0))

    def pause(self, seconds: float):
        with self._lock:
            self._pause = max(self._pause, time.time() + seconds)


throttle = Throttle(4)
_RATE = ("too many requests", "quota", "rate limit", "ratelimit", "resource_exhausted", "429", "user memory limit",
         "too many concurrent")
_TRANSIENT = ("timed out", "timeout", "502", "503", "504", "500", "internal error", "connection",
              "temporarily unavailable", "deadline")


def with_retry(fn, tries: int = 8):
    for attempt in range(1, tries + 1):
        throttle.wait()
        try:
            return fn()
        except Exception as e:
            msg = str(e).lower()
            rate = any(m in msg for m in _RATE)
            transient = any(m in msg for m in _TRANSIENT) or isinstance(e, (requests.ConnectionError, requests.Timeout))
            if not (rate or transient) or attempt == tries:
                raise
            delay = min(120.0, 2.0 * 2 ** (attempt - 1)) * random.uniform(0.8, 1.3)
            if rate:
                throttle.pause(max(delay, 30.0))
            time.sleep(delay)


_ee = None
_ee_lock = threading.Lock()


def earth_engine():
    global _ee
    with _ee_lock:
        if _ee is None:
            import ee
            ee.Initialize(ee.ServiceAccountCredentials(SERVICE_ACCOUNT_EMAIL, str(KEY_FILE)), project=GEE_PROJECT)
            _ee = ee
    return _ee


def render_rgb(ee, img, collection):
    """Landsat C2 SR -> reflectance RGB with the QA_PIXEL cloud/shadow/snow mask (as in the notebook)."""
    qa = img.select("QA_PIXEL")
    clear = qa.bitwiseAnd((1 << 0) | (1 << 1) | (1 << 3) | (1 << 4)).eq(0)
    if collection == "LANDSAT/LC08/C02/T1_L2":
        clear = clear.And(qa.bitwiseAnd(1 << 2).eq(0))
    optical = img.select("SR_B.*").multiply(0.0000275).add(-0.2).clamp(0, 1)
    return img.addBands(optical, None, True).select(LANDSAT[collection][2]).updateMask(clear)


def collections_for(source: str, year: int) -> list[str]:
    if source == "s2":
        return [S2]
    return [c for c, (a, b, _) in LANDSAT.items() if a <= year <= b]


def window(source: str, year: int, widen_months: int) -> tuple[str, str]:
    """Search window of one survey year: June-September, widened by whole months on both sides, never leaving the
    year and never crossing the 2017-06-23 cutoff."""
    first, last = 6 - widen_months, 9 + widen_months
    start = datetime.date(year, max(first, 1), 1)
    end = datetime.date(year, min(last, 12), calendar.monthrange(year, min(last, 12))[1]) + datetime.timedelta(days=1)
    cutoff = datetime.date.fromisoformat(CUTOFF_DATE)
    if source == "s2":
        start = max(start, cutoff)
    else:
        end = min(end, cutoff)
    return start.isoformat(), end.isoformat()


def candidate_scenes(source, region, year, exclude: set, args) -> list[dict]:
    """Untried scenes of this exact year, best first: full footprint coverage, then least cloud."""
    ee = earth_engine()
    found, seen = [], set(exclude)
    for widen in (0, args.widen_months):
        for collection in collections_for(source, year):
            start, end = window(source, year, widen)
            if start >= end:
                continue
            cloud_field = "CLOUDY_PIXEL_PERCENTAGE" if collection == S2 else "CLOUD_COVER"
            col = (ee.ImageCollection(collection).filterBounds(region).filterDate(start, end)
                   .filter(ee.Filter.gte(cloud_field, 0)).filter(ee.Filter.lt(cloud_field, args.max_scene_cloud))
                   .sort(cloud_field).limit(args.candidates_per_collection))

            def describe(raw, collection=collection, cloud_field=cloud_field):
                raw = ee.Image(raw)
                valid = (raw.select("B4").mask() if collection == S2
                         else render_rgb(ee, raw, collection).mask().reduce(ee.Reducer.min()))
                coverage = valid.unmask(0, False).reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=region, scale=30, maxPixels=1_000_000).values().get(0)
                return ee.Feature(None, {"id": raw.get("system:index"), "cloud": raw.get(cloud_field),
                                         "date": ee.Date(raw.get("system:time_start")).format("YYYY-MM-dd"),
                                         "coverage": coverage})

            feats = with_retry(col.map(describe).getInfo)["features"]
            for f in feats:
                p = f["properties"]
                key = (collection, p["id"])
                if key in seen or not p.get("coverage") or p["coverage"] < 0.05:
                    continue
                after_cutoff = p["date"] >= CUTOFF_DATE       # Sentinel-2 starts at the cutoff, Landsat ends before it
                if not (start <= p["date"] < end) or after_cutoff != (source == "s2") or int(p["date"][:4]) != year:
                    continue
                seen.add(key)
                found.append({"collection": collection, "id": p["id"], "date": p["date"], "cloud": p["cloud"],
                              "coverage": p["coverage"], "window": f"{start}/{end}"})
        if sum(c["coverage"] >= args.min_coverage for c in found) >= args.max_attempts:
            break
    found.sort(key=lambda c: (c["coverage"] < args.min_coverage, c["cloud"]))
    return found[:args.max_attempts]


def download_scene(source: str, cand: dict, region, lat, lon) -> bytes:
    ee = earth_engine()
    img = ee.Image(f"{cand['collection']}/{cand['id']}")
    if source == "s2":
        vis = img.clip(region).visualize(min=0, max=3000, bands=S2_BANDS)
    else:
        vis = render_rgb(ee, img, cand["collection"]).clip(region).visualize(min=0.0, max=0.3)
    url = with_retry(lambda: vis.getThumbURL({"region": region, "dimensions": IMAGE_SIZE_PX, "format": "png"}))

    def get():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        return r.content
    return with_retry(get)


# ---------------------------------------------------------------------------------------------------------------
# Files: registry row, site.json, PNG replacement
# ---------------------------------------------------------------------------------------------------------------
_locks, _locks_guard = {}, threading.Lock()


def folder_lock(folder: Path):
    with _locks_guard:
        return _locks.setdefault(str(folder), threading.RLock())


def atomic_write(path: Path, data):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=path.suffix)
    try:
        with os.fdopen(fd, "wb" if isinstance(data, bytes) else "w") as out:
            out.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def replace_image(source: str, item: dict, cand: dict, png: bytes) -> str:
    """Write the new PNG, point images.csv and site.json at it, then delete the old PNG. Returns the new file name."""
    cfg = SOURCES[source]
    folder, year, gfe = item["folder"], item["year"], item["gfe_id"]
    new_name = f"{cfg['prefix']}_{gfe}_{year}_{cand['date']}.png"
    now = pd.Timestamp.now("UTC").isoformat(timespec="seconds")
    family = cand["collection"].split("/")[1] if source == "landsat" else None
    bands = "/".join(S2_BANDS if source == "s2" else LANDSAT[cand["collection"]][2])
    with folder_lock(folder):
        atomic_write(folder / new_name, png)
        reg = pd.read_csv(folder / cfg["registry_csv"])
        row = (reg.gfe_id == gfe) & (reg[cfg["year_col"]] == year)
        new = {"file": new_name, "image_path": str(Path(item["image_path"]).parent / new_name),
               "scene_id": cand["id"], "scene_date": cand["date"], "cloud_pct": cand["cloud"],
               "date_window": cand["window"], "collection": cand["collection"], "bands": bands, "downloaded_at": now}
        if family:
            new["sensor_family"] = family
        for key, value in new.items():
            if key in reg.columns:
                reg.loc[row, key] = value
        atomic_write(folder / cfg["registry_csv"], reg.to_csv(index=False))
        site = json.loads((folder / cfg["site_json"]).read_text())
        state = site.get("years", {}).get(str(year))
        if state is not None:
            state.update(status="downloaded", error=None, scene_id=cand["id"], scene_date=cand["date"],
                         cloud_pct=cand["cloud"], **({"sensor_family": family} if family else {}))
            site["updated_at"] = now
            atomic_write(folder / cfg["site_json"], json.dumps(site, indent=2, allow_nan=False))
        old = folder / item["file"]
        if item["file"] != new_name and old.is_file():
            old.unlink()
    return new_name


# ---------------------------------------------------------------------------------------------------------------
# Log (resume state)
# ---------------------------------------------------------------------------------------------------------------
_log_lock = threading.Lock()


def append_log(rec: dict):
    with _log_lock, LOG.open("a") as out:
        out.write(json.dumps(rec, allow_nan=False, default=str) + "\n")


def load_log() -> list[dict]:
    recs = []
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                continue          # truncated last line after a kill
    return recs


def log_state(recs: list[dict]):
    """latest record per image_path, and every scene already tried per (source, gfe_id, year)."""
    latest, tried = {}, {}
    for r in recs:
        latest[(r["source"], r["image_path"])] = r
        t = tried.setdefault((r["source"], r["gfe_id"], r["year"]), set())
        t.add((r.get("collection"), r.get("scene_id")))
        for a in r.get("attempts", []):
            t.add((a["collection"], a["scene_id"]))
    return latest, tried


# ---------------------------------------------------------------------------------------------------------------
# One image: check, then repair
# ---------------------------------------------------------------------------------------------------------------
def process(item: dict, args, tried: dict, cached: dict | None) -> dict:
    source, year = item["source"], item["year"]
    session = requests.Session()
    path = ROOT / item["image_path"]
    rec = {"source": source, "gfe_id": item["gfe_id"], "year": year, "image_path": item["image_path"],
           "file": item["file"], "collection": item["collection"], "scene_id": item["scene_id"],
           "scene_date": item["scene_date"], "model": args.model,
           "checked_at": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "attempts": [], "action": "none"}
    if cached and cached.get("verdict") == "fail" and cached.get("action") == "check_only":
        px, llm = cached["px"], cached["llm"]     # reuse the measurements, apply the current thresholds
        verdict = {"px": px, "llm": llm, **judge(px, llm, args.max_missing_frac, args.max_cloud_frac)}
    else:
        verdict = check_bytes(session, args.model, path.read_bytes(), args)
    rec.update(verdict=("pass" if verdict["passed"] else "fail"), **verdict)
    if verdict["passed"]:
        return rec
    if args.check_only:
        rec["action"] = "check_only"
        return rec

    folder = item["folder"]
    region = earth_engine().Geometry.Point([item["lon"], item["lat"]]).buffer(BUFFER_M).bounds()
    seen = set(tried.get((source, item["gfe_id"], year), set())) | {(item["collection"], item["scene_id"])}
    best = {"score": verdict["score"], "cand": None, "png": None}

    # (a) damaged download: fetch the same scene again
    if "bad_download" in verdict["reasons"]:
        same = {"collection": item["collection"], "id": item["scene_id"], "date": item["scene_date"],
                "cloud": item["cloud_pct"], "window": item["date_window"], "coverage": 1.0}
        for _ in range(args.redownload_tries):
            png = download_scene(source, same, region, item["lat"], item["lon"])
            res = check_bytes(session, args.model, png, args)
            rec["attempts"].append({"collection": same["collection"], "scene_id": same["id"], "date": same["date"],
                                    "kind": "same_scene", "passed": res["passed"], "reasons": res["reasons"],
                                    "score": res["score"]})
            if res["passed"] or res["score"] > best["score"]:
                best = {"score": res["score"], "cand": same, "png": png, "res": res}
            if res["passed"]:
                break

    # (b) clouds / missing data / still bad: shift to other scenes of the same year
    if best["cand"] is None or not best["res"]["passed"]:
        cands = candidate_scenes(source, region, year, seen, args)
        if not cands and best["cand"] is None:
            rec["action"] = "no_candidates"
            return rec
        for cand in cands:
            png = download_scene(source, cand, region, item["lat"], item["lon"])
            res = check_bytes(session, args.model, png, args)
            rec["attempts"].append({"collection": cand["collection"], "scene_id": cand["id"], "date": cand["date"],
                                    "cloud": cand["cloud"], "coverage": cand["coverage"], "kind": "shifted",
                                    "passed": res["passed"], "reasons": res["reasons"], "score": res["score"]})
            if res["passed"] or res["score"] > best["score"]:
                best = {"score": res["score"], "cand": cand, "png": png, "res": res}
            if res["passed"]:
                break

    accept = best["cand"] is not None and (best["res"]["passed"] or best["score"] >= verdict["score"] + args.min_improvement)
    if not accept:
        rec["action"] = "kept_original"
        return rec
    rec["new_file"] = replace_image(source, item, best["cand"], best["png"])
    rec["action"] = "replaced" if best["res"]["passed"] else "replaced_best_effort"
    # the accepted image gets its own verdict so it is not checked again on the next run
    append_log({"source": source, "gfe_id": item["gfe_id"], "year": year,
                "image_path": str(Path(item["image_path"]).parent / rec["new_file"]), "file": rec["new_file"],
                "collection": best["cand"]["collection"], "scene_id": best["cand"]["id"],
                "scene_date": best["cand"]["date"], "model": args.model, "checked_at": rec["checked_at"],
                "attempts": [], "action": "accepted_replacement",
                "verdict": "pass" if best["res"]["passed"] else "fail", **{k: best["res"][k] for k in
                                                                         ("px", "llm", "passed", "reasons", "score", "cloud_total")}})
    return rec


# ---------------------------------------------------------------------------------------------------------------
# Indices and clean tables
# ---------------------------------------------------------------------------------------------------------------
def write_both(df: pd.DataFrame, pq: Path):
    df.to_parquet(pq, index=False)
    df.to_csv(pq.with_suffix(".csv"), index=False)


def refresh_source(source: str):
    """Rebuild the global registry from the folders' images.csv and refresh the image fields of the metadata index."""
    cfg = SOURCES[source]
    reg_pq, meta_pq = CLEAN / f"{cfg['registry']}.parquet", CLEAN / f"{cfg['metadata']}.parquet"
    old = pd.read_parquet(reg_pq)
    frames = []
    for csv in sorted((ROOT / cfg["root"]).glob("*/" + cfg["registry_csv"])):
        reg = pd.read_csv(csv)
        frames.append(reg[[(csv.parent / f).is_file() for f in reg.file.astype(str)]])
    reg = pd.concat(frames, ignore_index=True).reindex(columns=old.columns)
    reg = reg.astype({c: old[c].dtype for c in old.columns if str(old[c].dtype) in ("int64", "float64")},
                     errors="ignore")
    reg = reg.sort_values(["gfe_id", cfg["year_col"]]).reset_index(drop=True)
    write_both(reg, reg_pq)
    meta = pd.read_parquet(meta_pq)
    columns = list(meta.columns)
    keyed = reg.rename(columns={cfg["year_col"]: "analysis_yr"}).set_index(["gfe_id", "analysis_yr"])
    meta = meta.set_index(["gfe_id", "analysis_yr"])
    cols = [c for c in ("image_path", "scene_id", "scene_date", "cloud_pct", "sensor_family") if c in meta.columns]
    idx = meta.index.intersection(keyed.index)
    for c in cols:
        meta[c] = meta[c].astype(object)
        meta.loc[idx, c] = keyed.loc[idx, c].astype(object)
    write_both(meta.reset_index()[columns], meta_pq)


def sync_clean_tables(source: str):
    if source == "s2":
        from sync_river_image_metadata import sync_image_metadata
        sync_image_metadata(CLEAN)
        return
    reg = pd.read_parquet(CLEAN / "images_registry_pre_s2.parquet")
    paths = (reg[["gfe_id", "matched_year", "image_path"]]
             .rename(columns={"matched_year": "analysis_yr", "image_path": "hist_image_path"})
             .astype({"gfe_id": "int64", "analysis_yr": "Int64"}))
    for name in ("salmon_clean", "salmon_clean_wide"):
        pq = CLEAN / f"{name}.parquet"
        frame = pd.read_parquet(pq).drop(columns=["hist_image_path"], errors="ignore")
        write_both(frame.merge(paths, on=["gfe_id", "analysis_yr"], how="left", validate="many_to_one"), pq)
    pq = CLEAN / "rivers.parquet"
    rivers = pd.read_parquet(pq).drop(columns=["hist_image_count"], errors="ignore")
    counts = paths.groupby("gfe_id").size().rename("hist_image_count")
    rivers = rivers.merge(counts, on="gfe_id", how="left")
    rivers["hist_image_count"] = rivers.hist_image_count.fillna(0).astype("int64")
    write_both(rivers, pq)


def write_quality_table():
    latest, _ = log_state(load_log())
    rows = []
    for r in latest.values():
        llm = r.get("llm") or {}
        rows.append({"source": r["source"], "gfe_id": r["gfe_id"], "year": r["year"], "image_path": r["image_path"],
                     "scene_id": r.get("scene_id"), "scene_date": r.get("scene_date"), "verdict": r["verdict"],
                     "action": r["action"], "reasons": ";".join(r.get("reasons", [])), "score": r.get("score"),
                     "missing_frac": (r.get("px") or {}).get("missing_frac"), "cloud_total": r.get("cloud_total"),
                     "llm_quality": llm.get("image_quality"), "llm_complete": llm.get("complete"),
                     "llm_summary": llm.get("summary"), "n_attempts": len(r.get("attempts", [])),
                     "model": r.get("model"), "checked_at": r.get("checked_at")})
    df = pd.DataFrame(rows).sort_values(["source", "gfe_id", "year"]).reset_index(drop=True)
    write_both(df, CLEAN / "image_quality.parquet")
    return df


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------
def load_items(args) -> list[dict]:
    items = []
    for source in (["landsat", "s2"] if args.source == "both" else [args.source]):
        cfg = SOURCES[source]
        reg = pd.read_parquet(CLEAN / f"{cfg['registry']}.parquet")
        sites = {int(s["gfe_id"]): s for s in (json.loads(p.read_text()) for p in (ROOT / cfg["root"]).glob("*/" + cfg["site_json"]))}
        for r in reg.itertuples(index=False):
            year = int(getattr(r, cfg["year_col"]))
            if args.years and not args.years[0] <= year <= args.years[1]:
                continue
            if args.collection and args.collection not in str(r.collection):
                continue
            if args.gfe_ids and int(r.gfe_id) not in args.gfe_ids:
                continue
            path = ROOT / r.image_path
            if not path.is_file():
                continue
            site = sites[int(r.gfe_id)]
            items.append({"source": source, "gfe_id": int(r.gfe_id), "year": year, "image_path": str(r.image_path),
                          "file": r.file, "folder": path.parent, "collection": r.collection, "scene_id": r.scene_id,
                          "scene_date": r.scene_date, "cloud_pct": r.cloud_pct, "date_window": r.date_window,
                          "lat": site["lat"], "lon": site["lon"]})
    items.sort(key=lambda i: (i["source"], i["gfe_id"], i["year"]))
    return items


def parse_years(text):
    a, _, b = text.partition("-")
    return (int(a), int(b or a))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["landsat", "s2", "both"], default="both")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--check-only", action="store_true", help="check and log, never download or replace")
    ap.add_argument("--sync-only", action="store_true", help="only rebuild registries, metadata and clean tables")
    ap.add_argument("--no-sync", action="store_true", help="do not rebuild indices / clean tables at the end")
    ap.add_argument("--limit", type=int, help="process at most N images")
    ap.add_argument("--shuffle", action="store_true", help="random order (use with --limit to sample)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--years", type=parse_years, help="only survey years A-B, e.g. 2003-2012")
    ap.add_argument("--collection", help="only collections containing this text, e.g. LE07")
    ap.add_argument("--gfe-ids", type=lambda s: {int(x) for x in s.split(",")})
    ap.add_argument("--recheck", action="store_true", help="check images again even if already judged")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-cloud-frac", type=float, default=0.10, help="cloud + shadow share that still passes")
    ap.add_argument("--max-missing-frac", type=float, default=0.10,
                    help="black/transparent share that still passes (rotated scene edges are ~2-8%%; stripes are 15%%+)")
    ap.add_argument("--max-attempts", type=int, default=6, help="other scenes to try per image")
    ap.add_argument("--redownload-tries", type=int, default=2, help="re-fetches of the same scene after a bad download")
    ap.add_argument("--widen-months", type=int, default=1, help="extend June-September by this many months each side")
    ap.add_argument("--max-scene-cloud", type=float, default=30.0, help="scene-level cloud %% allowed for candidates")
    ap.add_argument("--candidates-per-collection", type=int, default=10)
    ap.add_argument("--min-coverage", type=float, default=0.95, help="footprint coverage ranked first")
    ap.add_argument("--min-improvement", type=float, default=0.10, help="score gain needed to replace with a non-passing scene")
    args = ap.parse_args()
    sources = ["landsat", "s2"] if args.source == "both" else [args.source]

    if not args.sync_only:
        try:
            tags = {m["name"] for m in requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()["models"]}
        except Exception as e:
            print(f"Ollama is not reachable at {OLLAMA_URL}: {e}")
            return 1
        if args.model not in tags:
            print(f"Model {args.model!r} not installed (have: {sorted(tags)})")
            return 1
        latest, tried = log_state(load_log())
        items = load_items(args)

        def pending(i):
            r = latest.get((i["source"], i["image_path"]))
            if r is None or args.recheck:
                return True
            return r["action"] == "check_only" and not args.check_only    # judged earlier, repair now
        todo = [i for i in items if pending(i)]
        if args.shuffle:
            random.Random(args.seed).shuffle(todo)
        todo = todo[:args.limit] if args.limit else todo
        print(f"{len(items):,} images in scope, {len(todo):,} to process "
              f"({'check only' if args.check_only else 'check + repair'}, model {args.model})")

        counts, t0, done, model_failures = {}, time.time(), 0, 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process, i, args, tried, latest.get((i["source"], i["image_path"]))): i for i in todo}
            try:
                for fut in as_completed(futures):
                    i = futures[fut]
                    try:
                        rec = fut.result()
                    except RuntimeError as e:        # model failed: never judge the image, stop if it keeps failing
                        model_failures += 1
                        counts["model_error"] = counts.get("model_error", 0) + 1
                        print(f"model error {i['source']} {i['gfe_id']} {i['year']}: {e}")
                        if model_failures >= 5:
                            print("stopping: the model failed 5 times in a row")
                            for f in futures:
                                f.cancel()
                            break
                        continue
                    except Exception as e:           # one image failing must not stop the run
                        print(f"error {i['source']} {i['gfe_id']} {i['year']}: {type(e).__name__}: {str(e)[:150]}")
                        counts["error"] = counts.get("error", 0) + 1
                        continue
                    model_failures = 0
                    append_log(rec)
                    key = rec["verdict"] if rec["action"] in ("none", "check_only") else rec["action"]
                    counts[key] = counts.get(key, 0) + 1
                    done += 1
                    if rec["verdict"] == "fail":
                        print(f"  {i['source']} {i['gfe_id']} {i['year']} {i['file']}: {','.join(rec['reasons'])} "
                              f"-> {rec['action']}{' ' + rec['new_file'] if rec.get('new_file') else ''}")
                    if done % 25 == 0 or done == len(todo):
                        rate = done / max(time.time() - t0, 1e-9)
                        print(f"[{done}/{len(todo)}] {rate * 60:.1f} img/min, eta {(len(todo) - done) / rate / 60:.0f} min  {counts}")
            except KeyboardInterrupt:
                print("\nInterrupted; finishing running images...")
                for f in futures:
                    f.cancel()
                pool.shutdown(wait=True, cancel_futures=True)
        print(f"\nDone: {counts}")

    if not args.check_only and not args.no_sync:
        for source in sources:
            refresh_source(source)
            sync_clean_tables(source)
        print("Indices and clean tables rebuilt.")
    table = write_quality_table()
    print(f"Quality table: {len(table):,} images -> cleandata/image_quality.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
