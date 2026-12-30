"""Writes data_manifest.json: name, size and SHA-256 of the local data files the reports were built from.
The data itself is not in the repository; the manifest lets a report be matched to the exact files behind it."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PATTERNS = ["cleandata/*.parquet", "cleandata/*.csv", "data/vegetation-new/*.parquet", "vegetationtraining/*.parquet",
            "vegetationtraining/salmon_sites/*.parquet", "vegetationtraining/runs/*/hindcast/*.parquet",
            "reports/llm_disturbance_pilot/*.parquet", "reports/llm_bear_pilot/*.parquet", "reports/*/panel.parquet"]
files = sorted({p for pat in PATTERNS for p in ROOT.glob(pat) if p.is_file()})
out = {}
for p in files:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    out[str(p.relative_to(ROOT))] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}
(ROOT / "data_manifest.json").write_text(json.dumps(out, indent=1))
print(len(out), "files,", round(sum(v["bytes"] for v in out.values()) / 1e9, 2), "GB hashed")
