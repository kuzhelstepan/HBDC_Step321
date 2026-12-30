"""Builds reports/poster_experiment4_kit.zip and reports/poster_hindcast_kit.zip: self-contained folders (tikzposter tex, style/bigdata-poster.sty, figures incl. the
BC map, README, Windows build script) that compile with `tectonic -X compile <poster>.tex`. Each kit is test-built from a clean extraction."""
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REP, SRC = ROOT / "reports", ROOT / "reports" / "poster_kit_src"
KITS = {
    "experiment4": dict(tex="poster_experiment4_a1.tex", figs=["poster_exp4_geometry.png", "poster_exp4_data.png", "poster_hind_skill.png"],
                        title="Experiment 4 poster: Does salmon spawning green the riverbank?",
                        structure="Left (28%):    Introduction / Data at a glance / Methodology / Project context\n"
                                  "Centre (44%):  Analytical pipeline / Sampling points / The analysis sample / Results / Rebuilding the past\n"
                                  "Right (28%):   Key Findings / Interpretation & Limits / Robustness Checks / Conclusion / LLM image screening: validation / References"),
    "hindcast": dict(tex="poster_hindcast_a1.tex", figs=["poster_hind_skill.png", "poster_hind_site_backtest.png", "poster_hind_ablation.png"],
                     title="Hindcast poster: Does vegetation depend on salmon?",
                     structure="Left (28%):    Introduction / Data at a glance / Methodology / Project context\n"
                               "Centre (44%):  Results (crimson, primary) / Rebuilding the past / At the salmon sites (navy, supplementary)\n"
                               "Right (28%):   Key Findings / Did it help? (navy) / Conclusion / LLM image screening: validation / References"),
}

for key, k in KITS.items():
    build = Path(tempfile.mkdtemp())
    d = build / f"poster_{key}_kit"
    (d / "figures").mkdir(parents=True)
    (d / "style").mkdir()
    (d / "inc").mkdir()
    shutil.copy(REP / k["tex"], d / k["tex"])
    shutil.copy(REP / "style" / "bigdata-poster.sty", d / "style" / "bigdata-poster.sty")
    shutil.copy(REP / "style" / "bigdata-project.sty", d / "style" / "bigdata-project.sty")
    shutil.copy(REP / "inc" / "llm_validation_poster.tex", d / "inc" / "llm_validation_poster.tex")
    for f in k["figs"] + ["poster_bc_map.pdf"]:
        shutil.copy(REP / "figures" / f, d / "figures" / f)
    (d / "build_poster.bat").write_bytes(f"@echo off\r\ntectonic -X compile {k['tex']}\r\npause\r\n".encode())
    txt = (SRC / "README_template.txt").read_text()
    for a, b in {"@TITLE@": k["title"], "@RULE@": "=" * len(k["title"]), "@TEX@": k["tex"], "@PDF@": k["tex"].replace(".tex", ".pdf"),
                 "@FIGLIST@": "\n".join(f"                       {f}" for f in k["figs"]), "@STRUCTURE@": "  " + k["structure"].replace("\n", "\n  ")}.items():
        txt = txt.replace(a, b)
    (d / "README.txt").write_bytes(txt.replace("\n", "\r\n").encode("utf-8"))
    zpath = REP / f"poster_{key}_kit.zip"
    zpath.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.rglob("*")):
            z.write(p, p.relative_to(build))
    test = Path(tempfile.mkdtemp())
    zipfile.ZipFile(zpath).extractall(test)
    r = subprocess.run(["tectonic", "-X", "compile", k["tex"]], cwd=test / d.name, capture_output=True, text=True)
    pdf = test / d.name / k["tex"].replace(".tex", ".pdf")
    pages = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout if pdf.exists() else ""
    print(zpath.name, f"{zpath.stat().st_size / 1e3:.0f} KB", "build rc", r.returncode, [l.strip() for l in pages.splitlines() if l.startswith(("Pages", "Page size"))])
    shutil.rmtree(build), shutil.rmtree(test)
