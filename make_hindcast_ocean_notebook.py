"""Builds ocean_entry_experiment_hindcast.ipynb (Experiments 3 and 3b on a selectable vegetation panel) from the original notebook.

Run the result with environment variables:
  HIND_PANEL=official  (default) 2002-2024, official summaries, original outputs folder; identical to the original notebook
  HIND_PANEL=extended  1984-2024, official 2002-2024 + modeled 1984-2001, extended climate
  EXP_OUT=<dir>        output folder (default: original folder for official, reports/ocean_entry_experiment_hindcast for extended)
The original notebook and its outputs are never modified. Every substitution below must match exactly once.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC, DST = ROOT / "ocean_entry_experiment.ipynb", ROOT / "ocean_entry_experiment_hindcast.ipynb"

# (cell index, old text, new text)
CODE_SUBS = [
    # cell 2: paths, years and output folder follow the panel
    (2, 'import warnings\nfrom pathlib import Path\n', 'import os\nimport warnings\nfrom pathlib import Path\n'),
    (2, 'CLEAN, VEG, OUT = ROOT / "cleandata", ROOT / "data" / "vegetation-new", ROOT / "reports" / "ocean_entry_experiment"\n',
     'CLEAN, VEG = ROOT / "cleandata", ROOT / "data" / "vegetation-new"\n'
     'PANEL = os.environ.get("HIND_PANEL", "official")\n'
     'assert PANEL in ("official", "extended"), PANEL\n'
     'if PANEL == "official":\n'
     '    VEG_FILE, CLIM_FILE = VEG / "vri_site_summary_all_years.parquet", CLEAN / "climate_features_all.parquet"\n'
     '    OUT = Path(os.environ.get("EXP_OUT", ROOT / "reports" / "ocean_entry_experiment"))\n'
     'else:\n'
     '    VARIANT = os.environ.get("HIND_VARIANT", "extended")\n'
     '    assert VARIANT in ("extended", "carried"), VARIANT\n'
     '    VEG_FILE = ROOT / "vegetationtraining" / "runs" / "salmon_sites_v1" / "sites" / f"vri_site_summary_{VARIANT}_1984_2024.parquet"\n'
     '    CLIM_FILE = CLEAN / "climate_features_1984_2024.parquet"\n'
     '    OUT = Path(os.environ.get("EXP_OUT", ROOT / "reports" / "ocean_entry_experiment_hindcast"))\n'),
    (2, 'Y_FIRST, Y_LAST = 2002, 2024\n', 'Y_FIRST, Y_LAST = (2002, 2024) if PANEL == "official" else (1984, 2024)\nprint(f"panel: {PANEL}, vegetation years {Y_FIRST}-{Y_LAST}, output {OUT}")\n'),
    # cell 8: vegetation outcomes from the panel file
    (8, 'v = pd.read_parquet(VEG / "vri_site_summary_all_years.parquet")\n', 'v = pd.read_parquet(VEG_FILE)\n'),
    # cell 10: climate normals over the same years as the vegetation panel
    (10, 'clim = pd.read_parquet(CLEAN / "climate_features_all.parquet")\n', 'clim = pd.read_parquet(CLIM_FILE)\n'),
    # cell 20: exposure that precedes every vegetation year
    (20, 'd = sites.drop(columns=["n_surveyed", "presence_share", "mean_log_esc", "cls"]).join(presence(1950, 2001))\n'
         'variants["pre-2002 exposure"] = run_all(comparison_frame(d))\n',
     'd = sites.drop(columns=["n_surveyed", "presence_share", "mean_log_esc", "cls"]).join(presence(1950, Y_FIRST - 1))\n'
     'variants[f"pre-{Y_FIRST} exposure"] = run_all(comparison_frame(d))\n'),
]

MD_SUBS = [
    (0, "averaged over 2002-2024 (levels) and the change from 2002-04 to 2022-24.",
        "averaged over the panel years (levels; 2002-2024 official, 1984-2024 extended) and the change from the first three panel years to 2022-24."),
    (0, "Robustness: exposure measured before 2002 only,", "Robustness: exposure measured before the first panel year only,"),
    (7, "Levels are means over 2002-2024. Changes are the mean of 2022-24 minus the mean of 2002-04;",
        "Levels are means over the panel years (2002-2024 official, 1984-2024 extended). Changes are the mean of 2022-24 minus the mean of the first three panel years (2002-04 or 1984-86);"),
    (9, "elevation, 2002-2024 climate normals", "elevation, climate normals over the panel years"),
    (19, "* **Pre-2002 exposure**: classes from survey years 1950-2001 only, so exposure precedes every vegetation year.",
         "* **Pre-panel exposure** (pre-2002 official, pre-1984 extended): classes from survey years before the first vegetation year only, so exposure precedes every vegetation year."),
    (29, "(pre-2002 exposure, continuous exposure,", "(pre-panel exposure, continuous exposure,"),
]

NOTE = """## Panel selection and caveats (hindcast version)

Set `HIND_PANEL=official` (2002-2024, identical to the original notebook) or `extended` (1984-2024). In the extended panel the vegetation values for **1984-2001 are modeled**
(Landsat-based hindcast anchored on the 2002 VRI, see the hindcast report) and the official VRI summaries are used for 2002-2024. In the modeled years species composition and
site index are carried over from 2002, so they do not vary there; level outcomes for those variables are therefore dominated by the observed years. Change outcomes compare
the mean of 2022-24 with the mean of 1984-86, i.e. modeled values against observed values. Salmon exposure uses survey years 1950-2024 as in the original; the pre-panel
robustness variant uses only years before the first vegetation year (1950-2001 official, 1950-1983 extended).
"""


def src(c):
    return "".join(c["source"])


def set_src(c, text):
    c["source"] = text.splitlines(keepends=True)


def main():
    nb = json.loads(SRC.read_text())
    cells = nb["cells"]
    for subs, kind in ((CODE_SUBS, "code"), (MD_SUBS, "markdown")):
        for idx, old, new in subs:
            c = cells[idx]
            assert c["cell_type"] == kind, (idx, c["cell_type"])
            text = src(c)
            assert text.count(old) == 1, f"cell {idx}: expected exactly one match for {old[:60]!r}, found {text.count(old)}"
            set_src(c, text.replace(old, new))
    note = {"cell_type": "markdown", "metadata": {}, "source": NOTE.splitlines(keepends=True)}
    cells.insert(1, note)
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {DST} ({len(cells)} cells, {len(CODE_SUBS)} code + {len(MD_SUBS)} markdown substitutions)")


if __name__ == "__main__":
    main()
