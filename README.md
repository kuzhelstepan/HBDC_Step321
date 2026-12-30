# BC Coastal Rainforest × Salmon — Data Pipeline

Data stage for the project *"Predictive Modeling of BC Coastal Rainforest Carbon Sink
Degradation Driven by Decreasing Wild Salmon Biomass Inputs"* (2026–27 High School Big Data Challenge).
The question: does salmon spawner abundance influence the vegetation along river banks?

The pipeline turns the raw DFO **NuSEDS** salmon escapement database into analysis-ready tables,
builds a per-river database of **1 km × 1 km Sentinel-2 tiles**, labels each tile with a local vision
model, and extracts a **yearly riparian NDVI/EVI vegetation outcome (2017–2025)** from Earth Engine.
**No salmon–vegetation model has been fitted yet** — see section 12 for what is done and what is open.

```
raw NuSEDS xlsx/csv ─▶ datapreparation.ipynb ─▶ cleandata/*.parquet ─┬▶ download_river_images.ipynb ─▶ riverdatabase/<river>/ (PNG tiles)
                                                                      │       └▶ analyze_images_ollama.py ─▶ llm_* label columns
                                                                      └▶ vegetation_outcome_earthengine.ipynb ─▶ cleandata/vegetation_outcome.parquet
                                              enriched_data_examples.ipynb, clustering_analysis.ipynb  = worked examples / analysis on the above
```

---

## 1. Repository layout

| Path | What it is |
|---|---|
| `data/` | **Raw inputs** (DFO open-data download, not modified). |
| `cleandata/` | **Outputs** of the pipeline: clean tables, river registry, image index, image labels, vegetation outcome (Parquet + CSV). |
| `riverdatabase/` | **Per-river image database**: one folder per river with metadata, image registry and PNG tiles. |
| `datapreparation.ipynb` | Notebook 1 — cleans NuSEDS and writes `cleandata/`. |
| `download_river_images.ipynb` | Notebook 2 — downloads Sentinel-2 tiles from Google Earth Engine into `riverdatabase/`. |
| `analyze_images_ollama.py` | Labels every tile with a local Ollama vision model; adds `llm_*` columns to `cleandata/`. |
| `vegetation_outcome_earthengine.ipynb` | Notebook 3 — yearly riparian-strip NDVI/EVI, 2017–2025, from Earth Engine → `cleandata/vegetation_outcome.*`. |
| `enriched_data_examples.ipynb` | Worked examples of the enriched tables, with checks of the labels and a salmon + vegetation panel preview. Read-only. |
| `clustering_analysis.ipynb` | Clusters rivers into salmon regimes and vegetation anomaly patterns and tests how they relate; writes `cleandata/site_clusters.parquet`. |
| `clustering_visualization.ipynb` | Graphical tour of the clustering results (11 figures, saved to `reports/figures/`): maps, regime profiles, site heatmap, silhouette, EVI by regime, time series, area mix, representative tiles. Reads the saved labels; does not re-cluster. |
| `ollama_agent.py` | Read-only tool-using analyst agent on the local Ollama model; reports go to `reports/agent/` (unverified drafts). |
| `create_interactive_map.py` | Builds a standalone, zoomable HTML map of the registered river images (`interactive_map.html`). |
| `codemie-summary.txt` | Project status review and the list of recommended next steps. |
| `earth-engine-key.json` | Earth Engine **service-account private key**. Git-ignored; never share or commit it (see section 12). |
| `requirements.in` / `requirements.txt` | Top-level / fully pinned Python dependencies. |
| `.venv/` | Local Python 3.14 virtual environment (git-ignored). |
| `.vscode/settings.json` | Points VS Code at `.venv` as the default interpreter. |
| `bc_coastal_rainforest_salmon_carbon_(1).ipynb.txt` | Earlier Colab/Databricks prototype of the full modelling workflow, with its results (reference only; not reconciled with the pipeline, see section 12). |
| `salmon_forest_pipeline_infographic.*`, `finalmap.png` | Project infographic (draw.io + PNG) and a map of the sites. |

---

## 2. Environment

```bash
python3.14 -m venv .venv            # pandas has no wheels for Python 3.15 yet
source .venv/bin/activate
pip install -r requirements.txt
```

A Jupyter kernel named **`Python (bigdataproject .venv)`** is registered for the venv and all
notebooks are already set to use it. If VS Code shows another kernel, choose
*Select Kernel → Python Environments → .venv*.

Key packages: `pandas 3.1`, `numpy`, `pyarrow`, `openpyxl`, `matplotlib`, `pillow`, `requests`,
`earthengine-api`, `geemap`, `ipykernel`, `nbconvert`.

`scikit-learn` and `scipy` are installed (clustering notebook). **Not installed yet** (needed for the panel model): `statsmodels`, `linearmodels`.

**Earth Engine** is accessed with a service account (`earth-engine-runner@yolo-dataset-ipeline.iam.gserviceaccount.com`)
whose key is `earth-engine-key.json` in the project root; Earth Engine project `yolo-dataset-ipeline`.

**Local LLM** — `analyze_images_ollama.py` and `ollama_agent.py` talk to an Ollama server on
`localhost:11434` with the vision-capable model `gemma4:26b` (`ollama pull gemma4:26b`). On this machine
the MLX runner does not support schema-constrained (`format`) output, so the prompt asks for JSON and the
reply is validated in code. Long runs need the Mac kept awake (e.g. `caffeinate -i -s -w <pid>`): when it
idles into sleep the job only advances during short maintenance wakes.

---

## 3. Raw data (`data/`)

Source: Fisheries and Oceans Canada (DFO) — *NuSEDS (New Salmon Escapement Database System)*,
Open Government Portal, June 2026 release.

| File | Used | Content |
|---|---|---|
| `All Areas NuSEDS_20260601.xlsx` | ✅ | 421,001 rows, 1920–2025. One row per stream × species × population × year with spawner counts. |
| `Conservation Unit Census Sites_20250528.csv` | ✅ | 7,149 rows. Latitude/longitude (`Y_LAT`, `X_LONGT`) of each census site (`GFE_ID`), plus conservation-unit attributes. |
| `Data_Dictionary_NuSEDS_EN.csv`, `Census Sites_SEN_Definitions.csv` | ref | Column definitions. |
| `Fraser and BC Interior…`, `Johnstone Strait…`, `North and Central Coast…` xlsx | – | Regional subsets of the "All Areas" file (redundant). |
| `SEN Join CU Data_20251103.zip`, PDFs, RTF | ref | Background documentation and area maps. |

Columns read from NuSEDS: `AREA`, `WATERBODY`, `ANALYSIS_YR`, `SPECIES`, `GFE_ID`, `ADULT_PRESENCE`,
`NATURAL_ADULT_SPAWNERS`, `NATURAL_JACK_SPAWNERS`, `NATURAL_SPAWNERS_TOTAL`, `TOTAL_RETURN_TO_RIVER`.

**Raw data quality issues found**

* 262,155 rows (62 %) have *all four* count fields empty.
* `AREA` is a mix of integers and strings (`7`, `4B`, `29D`); one value missing.
* 312 exact duplicate rows; 1,625 duplicate `GFE_ID × SPECIES × ANALYSIS_YR` keys (several
  populations / run-timings reported for the same site-year).
* 25,988 rows where `NATURAL_SPAWNERS_TOTAL < NATURAL_ADULT_SPAWNERS + NATURAL_JACK_SPAWNERS`.
* Non-target species present (Steelhead, Atlantic, Kokanee — 980 rows).
* The census-site file has 3 rows per site on average (one per species / CU), so a naïve merge on
  `GFE_ID` would triple the salmon rows.

---

## 4. Notebook 1 — `datapreparation.ipynb`

**Purpose:** produce a clean, tidy salmon dataset in which every row has real count data for at
least one species, with no missing values in the count columns.

### Cleaning steps

| # | Step | Detail |
|---|---|---|
| 1 | Load | Only the needed columns from the xlsx (≈20 s). |
| 2 | Normalise types | `AREA`, `WATERBODY`, `SPECIES`, `ADULT_PRESENCE` → trimmed/upper-cased strings; counts → numeric; year must be 1900–today; `GFE_ID` not null. |
| 3 | Species filter | Keep the five Pacific salmon: **Chinook, Chum, Coho, Pink, Sockeye**. |
| 4 | Non-empty rule | Drop rows where all count fields are empty — **except** surveys with `ADULT_PRESENCE = "NONE OBSERVED"`, which are a genuine observation of **0 fish** and are kept with counts set to 0 (`TREAT_NONE_OBSERVED_AS_ZERO`). |
| 5 | NaN → 0 | Remaining missing counts become 0; cast to integer; assert no negatives. |
| 6 | Deduplicate | Drop exact duplicates; **sum** counts of multiple populations sharing a site/species/year, keeping the most informative presence code (`n_records` records how many were merged). |
| 7 | Consistency | Raise `NATURAL_SPAWNERS_TOTAL` to ≥ adults + jacks. Derive `escapement = max(count fields)` (NuSEDS "max-estimate" convention) and `has_fish`. |
| 8 | Coordinates | Reduce the census-site file to **one row per `GFE_ID`**, sanity-check a BC bounding box, left-join lat/lon (row count asserted unchanged). |
| 9 | Outliers | Per-species robust z-score on `log1p(escapement)` (MAD, threshold 3) → `is_outlier` flag; **nothing is dropped**. |
| 10 | Wide table | Pivot to one row per site-year with one escapement column per species. |
| 11 | Save | Long + wide tables to `cleandata/` as Parquet and CSV. |
| 12 | Rivers registry | Aggregate to one row per river (`gfe_id`). |

### Outputs

#### `cleandata/salmon_clean.{parquet,csv}` — long format, 203,396 rows

One row per **site × species × year**.

| Column | Type | Description |
|---|---|---|
| `gfe_id` | int | DFO census-site id — **primary key of a river** across all tables. |
| `census_site`, `waterbody` | str | Site / stream name (upper case). |
| `area` | str | DFO statistical area (e.g. `7`, `4B`, `29D`). |
| `watershed_cde` | str | BC Freshwater Atlas watershed code. |
| `lat`, `lon` | float | WGS84 site coordinates (NaN for 1,644 rows whose site is not in the census file). |
| `analysis_yr` | int | Survey year (1923–2025). |
| `species` | str | Chinook / Chum / Coho / Pink / Sockeye. |
| `adult_presence` | str | PRESENT / NONE OBSERVED / NOT INSPECTED / UNKNOWN. |
| `natural_adult_spawners`, `natural_jack_spawners`, `natural_spawners_total`, `total_return_to_river` | int | Cleaned count fields (0 = none / not reported). |
| `escapement` | int | Max of the four count fields — the value to model. |
| `has_fish` | bool | `escapement > 0`. |
| `is_outlier` | bool | Robust-z outlier flag (86 rows). |
| `n_records` | int | Raw rows merged into this row. |
| `image_path` | str | *(added by notebook 2)* path of the Sentinel-2 tile for this site. |

#### `cleandata/salmon_clean_wide.{parquet,csv}` — 89,298 rows

One row per **site × year**: `gfe_id, census_site, area, waterbody, lat, lon, analysis_yr,
chinook_escapement, chum_escapement, coho_escapement, pink_escapement, sockeye_escapement,
total_escapement, n_species_with_fish` (+ `image_path`). Every row has real data for ≥ 1 species;
species not surveyed that year are 0.

#### `cleandata/rivers.{parquet,csv}` — 2,442 rivers

One row per river / census site. River **names are not unique** (113 names are shared by several
sites, e.g. five different "SALMON RIVER"s), which is why `gfe_id` is the key.

| Group | Columns |
|---|---|
| Identity | `gfe_id`, `waterbody`, `census_site`, `area`, `watershed_cde` |
| Location | `lat`, `lon`, `has_coordinates` (2,280 true) |
| Survey history | `first_survey_yr`, `last_survey_yr`, `n_years_surveyed`, `n_records`, `n_species_surveyed` |
| Salmon | `species_present`, `n_species_with_fish`, `total_escapement`, `{chinook,chum,coho,pink,sockeye}_total_escapement` |
| Imagery | `image_path`, `has_image` *(added by notebook 2)* |

### Headline numbers

| | |
|---|---|
| Raw rows | 421,001 |
| Clean long rows | 203,396 (154,304 with fish, 49,092 zero-fish surveys) |
| Clean site-years (wide) | 89,298 |
| Rivers | 2,442 (2,280 geo-located) |
| Years | 1923 – 2025 |

---

## 5. Notebook 2 — `download_river_images.ipynb`

**Purpose:** build a per-river satellite image database — one cloud-free 1 km × 1 km Sentinel-2
true-colour tile per geo-located river — and link it back to the clean tables.

Imagery is keyed on the **site** (`gfe_id`), not on the 203k long-table rows: a tile belongs to a
location, and Sentinel-2 only exists from 2017, so the same image is joined onto every row of that
site.

### Method

1. **Earth Engine auth** — service account (`ee.ServiceAccountCredentials` + `earth-engine-key.json`)
   and `ee.Initialize(credentials, project=GEE_PROJECT)`.
2. **Folder scaffold** — one folder per river, `riverdatabase/<RIVER_NAME>__<gfe_id>/`, created up
   front with a `site.json` (status `pending`). The id suffix disambiguates repeated names.
3. **Scene search** — for each site, `Point.buffer(1500).bounds()` (approximately 3 km square) → query
   `COPERNICUS/S2_SR_HARMONIZED`, `CLOUDY_PIXEL_PERCENTAGE < 20`, for the summer window
   of its latest `analysis_yr` (falling back to `last_survey_yr`); take the **least-cloudy** scene.
4. **Download** — `visualize(B4,B3,B2, 0–3000)` → `getThumbURL` → 768 px PNG, validated with Pillow,
   written atomically (temp → rename).
5. **Register** — append a row to the river's `images.csv`, update `site.json`.
6. **Index & amend** — rebuild `cleandata/images_metadata` and `images_registry` by scanning the
   folders; synchronize image metadata into `rivers`, `salmon_clean`, `salmon_clean_wide` and each `site.json`.

### Robustness

| Concern | Mechanism |
|---|---|
| Rate limits (`429`, quota, "too many requests") | `with_retry`: exponential backoff 2 → 120 s with jitter, up to 8 tries. A rate-limit error pauses **all** workers ≥ 30 s via the shared `Throttle`. |
| Transient errors (5xx, timeouts, connection) | Same retry; permanent errors (e.g. permission denied) fail fast and are recorded. |
| Request rate | Global throttle `MAX_REQUESTS_PER_SEC = 4` across `MAX_WORKERS = 6` threads. |
| Interruption / crash | River folder is the source of truth, updated the moment a site finishes. Work is submitted in small batches so "Interrupt kernel" stops within seconds. **Re-run the cell to continue** — finished rivers are skipped, `error`/`rate_limited` retried (`RETRY_ERRORS`), `no_cloudfree_scene` retried only if `RETRY_NO_SCENE`. |
| Partial files | Atomic writes; registry rows whose PNG is missing on disk are ignored. |

### Configuration knobs (cell 2)

`BUFFER_M`, `IMAGE_SIZE_PX`, `MAX_CLOUD_PCT`, `MAX_WORKERS`, `MAX_SITES`
(set e.g. `20` for a test run), `OVERWRITE`, `MAX_REQUESTS_PER_SEC`, `MAX_TRIES`, `BACKOFF_*`,
`RATE_LIMIT_PAUSE_S`, `RETRY_ERRORS`, `RETRY_NO_SCENE`.

### Outputs

```
riverdatabase/
└── SALMON_RIVER__1121/
    ├── site.json                 # site metadata + last download status
    ├── images.csv                # registry of images in this folder
    └── s2_1121_2024_2024-07-15.png  # nominally 3 km x 3 km (768 x 768 px)
```

**`site.json`** — `gfe_id, waterbody, census_site, area, watershed_cde, lat, lon,
tile_bbox {west, south, east, north}, tile_size_m, folder, status, error, attempts, n_images, updated_at`.
`status` ∈ `pending | downloaded | exists | pre_sentinel_2 | missing_dataset_year | no_cloudfree_scene | rate_limited | error`.
The nested `image_metadata` duplicates the synchronized image fields for that river.

**`images.csv`** — one row per image: `gfe_id, waterbody, file, image_path, scene_id, scene_date,
cloud_pct, date_window, collection, bands, size_px, tile_size_m, lat, lon, west, south, east, north,
downloaded_at`.

**`cleandata/images_metadata.{parquet,csv}`** — one row per river site (the union of all
`site.json`, bbox flattened to `bbox_west…bbox_north`, plus `image_path`).
**`cleandata/images_registry.{parquet,csv}`** — the union of all `images.csv`.

**`cleandata/river_image_metadata.{parquet,csv}`** — one row per `gfe_id`, including rivers without
images. Its `image_*` fields are also added to all three clean tables. `image_width_m` and
`image_length_m` are the nominal footprint dimensions in metres, not river dimensions; they are
null without a downloaded image. The image represents one site snapshot, not each salmon survey year.
Run `python sync_river_image_metadata.py` to regenerate these outputs from existing image indices
without downloading images.

---

## 6. How to run

1. `datapreparation.ipynb` — *Run All* (≈1 min). Produces `cleandata/`.
2. `download_river_images.ipynb`
   * Needs `earth-engine-key.json` and a Google Cloud project registered for Earth Engine on which the
     service account can create thumbnails (`earthengine.thumbnails.create`); set `GEE_PROJECT` /
     `SERVICE_ACCOUNT_EMAIL` in cell 2.
   * Optionally set `MAX_SITES = 20` for a smoke test, then `None`.
   * *Run All*. Full run ≈ 2,280 sites (≈ 35 min); interrupt and re-run freely.
3. `.venv/bin/python analyze_images_ollama.py` (Ollama running) — labels the tiles (section 7).
4. `vegetation_outcome_earthengine.ipynb` — *Run All* (≈ 20–40 min of Earth Engine time; cached, resumable).
5. `enriched_data_examples.ipynb` — read-only tour of the results.
6. `clustering_analysis.ipynb` — clusters the sites and writes `cleandata/site_clusters.parquet` (≈ 1 min).
7. `clustering_visualization.ipynb` — draws the clustering results and saves PNGs to `reports/figures/`.

### Current status of the data layer

* `cleandata/` tables are complete.
* `riverdatabase/` holds **all 2,280 tiles** (one 1 km Sentinel-2 true-colour PNG per geo-located river,
  77 MB, 0 errors). Every tile is from **summer 2025** (Jun 271, Jul 280, Aug 1,478, Sep 251).
* Tiles are **8-bit true colour with no near-infrared band** — no NDVI/EVI can be computed from them; the
  vegetation index comes from Earth Engine (section 8).
* Tile quality is uneven: 73 tiles are more than 20 % empty (42 more than 50 %) because the tile sits on the edge
  of the satellite scene, and the cloud filter works on the whole scene, not the 1 km tile. 539 tiles are 255 px
  wide instead of 256.
* All 2,280 tiles have `llm_*` labels (section 7); 940 sites have the yearly vegetation outcome (section 8).

### Interactive image map

Run `python3 create_interactive_map.py`, then open `interactive_map.html` in a browser. Search
for a river name or site ID, or zoom in to reveal the images. The map loads the original PNGs
from `riverdatabase/`, so keep that folder alongside the HTML file. The map library and basemap
require an internet connection. It includes all registered images, including any not yet
checked by the notebook's current cloud-quality rules; rerun the script after the registries change.

---

## 7. Image labels — `analyze_images_ollama.py`

Every tile is described by the local vision model `gemma4:26b` with one fixed prompt (JSON with the keys below).
Tiles are shown to the model brightened with one fixed gamma (0.6, same for every site, because the 0–3000
reflectance stretch makes the PNGs very dark) and upscaled to 512 px. About 2.6–3 s per image; the full run
of 2,280 tiles finished with **0 errors**.

```bash
.venv/bin/python analyze_images_ollama.py --limit 5     # smoke test
.venv/bin/python analyze_images_ollama.py               # full run; Ctrl-C is safe, re-run continues
.venv/bin/python analyze_images_ollama.py --merge-only  # rebuild cleandata columns from the log
```

Progress is appended to `cleandata/image_llm_features.jsonl` (one line per image; a truncated last line is
ignored; failed images are retried on re-run). The flattened result is written to
`cleandata/image_llm_features.{parquet,csv}` and joined on `gfe_id` into `rivers`, `images_metadata`,
`salmon_clean`, `salmon_clean_wide` as 13 `llm_*` columns:

| Column | Values (2,280 tiles) |
|---|---|
| `llm_image_quality` | clear 1,659 · partial_occlusion 550 · unusable 70 · heavy_cloud_or_shadow 1 |
| `llm_riparian_vegetation_density` | dense 2,007 · moderate 186 · unclear 79 · sparse 8 |
| `llm_canopy_color_vigor` | high_green 2,168 · unclear 79 · mixed 28 · low_green_or_senescent 5 |
| `llm_bare_bank_or_gravel_extent` | small 1,603 · moderate 468 · large 89 · unclear 84 · none 36 |
| `llm_water_visible`, `llm_shoreline_visible` | boolean |
| `llm_human_or_disturbance_present` | false 1,394 · true 812 · unclear 74 |
| `llm_disturbance_types` | `;`-separated: road 529, urban 255, agriculture 91, reservoir_or_dam 10, logging_clearing 9 |
| `llm_key_observations`, `llm_model`, `llm_status`, `llm_error`, `llm_analyzed_at` | text / provenance |

**How far to trust them** (checked in `enriched_data_examples.ipynb`):

* They describe one **summer-2025 snapshot** and come from a model reading a 256 px tile — a coarse screen, not ground truth.
* `llm_image_quality` does **not** reliably flag empty tiles: of the 42 tiles more than half empty, the model
  rated 12 `clear` and 14 `partial_occlusion`; most `unusable` tiles are barely empty (the model cites low
  resolution or darkness). Always combine it with the empty-pixel share.
* `dense` / `high_green` dominate (88 % / 95 %), so those fields separate sites poorly. Against the measured
  EVI, `dense` and `high_green` sites do have higher median EVI than `moderate` / `mixed`; the bare-bank label
  does not track EVI.
* `urban` (255 tiles) looks high for the BC coast and needs spot checks.

---

## 8. Notebook 3 — `vegetation_outcome_earthengine.ipynb`

**Purpose:** a real vegetation index per site and year. Per site-year it returns the mean NDVI and EVI of
Sentinel-2 pixels inside a **10–50 m riparian strip along river water**.

| Step | Decision |
|---|---|
| Sites | 940 rivers with coordinates and ≥ 3 distinct survey years in 2017–2025 |
| Footprint | the same 1 km tile as the PNGs |
| Season / cloud mask | 1 Jun–30 Sep median per year; Sentinel-2 SR with the scene classification (SCL) mask |
| Water | ESA WorldCover water **or** JRC surface-water occurrence > 10 % |
| Lakes / estuaries | water wider than ~150 m is removed (morphological opening, then regrown over the water mask so the rim goes too) |
| Strip | land 10–50 m from *river* water, not within 50 m of lake/estuary water |
| Land cover | WorldCover tree, shrub, grass, herbaceous wetland (cropland, built-up, bare and snow excluded) |
| Outcome | **EVI and NDVI are a tie** on year-to-year signal (within-site SD is 35 % / 36 % of total SD). EVI is kept as the nominal primary; NDVI is the required robustness check, and a result must hold for both |

Outputs: `cleandata/vegetation_outcome.{parquet,csv}` (site × year: `ndvi`, `evi`, their SDs, `strip_px_valid`,
`n_obs`, `usable`, `implausible_index`, `wide_water_frac`, `river_frac`), `cleandata/veg_strip_diagnostics.parquet` (per-site mask
pixel counts) and `cleandata/veg_cache/` (one file per year × 100 sites, so the notebook is resumable).

Results: 8,460 site-years; **654 of 940 sites are usable** (5,275 usable site-years). A site-year is `usable` when it has
≥ 30 valid strip pixels, ≥ 3 clear observations per pixel and a physically plausible index. 286 sites have a strip under 30 pixels (mostly on
wide water, or on creeks too narrow for the 10 m water layers). Usable share is ≈ 70 % per year from 2019 but only
40 % (2017) and 34 % (2018), because Level-2A scenes over BC are sparse before 2019.
Two errors were caught after the first run and corrected: the mask left a rim around wide rivers and estuaries (found in the QA figure), and one site-year (gfe_id 2034, 2018) had a tile-mean EVI of 9.3 from a single pixel with a near-zero EVI denominator. That one value had made EVI look far better than NDVI (80 % vs 36 % within-site share); it is now excluded (`implausible_index`) and the comparison is a tie. A future run should clamp per-pixel EVI to [−1, 1].

---

## 9. Worked examples and clustering

Read-only tour: the new columns, river cards (tile + labels + salmon history), label distributions, a gallery,
a map, checks of the labels against the pixels and against the measured EVI, and the joined salmon × vegetation
site-year panel (3,929 site-years, 630 sites with ≥ 3 usable surveyed years) with a **descriptive** within-site
look at EVI against escapement (essentially flat; not a test). Notebook: `enriched_data_examples.ipynb`.

### Clustering — `clustering_analysis.ipynb`

Two clusterings of the 641 river sites that have both a salmon regime description and ≥ 5 usable EVI years, with k chosen by silhouette among stable solutions (subsample ARI ≥ 0.8):

* **Salmon regimes** (species shares, run size, variability; 2010–2025): **5 clusters**, each essentially a dominant species (Pink 178 sites, Sockeye 148, Chum 143, Coho 101, Chinook 71). Silhouette 0.41, stability ARI 1.00.
* **Vegetation anomaly patterns** (yearly EVI relative to the site and the all-site yearly mean, 2019–2025): only a weak **2-cluster** structure (silhouette 0.22) with opposite year patterns of about ±0.02 EVI.
* **Salmon regime vs EVI:** the regimes differ in raw EVI (Kruskal–Wallis p = 0.013, η² = 0.025), but **not once DFO-area means are removed** (η² = 0.003, within-area permutation p = 0.50). DFO area alone explains 31 % of the EVI variance.
* **Spatial structure:** a site's 5 nearest neighbours share its salmon regime 61 % of the time (random 21 %) and its vegetation pattern 67 % (random 53 %). The vegetation clusters match DFO areas poorly (ARI ≈ 0) because 45 areas fragment broad patterns.
* `clustering_visualization.ipynb` draws all of this (maps, species mix, site heatmap, silhouette, EVI by regime, trends, tile galleries) from the saved labels; PNGs are in `reports/figures/`.
* The analysis notebook writes `cleandata/site_clusters.parquet` (`gfe_id`, `salmon_cluster`, `salmon_cluster_name`, `veg_cluster`). Clusters describe structure, not causes.

---

## 10. Local analyst agent — `ollama_agent.py`

A read-only agent on the local model with tools to list/read files and notebooks, grep, and run guarded pandas
code (no writes, no network; a guard against accidents, not a security sandbox). It cannot modify the project:
its final answer is saved as `reports/agent/<task>.md` with a full `*_transcript.jsonl`.

```bash
.venv/bin/python ollama_agent.py --task zeros       # ambiguous zeros in the salmon tables
.venv/bin/python ollama_agent.py --task reconcile   # prototype notebook vs current pipeline
.venv/bin/python ollama_agent.py --prompt "..."     # ad hoc question
```

Agent reports are **unverified drafts**: every number must be re-checked before it is used (a 26B local model can
state wrong things confidently). Both delegated tasks have been run and **reviewed against the data**; see section 12 for what held up and what did not.

---

## 11. Design decisions & caveats

* **`gfe_id` is the universal key.** Join any table (`salmon_clean`, `salmon_clean_wide`, `rivers`,
  `images_metadata`, `images_registry`) on it. Never join on river name. `vegetation_outcome` is site × year:
  join on `gfe_id` and `year` (= `analysis_yr`).
* **Zero vs. missing.** In the **long** table zeros are mostly genuine: 49,092 of 203,396 rows (24 %) are zero-fish, and
  99.7 % of those carry `adult_presence = NONE OBSERVED` (only 145 are `PRESENT` with zero counts). In the **wide**
  table the per-species columns are ambiguous: 83 % of zero cells (243,094 of 292,186) are species with no survey
  row for that site-year, i.e. not recorded rather than observed absent. Do not read a species column of 0 as
  "absent" without checking the long table; `total_escapement == 0` site-years (9,795) are recorded zeros.
* **1,644 long rows (0.8 %) have no coordinates** (162 sites absent from the census file). They are
  kept with NaN lat/lon and get no satellite tile.
* **Outliers are flagged, not removed** (`is_outlier`), so modelling can decide how to treat them.
* **One PNG tile per site** is a summer-2025 snapshot; it is not matched to each survey year. Use the yearly
  `vegetation_outcome` for anything over time.
* **Every `llm_*` label repeats on all salmon rows of a river** (it is a site property, not a survey-year one).
* The tile bbox in `site.json` is computed with a flat-earth approximation (±0.5 km); the image
  itself is clipped by Earth Engine to the exact geodesic buffer.
* NDVI/EVI measure greenness, not carbon uptake. The strip covers the whole 1 km tile, so it mixes reaches
  upstream and downstream of the spawning site.

---

## 12. Project status and open problems

| # | Item | Status |
|---|---|---|
| 1 | Vegetation outcome from Earth Engine (NDVI/EVI 2017–2025, 10–50 m riparian strip) | **Done** (section 8) |
| 2 | Site × year panel with lagged escapement and site fixed effects | **Open.** Data ready: 3,929 site-years, 630 sites with ≥ 3 usable surveyed years (502 with ≥ 5); 88 % of site-years have last year's escapement. `statsmodels` / `linearmodels` not installed. Only a descriptive plot exists. |
| 3 | Filters and controls | **Partly done.** Tile and strip validity filters exist. **Missing:** survey-quality rule, climate controls (none in `cleandata/`; temperature and rainfall dominated the prototype), disturbance controls (logging/fire; only the 2025 model labels exist). |
| 4 | Port the prototype's coastal filter, spatial cross-validation and shuffled-null checks | **Open.** Only 371 of the 630 panel sites are in the prototype's coastal definition; the panel spans 45 DFO areas. |
| 5 | README | **Updated** (this file). |
| 6 | Ambiguous zeros | **Diagnosed, fix not applied.** The agent's report was partly wrong (it counted 49,530 zeros; the data has 49,092; its vegetation-panel claim was false; its code does not run). Verified findings: see section 11. **To do:** add `*_surveyed` flags (or NaN) for unrecorded species in the wide table; the 145 `PRESENT`-with-zero long rows need a rule. Total-zero site-years are valid observations (376 of 3,929 panel site-years). |
| 7 | Prototype notebook and pipeline not reconciled | **Mostly resolved by checking.** Running the prototype's feature logic on `cleandata/` reproduces its printed output exactly (663 coastal sites / 656 spawning / 590 with a baseline-vs-recent change; the agent's 674 / 666 / 592 was wrong). Per-site features agree except recent biomass at 5 sites (≤ 38 kg) and baseline-to-recent decline at 61 sites (≤ 17.8 points), fully explained by two definitions: the pipeline sums count fields across populations and then takes the max (the prototype takes the max per record and then sums) and raises the total to ≥ adults + jacks. **To do:** decide the canonical definition (the pipeline's, documented in `datapreparation.ipynb`) and put the prototype's coastal filter, species weights and 1980–99 / 2010–25 windows in one small shared module (the agent's draft module has a join bug and was not used). |
| 8 | Security: `earth-engine-key.json` | **Partly done.** The file is in `.gitignore`. Its permissions are still world-readable (644); `chmod 600` would fix that. Not a git repository yet. |
| 9 | PNG tiles have no near-infrared band | **Resolved** by the Earth Engine outcome (section 8). |
| 10 | Imagery is a single 2025 snapshot | **Resolved for vegetation** (yearly outcome). The PNG tiles and `llm_*` labels remain 2025-only. |
| 11 | EVI outlier in the vegetation outcome | **Fixed** (one site-year excluded; EVI vs NDVI re-decided as a tie). Per-pixel clamping to be added at the next extraction. |
| 12 | Clustering | **Done** (section 9): regimes are dominant-species groups and show no EVI difference once area is removed. |

**Earlier modelling result (prototype, not reproducible from this pipeline):** on 663 coastal sites, salmon variables
added nothing to a random forest or OLS predicting MODIS NPP once temperature and latitude were included
(ΔR² = −0.004; OLS p = 0.17 / 0.46 / 0.85), and the Sentinel-2 EVI/NDVI checks over 50 spatial splits were not
distinguishable from a shuffled null. The prototype's own reviewer concluded the design cannot test the claim
(cross-sectional, circular outcome, coarse pixels). The panel above is the proposed better test.
