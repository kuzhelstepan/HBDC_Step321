# BC VRI 1984–2024 Hindcasting Training & Testing Dataset

Built for the ML project described in `reports/vri_ml_hindcasting_en.pdf` (reconstructing BC Vegetation Resource Inventory backwards to 1984 using Landsat Collection 2 Level-2 imagery).

## Dataset layout
- **`sample_50k_polygons.parquet` / `.csv`** — 50,000 stratified BC polygons sampled from anchor year `2012` (`17,500` openings/disturbed + `32,500` undisturbed; balanced across 12 BEC zones, cover types `TC/TB/TM/non_treed_veg/water/non_veg_land`, and age classes).
  - Leak-free **50 km × 50 km BC Albers (`EPSG:3005`) spatial blocks** (`440` blocks, **0 overlap** across splits):
    - `train`: `34,112` polygons (`68.2%`)
    - `val`: `7,789` polygons (`15.6%`)
    - `test`: `8,099` polygons (`16.2%`)
- **`split_summary.json`** — exact counts by split, BEC zone, cover type, and age class.
- **`vri_labels_per_year/vri_labels_<year>.parquet`** & **`vri_labels_2002_2024.parquet`** — annual VRI ground-truth attributes (`2002–2024`) joined at each sample polygon's representative point, preserving `ref_year`, `ref_year_num`, `projected_date`, and an `is_ref_year_updated` flag to avoid training on stale projected snapshots.
- **`landsat_tabular/landsat_features_<year>.parquet`** & **`landsat_features_1984_2024.parquet`** — annual June–September median composites from Landsat Collection 2 L2 (`LT05` 1984–2012, `LE07` 1999–2022, `LC08` 2013–2024, `LC09` 2022–2024) using the scaling (`0.0000275 * DN - 0.2`) and `QA_PIXEL` masking from `download_river_images_pre_s2.ipynb`:
  - Optical SR bands: `blue`, `green`, `red`, `nir`, `swir1`, `swir2`
  - Indices: `ndvi`, `nbr`, `ndmi`, Tasseled Cap (`tcb`, `tcg`, `tcw`)
  - Metadata: `clear_obs_count`, `sensor_group`
- **`chips/<year>/<sample_id>.tif`** & **`chips/chip_subset_manifest.parquet`** — `32×32` px (`960×960 m`, `30 m` native, `EPSG:3005`) int16 6-band SR GeoTIFF chips (scaled `×10000`) for a stratified `2,500`-polygon CNN subset across `1984–2024`.

## Scripts
1. `build_50k_sample.py` — creates the stratified 50k sample and spatial block splits.
2. `extract_vri_labels.py` — extracts 2002–2024 VRI labels for all 50k points (resumable per year).
3. `extract_landsat_features.py` — extracts 1984–2024 Landsat C2 L2 tabular features (resumable per year).
4. `download_landsat_chips.py` — downloads the 32×32 int16 GeoTIFF chips (resumable per chip).

## Recommended backtest setup
- **Train:** `2012–2022` on `split == 'train'` (validate on `split == 'val'`).
- **Temporal + spatial backtest:** predict strictly backwards onto `2002–2011` on `split == 'test'` using `2002–2011` Landsat + the `2012` VRI anchor.
- **Holdout forward check:** `2023–2024`.
- **Target inference:** `1984–2001` around the salmon river sites.
