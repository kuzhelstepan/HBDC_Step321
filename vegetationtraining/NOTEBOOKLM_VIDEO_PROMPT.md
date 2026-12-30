# NotebookLM video prompt: how the data is transformed in the BC VRI hindcasting pipeline

How to use it:
1. Create a NotebookLM notebook and upload this whole file as a source. Also upload `EXPERIMENT_HANDBOOK.md` and, optionally, the `.py` files named in the scenes.
2. Open Video Overview -> Customize. Paste PART A (it is under 5,000 characters).
3. If you want the exact wording, tell the hosts to follow PART B scene by scene.

---------------------------------------------------------------------------

## PART A. Paste into the "Customize" box

Make a technical explainer video, 12-15 minutes, for data scientists who must be able to rebuild the pipeline from the video alone. Two hosts: HOST A explains, HOST B asks "why" and checks details. Follow PART B of the source "NOTEBOOKLM_VIDEO_PROMPT" scene by scene (Scenes 0-20), in order. Do not skip, merge, reorder or invent steps. Keep every number, threshold, year, formula and file name exactly as written.

Story: we reconstruct a BC Vegetation Resource Inventory (VRI)-like dataset for 1984-2001, years in which no VRI labels exist, from Landsat imagery plus the earliest known VRI snapshot (the anchor). Raw data becomes a 50k-point sample, then yearly labels and yearly Landsat features, then (point, target year t, anchor year a) pairs, then LightGBM models, then a hindcast, then a calibrated 1984-2024 panel for salmon sites.

Visual style: one data-flow diagram that grows scene by scene. Each scene shows (1) input table(s) with column names, (2) the transformation as a short formula or rule, (3) the output table with shape. Use a timeline bar 1984-2024 in many scenes. Colour code: grey = raw, blue = derived features, green = labels or targets, orange = model, red = leakage risk or QA flag. Show tiny worked examples with real numbers (for example t=1990, a=2002, delta=12).

Must be shown explicitly:
- Splits are by 50 km spatial blocks, never by point or by year alone.
- A pair is (sample, target year t, anchor year a > t). The anchor VRI is an input feature. The target is the VRI at year t.
- Training uses t=2012-2023 with anchors after t. The backtest uses t=2002-2011 on the test blocks with anchors >=2012. The production hindcast uses t=1984-2001 with anchor 2002.
- The persistence baseline (copy the anchor value, age minus delta) is the benchmark. A gate must pass before the final training and the hindcast.
- Site-level conservative classification and calibration: official anchor-year value + lambda x (predicted change).
- Close with a numbered reproduction checklist (Scene 20) and the limitations.

Tone: precise, no hype. Say "model", "feature", "label", "anchor" consistently. Define each abbreviation once (VRI, BEC, BCLCS, SR, NDVI, NBR, NDMI, TC, QA, MAE, F1).

---------------------------------------------------------------------------

## PART B. Full scenario with narration (source of truth)

Conventions used in the scenes:
- t = target year (the year we want vegetation for). a = anchor year (a later year with a known VRI). delta = a - t.
- Landsat arrays are indexed by year 1984..2024 (41 years). Label arrays are indexed by year 2002..2024 (23 years).
- Code files live in `vegetationtraining/`. Default seed = 42.

### Scene 0. The problem and the big picture
VISUAL: Timeline 1984-2024. Labels are known only for 2002-2024. Landsat exists for all 41 years. The 1984-2001 span is highlighted red as "no labels".
HOST A: "BC's VRI polygons exist as annual snapshots from 2002. The salmon analysis needs vegetation back to 1984. We can't train on 1984-2001 because there are no labels there. So we learn a transformation instead: given a place, a year t, the Landsat history around t, and a later known VRI at an anchor year a, predict what the VRI said at t."
HOST B: "So the model never sees 1984-2001 labels?"
HOST A: "Right. It learns from t = 2002-2023, where the labels exist. We test it by backtesting on 2002-2011 with anchors from 2012 on. Then we apply it to t = 1984-2001 with anchor = 2002."
VISUAL: Pipeline strip: 50k sample -> labels -> Landsat features -> pairs -> LightGBM -> gate -> hindcast -> salmon-site panel.

### Scene 1. Raw inputs
VISUAL: Three boxes.
1. VRI R1_POLY file geodatabases, one zip per year, folder `data/veletation-new/<year>/`.
2. Landsat Collection 2 Level-2 surface reflectance on Google Earth Engine: LT05 (1984-2012), LE07 (1999-2022), LC08 (2013-2024), LC09 (2022-2024).
3. The official salmon-site VRI summary table `vri_site_summary_all_years.parquet` (one row per site-year, 3 km x 3 km boxes).
HOST A: "Everything is in the BC Albers projection, EPSG:3005, for geometry. Earth Engine takes longitude and latitude, EPSG:4326, so we carry both."

### Scene 2. Step 1. Draw 50,000 stratified points (`build_50k_sample.py`)
VISUAL: Funnel: all 2012 polygons -> filter -> strata -> quota -> sample.
Narrate each rule in this order:
1. Read only attributes (23 columns, no geometry) from the 2012 R1_POLY layer. Examples of columns: BCLCS_LEVEL_1/2/4, BEC_ZONE_CODE, OPENING_IND, SPECIES_CD_1/2, SPECIES_PCT_1/2, PROJ_AGE_1, PROJ_HEIGHT_1, CROWN_CLOSURE, BASAL_AREA, SITE_INDEX, stems per ha, stand volumes, REFERENCE_YEAR, PROJECTED_DATE.
2. Keep polygons with POLYGON_AREA >= 1 ha and BCLCS_LEVEL_2 in {T, N, W, L}. A 30 m Landsat pixel sits cleanly inside a polygon of this size.
3. Build three grouping columns.
   - cover_grp: TC, TB, TM from BCLCS_LEVEL_4. non_treed_veg if level 2 = N. water if level 2 = W. non_veg_land if level 2 = L. Otherwise "other".
   - age_grp from PROJ_AGE_1: missing = non_treed. <=30 = young_0_30. 31-100 = mature_31_100. >100 = old_gt_100.
   - bec_grp: the 12 most frequent BEC zones, everything else = OTHER.
4. is_opening = (OPENING_IND == "Y"). stratum = bec_grp | cover_grp | age_grp.
5. Quotas. 35% of 50,000 = 17,500 opening/disturbed polygons. The remaining 32,500 are undisturbed. (If fewer openings exist than the quota, take all.)
6. Within each group, allocate by dampened proportional allocation. weight = sqrt(stratum size). raw = weight / sum(weights) x quota. take = floor(raw), capped at the stratum size. Hand out the remainder one by one to the strata with the largest fractional part that still have capacity. Loop until the quota is met or capacity runs out. Draw `take` rows from each stratum at random without replacement (numpy default_rng, seed 42).
HOST B: "Why square root?"
HOST A: "So rare strata, like TB/TM, non-treed, rare BEC zones, are not drowned out by big conifer strata."
7. Second pass: read geometry only for the 50,000 sampled feature ids (chunks of 1,000). Take `representative_point()`, a point guaranteed to lie inside the polygon, as x_3005, y_3005. Convert to lon/lat (EPSG:4326). sample_id = 0..N-1.
OUTPUT: `sample_50k_polygons.parquet/.csv`. Result: 17,500 openings. Cover mix: TC 22,890; non_treed_veg 12,825; TM 6,085; TB 4,928; non_veg_land 2,693; water 577; other 2.

### Scene 3. Step 1b. Spatial block split (still `build_50k_sample.py`)
VISUAL: BC map overlaid with a 50 km square grid. Squares coloured train, val, test.
1. spatial_block = "floor(x/50000)_floor(y/50000)" in EPSG:3005. This gives 440 blocks with points.
2. Shuffle the sorted block list with seed 42. First 15% of blocks (rounded) = test. Next 15% = val. The rest = train.
3. Every point inherits its block's split. Result: train 34,112 (68.2%), val 7,789 (15.6%), test 8,099 (16.2%), with 0 blocks shared across splits.
HOST A: "Splitting by block, not by point, stops a model from memorising neighbouring pixels. Split codes later: train=0, val=1, test=2, site=3."
OUTPUT: `split_summary.json`.

### Scene 4. Step 2. Yearly VRI labels at each point (`extract_vri_labels.py`)
VISUAL: 23 yearly polygon layers (2002-2024) stacked. The same 50k points drop through each.
1. For each year 2002-2024, unzip that year's R1_POLY archive to a temp folder (some are double-nested zips, so find the folder holding `a00000001.gdbtable`).
2. Field names differ between years, so use an alias table. Examples: POLYGON_ID/POLY_ID, BCLCS_LEVEL_2/BCLCS_LV_2, PROJ_HEIGHT_1/PROJ_HT_1/HEIGHT_1, REFERENCE_YEAR/REF_DATE. Output columns have one canonical name (polygon_id, bclcs_l2, proj_height_1, ref_year, ...).
3. Group points into 150 km tiles. For each tile read only polygons in the bounding box (+/- 5 m). Build an STRtree and match each point to the polygon that contains it ("within"). The first match wins. matched = True/False.
4. If a year has no LIVE_STAND_VOLUME_125 column (2007/2008), sum the per-species volumes SPP1..SPP6.
5. Coerce numeric columns. ref_year_num = the 4-digit year (19xx/20xx) extracted from the reference-year text.
6. Save one parquet per year, resumable and written atomically. Then combine, sort by (sample_id, year) and compute is_ref_year_updated = ref_year_num is present, the previous year's value is present, and ref_year_num > previous year's ref_year_num.
HOST B: "What does that last flag mean?"
HOST A: "A VRI snapshot is often just the previous survey projected forward. The flag marks years where the polygon was genuinely re-surveyed, so we can evaluate on real changes and not on arithmetic."
OUTPUT: `vri_labels_2002_2024.parquet` = 50,000 x 23 = 1,150,000 rows.

### Scene 5. Step 3. Yearly Landsat summer features at each point (`extract_landsat_features.py`)
VISUAL: For one year: scenes -> mask -> scale -> median -> indices -> sample at point.
For each year 1984-2024:
1. Window: 1 June to 1 October (June-September), the growing season.
2. Sensors per year: 2013 or later = LC08 + LC09 (LC09 only exists 2022+). 2012 = LE07 + LT05. 1999-2011 = LT05 + LE07. Before 1999 = LT05 only. sensor_group records which were used, such as "LT05", "LT05+LE07", "LC08+LC09".
3. Per scene: QA_PIXEL mask removes fill (bit 0), dilated cloud (1), cloud (3), cloud shadow (4), plus cirrus (bit 2) for OLI sensors only.
4. Per scene: surface reflectance = 0.0000275 x DN - 0.2, clamped to [0, 1]. Bands harmonised to blue, green, red, nir, swir1, swir2. TM/ETM+ use B1,B2,B3,B4,B5,B7. OLI uses B2..B7.
5. Merge all scenes of the year and take the per-pixel median.
6. Indices from the median: ndvi = (nir-red)/(nir+red). nbr = (nir-swir2)/(nir+swir2). ndmi = (nir-swir1)/(nir+swir1). Tasseled Cap brightness/greenness/wetness (tcb, tcg, tcw) with the Crist 1985 reflectance coefficients.
7. clear_obs_count = number of clear observations of nir in the window (a quality indicator).
8. Read the value at each point's lon/lat at 30 m scale (first value). Points sorted by lat/lon, batches of 400, 6 threads, throttled to 6 requests/s, retry with exponential backoff. A year with failed batches is not marked complete.
OUTPUT: `landsat_features_<year>.parquet` -> combined `landsat_features_1984_2024.parquet` = 50,000 x 41 = 2,050,000 rows, 13 numeric features + sensor_group.
SIDE BRANCH (`download_landsat_chips.py`): 32 x 32 pixel (960 m) int16 GeoTIFF chips of the six bands (x10000) for a stratified 2,500-polygon subset, for an optional CNN. The tabular LightGBM pipeline does not use them.

### Scene 6. Step 4. Audit gate on the inputs (`exp_data.unit_audit`)
VISUAL: Checklist turning green.
Checks: no duplicate sample_id. No duplicate (sample_id, year). Labels = 50,000 x 23 rows. Landsat = 50,000 x 41 rows. Split counts equal `split_summary.json`. No spatial block appears in more than one split. Also logged: label match rate, NaN rate by sensor, mean clear observations, how many polygons flip opening N->Y or Y->N between 2002 and 2024. Any problem stops the run.

### Scene 7. Step 5. Prep: tables become dense arrays (`exp_data.unit_prep`)
VISUAL: Long tables -> 3D arrays.
1. Sort samples by sample_id. split_code: train 0, val 1, test 2, site 3.
2. Labels become arrays [sample x 23 years]: `matched`, `is_ref_year_updated`, one float32 array per numeric label (crown_closure, proj_height_1, basal_area, live_stand_vol_125, proj_age_1, site_index, sp_pct_1, sp_pct_2, live_stems, dead_stems, ref_year_num; NaN = missing). Categorical labels (bclcs_l1, bclcs_l2, bclcs_l4, bec_zone, opening_ind, sp_cd_1, sp_cd_2) become integer codes (-1 = missing) with a vocabulary stored in `categories.json` (opening_ind vocabulary is fixed ["N","Y"]).
3. Landsat becomes arrays [sample x 41 years] for 12 bands/indices + clear_obs_count, plus sensor_group codes.
4. Everything is cached in `arrays.npz`. Fast random access by (sample index, year).

### Scene 8. Step 6. Build (sample, t, a) pairs (`exp_data.unit_pairs`)
VISUAL: One point's timeline: a target year t, a later anchor a, arrows for delta = a - t.
1. t runs over 2002-2023.
2. For each t and each sample, draw anchors a: anchors_per_target = 2 random years. The first is uniform in [max(t+1, 2012), 2024]. The second is uniform in [t+1, 2024]. The generator is seeded with (seed, t). Duplicate (sample, a) pairs are removed. Always a > t.
3. For every pair build features (Scene 9) and targets (Scene 10). One parquet per t: `pairs_t<t>.parquet`.
HOST B: "Why force the first anchor to be 2012 or later?"
HOST A: "It guarantees every sample has at least one pair that looks like the backtest: a late anchor, an early target."

### Scene 9. Step 6a. Features in each pair (`exp_data.build_features`)
VISUAL: Feature groups as coloured blocks. Worked example: t=1990, a=2002, delta=12.
1. Landsat at t, suffix `_0`: blue, green, red, nir, swir1, swir2, ndvi, nbr, ndmi, tcb, tcg, tcw, clear_obs_count, and sensor_group_0.
2. Temporal window of 5 years for ndvi, nbr, ndmi, nir, swir1: values at t-2, t-1, t+1, t+2 (suffix m2, m1, p1, p2; NaN when outside 1984-2024), `_win_change` = value(t+2) - value(t-2), `_win_range` = max - min over the 5 years.
3. Landsat at the anchor year, prefix `a_`, for the 12 bands/indices + `a_clear_obs_count`, `sensor_group_a`. Difference features `d_<band>` = anchor value - value at t.
4. Between t and a, inclusive, for ndvi and nbr: min, max, and the year offset (from t) of the min and max (`_btw_min`, `_btw_max`, `_btw_argmin_dt`, `_btw_argmax_dt`). These detect a disturbance and recovery between the two years.
5. Anchor VRI at year a, prefix `an_`: all 11 numeric labels and 7 categorical labels, plus an_matched and an_is_ref_year_updated.
6. Time features: delta = a - t. an_age_rolled = an_proj_age_1 - delta (the age the stand would have had at t if undisturbed). an_ref_gap = t - an_ref_year_num. an_survey_age = a - an_ref_year_num.
Excluded from the model inputs: identifiers (sidx, sample_id, split, t, a), `disturbed`, and anything beginning with `y_`. This prevents leakage.

### Scene 10. Step 6b. Targets and the disturbed flag
VISUAL: Label column at year t, greyed where unmatched.
1. y_<label> = the VRI value at year t for the same point. If the point matched no polygon at t, the target is missing (NaN). A categorical code of -1 is also NaN.
2. disturbed = 1 if opening_ind changed between anchor and t, or if an_age_rolled < 0 (the anchor stand is younger than delta, so it was created after t). This flag is only used for evaluation strata.
3. Eight targets (name: kind): bclcs_l2 (multiclass), bclcs_l4 (multiclass), opening (binary), crown_closure, proj_height_1, basal_area, live_stand_vol_125, proj_age_1 (all regression).

### Scene 11. Step 7. Persistence baseline (`exp_models.unit_baseline`)
VISUAL: "Copy the anchor" arrow.
The benchmark predicts the anchor value for every target. For proj_age_1 it predicts an_age_rolled instead. Baseline and model are scored on exactly the same rows: a label is present and an anchor value is present. Two evaluation sets are used. "backtest": t = 2002-2011, test split, anchor >= 2012. "val_spatial": t = 2012-2023, val split. Metrics: regression MAE, RMSE, bias. Classification macro-F1, accuracy, balanced accuracy, and AUC for the binary target.

### Scene 12. Step 8. Train LightGBM (`exp_models.train_model`)
VISUAL: Eight boosters, one per target. Training curve with early stopping.
1. Training rows: t = 2012-2023, split == train. Validation rows: the same years, split == val. Only rows with a non-missing target.
2. Categorical inputs (sensor groups and anchor categories) become pandas Categoricals with the stored vocabulary.
3. Parameters: learning_rate 0.05, num_leaves 63, min_data_in_leaf 100, feature_fraction 0.8, bagging_fraction 0.8, bagging_freq 1, lambda_l2 1.0, seed 42. Up to 800 rounds, early stopping after 50 rounds without validation improvement.
4. Objectives: regression (metric L1), binary (log loss), multiclass (multi-logloss).
5. Checkpoint every 50 rounds, so training can pause and resume. The best-iteration model is saved with a meta file (feature list, class names, and for regression the min/max of training targets used for clipping).
6. Predictions: regression is clipped to the training range. Binary uses a 0.5 threshold. Multiclass takes the argmax class and its probability.
OUTPUT: `runs/<exp>/train/<target>.txt`.

### Scene 13. Step 9. Out-of-time, out-of-space backtest (`exp_models.unit_evaluate`)
VISUAL: Two bars per metric (persistence vs model), split by strata.
The "train" models score the backtest: t = 2002-2011, test blocks (unseen places), anchors >= 2012 (the model trained on t >= 2012, so these targets are unseen years). Metrics are broken down by: disturbed vs undisturbed; delta bucket (1-5, 6-10, 11-15, 16+ years); label vintage (survey at/after t vs before t); ref_year updated vs not; Landsat sensor; BEC zone; cover group; age group (strata with fewer than 20 rows are dropped). The top 20 features by gain are saved.

### Scene 14. Step 10. The acceptance gate (`exp_final.unit_gate`)
VISUAL: Three traffic lights.
All must pass: (1) land-cover (bclcs_l2) macro-F1 gain over persistence >= 0.03 on the backtest; (2) crown-closure MAE <= persistence MAE; (3) crown-closure MAE on disturbed pairs is better than persistence. If any fails, final training and the hindcast are blocked (status gate_failed), unless forced with `--force-gate`. A markdown report (`report.md`) is written.

### Scene 15. Step 11. Final training (`unit_final_train`)
Same code and parameters, but the pair years are now t = 2002-2023 (training blocks), validation on val blocks. These models are saved under `final_train/` and are the production models.

### Scene 16. Step 12. Hindcast 1984-2001 (`exp_final.predict_points`)
VISUAL: For t = 1984..2001, one anchor line to 2002. Output table with QA flags.
1. For each t in 1984-2001 and every point: build the same features with anchor a = 2002 (`hindcast_anchor`) and no targets. Windows before 1984 are NaN.
2. Predict all eight targets. Output: bclcs_l2_pred and bclcs_l4_pred with confidence, opening_prob and opening_flag_pred, crown_closure_pred, proj_height_1_pred, basal_area_pred, live_stand_vol_125_pred, proj_age_1_pred. Anchor-carried columns: bec zone, species codes and percentages, site index, stems per ha.
3. proj_age_1_hindcast = max(an_age_rolled, 0), only where opening probability < 0.5, otherwise empty.
4. qa_flag, applied in this order, with later rules overriding earlier ones: "ok"; "extrapolation_old_growth" if rolled age > 100; "disturbance_uncertain" if 0.35 < opening_prob < 0.65; "low_clear_obs" if clear_obs_count < 2 or missing; "anchor_mismatch" if the anchor point matched no polygon.
5. Save one parquet per year, then merge into `hindcast_vri_like_1984_2001.parquet`.

### Scene 17. Step 13. Salmon-site grid (`build_site_points.py`, then the same extraction and prep)
VISUAL: A 3 km x 3 km box with a 5 x 5 grid.
For each salmon site: a 5 x 5 grid of points at 600 m spacing (cell centres) inside the 3 km x 3 km summary box. Each point stands for 36 ha of the 900 ha box. sample_id = gfe_id x 100 + k (k = 0..24). Labels and Landsat are extracted with the same two scripts, written to `salmon_sites/`. A separate run (`salmon_sites_v1`) reuses the production models and vocabulary of the main run (`models_from`) and runs only: prep, hindcast per year, site backtest, extend. Side branch: `build_ring_points.py` makes 16 stream-edge points per site (rings at 60 m and 120 m, 8 directions each) for a riparian greenness experiment.

### Scene 18. Step 14. From points to site summaries (`exp_sites.py`)
VISUAL: 25 points -> one summary row.
1. aggregate(): class share (forest, conifer, broadleaf, mixed, non-treed vegetation, water, non-vegetated land, opening) = 100 x sum(indicator x covered) / 25. Stand statistics (age, height, crown closure, basal area: mean and median; live volume mean) are taken over the "stand" points, those covered and either forest (level 2 = T) or with a species code.
2. For a predicted year, points keep the anchor year's coverage and stand set. A point keeps its anchor class unless the model's top class has confidence > tau. The opening flag flips 0->1 only if opening_prob > tau, and flips 1->0 only if opening_prob < 1 - tau. This is the conservative rule. tau is one of 0.5, 0.7, 0.9.
3. Calibration: calibrated = official anchor-year summary + lambda x (grid prediction - grid observation at the anchor year), clipped at >= 0 (and <= 100 for percentages and crown closure). lambda is one of 0, 0.25, 0.5, 0.75, 1.0. lambda = 0 is persistence.

### Scene 19. Step 15. Site backtest and choice of tau and lambda (`unit_site_backtest`)
VISUAL: Heat-map grid tau x lambda, with even-id sites for choosing and odd-id sites for scoring.
1. Anchor = 2013, because the official 2008 and 2012 summaries cover only about 60% of each box. Predict 2002-2012 using the "train" models. Skip years whose mean official covered area is below 800 ha.
2. For every variable, tau and lambda, compute MAE and bias separately for even and odd gfe_id sites.
3. Choose the best (tau, lambda > 0) on even sites. Use it only if its MAE beats persistence on the even sites. Otherwise fall back to tau = 0.5, lambda = 0 (persistence). For percentage variables tau is searched; for stand variables tau stays 0.5.
4. Report skill on the held-out odd sites = 100 x (1 - MAE_model / MAE_persistence). Saved: `site_backtest_grid.csv`, `site_backtest_summary.csv`, `calibration_choice.json`.

### Scene 20. Step 16. Extended 1984-2024 panel (`unit_extend`) and reproduction checklist
VISUAL: Stitched timeline: 1984-2001 hindcast (orange) + 2002-2024 official observed (grey), with a seam at 2001/2002.
1. For each year 1984-2001, read the site hindcast, aggregate with each tau, pick the variable-specific tau and lambda from `calibration_choice.json`, and calibrate against the official 2002 summary and the 2002 grid observation.
2. Carry static site attributes from official 2002: species shares, site index, waterbody, area, coordinates, covered area.
3. Concatenate with the official 2002-2024 rows. Add `source` = "hindcast" or "observed". Species-share tables for 1984-2001 repeat the 2002 shares.
4. Report the seam: mean absolute jump between 2001 and 2002 per variable (`boundary_2001_2002.json`), and how well the 25-point grid reproduces the official summaries in observed years (`grid_vs_official_agreement.csv`).
OUTPUT: `vri_site_summary_extended_1984_2024.parquet`.

REPRODUCTION CHECKLIST (read as a numbered list on screen):
1. `build_50k_sample.py` (anchor 2012, 50,000 points, 35% openings, 50 km blocks, seed 42).
2. `extract_vri_labels.py` (2002-2024).
3. `extract_landsat_features.py` (1984-2024; needs an Earth Engine service-account key).
4. `run_experiment.py run --exp-id <id>` (audit, prep, pairs, baseline, train, evaluate, gate, final_train, hindcast, merge).
5. Site branch: `build_site_points.py`, repeat steps 2-3 on the site points, then `run_experiment.py run` with `models_from=<main run>` and the three site paths.

LIMITATIONS to say out loud:
- No label exists before 2002, so 1984-2001 is an extrapolation validated only through the 2002-2011 backtest.
- The sample is drawn from 2012 polygons, so it is anchored to the 2012 polygon geometry.
- Landsat composites change sensors (TM, ETM+, OLI), and 1984-1998 has TM only, which gives fewer clear observations.
- Site summaries use 25 points, so small changes can be below the noise of the grid.
