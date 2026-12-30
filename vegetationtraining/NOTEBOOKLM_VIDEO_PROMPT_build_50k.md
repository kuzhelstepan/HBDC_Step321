# NotebookLM video prompt: `build_50k_sample.py`, function by function

How to use it:
1. Upload this file and `build_50k_sample.py` as sources in one NotebookLM notebook.
2. Video Overview -> Customize -> paste PART A (under 5,000 characters).
3. PART B is the scene-by-scene script the hosts must follow.

---------------------------------------------------------------------------

## PART A. Paste into the "Customize" box

Make a 10-12 minute code-walkthrough video about one Python script, `build_50k_sample.py`, for data scientists who want to understand and re-implement it. Two hosts: HOST A explains the code, HOST B asks "why" and restates the data shape after each step. Follow PART B of the source "NOTEBOOKLM_VIDEO_PROMPT_build_50k" scene by scene (Scenes 0-13), in order. Do not skip, merge or invent functions. Keep every number, threshold, column name and function name exactly as written.

Goal of the script: from the 2012 BC Vegetation Resource Inventory (VRI) polygon layer, draw 50,000 stratified polygons (35% openings), give each a representative point inside the polygon, and label each point train, val or test using 50 km spatial blocks, so later steps can sample labels and Landsat imagery at those points without data leakage.

Visual style: split screen. Left: the code of the function being discussed (highlight the line being explained). Right: the data table or the map, showing the shape before and after (for example "N rows x M columns"). After each function show a one-line "input -> output" card. Use small worked examples with real numbers (Scene 6 has a 3-stratum allocation example, Scene 8 has a coordinate-to-block example). Colour code: grey = raw VRI attributes, blue = derived columns, green = sampled rows, orange = geometry step, red = leakage guard.

Must be explained explicitly:
- The two-pass read: pass 1 reads attributes only (no geometry) to pick rows, pass 2 reads geometry only for the 50,000 picked rows.
- Why the allocation uses the square root of stratum size.
- Why a representative point and not a centroid.
- Why the split is by whole 50 km blocks.
- The order of the main() steps, with the shape after each step.
- The nested function `alloc_proportional_min` and the inner helper `lab`.

Tone: precise and calm. Define each abbreviation once (VRI, BEC, BCLCS, FID, CRS, EPSG, GDB).

---------------------------------------------------------------------------

## PART B. Scene-by-scene script (source of truth)

Conventions: the file is `vegetationtraining/build_50k_sample.py`. Seed default = 42. Coordinates for geometry are EPSG:3005 (BC Albers, metres). Output coordinates also include lon/lat in EPSG:4326.

### Scene 0. What the script does, and the call graph
VISUAL: A flow diagram with the function names.
`main()` calls, in order: `find_r1_zip` -> (extract the zip to a temp folder) -> read attributes -> filter -> `stratified_sample` (which uses `cover_bucket`, `age_bucket` and the nested `alloc_proportional_min`) -> read geometries for the chosen rows -> representative points -> CRS transform -> `assign_spatial_splits` -> write files.
HOST A: "Input: the 2012 R1_POLY geodatabase of the VRI, millions of polygons. Output: `sample_50k_polygons.parquet` and `.csv`, 50,000 rows, and `split_summary.json`."
HOST B: "So it is a sampler, not a labeller?"
HOST A: "Correct. It chooses where to look. Labels for other years and Landsat values are extracted later at these points."

### Scene 1. Module header, imports and the constant `ANCHOR_COLS`
VISUAL: The import block, then the list.
1. Libraries: numpy and pandas for tables, `pyproj.Transformer` for coordinate conversion, `shapely.from_wkb` for geometry decoding, `pyogrio` (a fast GDAL reader) for the geodatabase. If pyogrio is missing the script exits with a clear message.
2. `ANCHOR_COLS` is the list of 23 VRI attribute columns that are read and kept: FEATURE_ID, POLYGON_ID, POLYGON_AREA, BCLCS_LEVEL_1/2/4, BEC_ZONE_CODE, OPENING_IND, SPECIES_CD_1/2 and SPECIES_PCT_1/2, PROJ_AGE_1, PROJ_HEIGHT_1, CROWN_CLOSURE, BASAL_AREA, SITE_INDEX, VRI_LIVE_STEMS_PER_HA, VRI_DEAD_STEMS_PER_HA, LIVE_STAND_VOLUME_125, DEAD_STAND_VOLUME_125, REFERENCE_YEAR, PROJECTED_DATE.
3. These are the "anchor attributes": the 2012 state of each sampled polygon.
HOST A: "Only columns that exist in the file are read: `avail = [c for c in ANCHOR_COLS if c in info['fields']]`."

### Scene 2. Function `find_r1_zip(vri_root, year)`
INPUT: the root folder and a year. OUTPUT: (path to the zip, name of the .gdb folder inside it).
1. Looks in `vri_root/<year>/` for `*.zip` files, sorted by name.
2. Keeps those whose name contains `R1_POLY` (case-insensitive). If none, raises FileNotFoundError.
3. Takes the first match and opens it with `zipfile`. Collects the set of top-level folder names that end with `.gdb`, sorted, takes the first (empty string if none).
HOST B: "Why return the .gdb name?"
HOST A: "A file geodatabase is a folder. Once the zip is extracted, we need the folder's name to point the reader at it."

### Scene 3. Function `age_bucket(age)`
INPUT: a pandas Series of PROJ_AGE_1. OUTPUT: a Series of text labels, same index.
1. Convert to numeric; unparseable values become NaN.
2. Start with everything = "non_treed".
3. age present and <= 30 -> "young_0_30".
4. age > 30 and <= 100 -> "mature_31_100".
5. age > 100 -> "old_gt_100".
VISUAL: A number line with the three boundaries. Examples: NaN -> non_treed, 12 -> young_0_30, 30 -> young_0_30, 31 -> mature_31_100, 100 -> mature_31_100, 140 -> old_gt_100.
HOST A: "Missing age is not an error. It usually means a non-forest polygon, so it becomes its own group."

### Scene 4. Function `cover_bucket(l2, l4)`
INPUT: two Series, BCLCS_LEVEL_2 and BCLCS_LEVEL_4. OUTPUT: one Series of cover groups.
1. Clean both: fill missing with "", convert to text, strip spaces, upper-case.
2. Start with everything = "other".
3. Level 4 equals "TC" -> "TC" (treed, coniferous). "TB" -> "TB" (broadleaf). "TM" -> "TM" (mixed).
4. Then level 2 overrides: "N" -> "non_treed_veg", "W" -> "water", "L" -> "non_veg_land".
VISUAL: A small table of 6 rows showing (l2, l4) -> group. For example (T, TC) -> TC; (N, "") -> non_treed_veg; (T, "TX") -> other.
HOST A: "Order matters. The level-2 rules are applied last, but they never clash with the treed classes because a treed polygon has level 2 = T."
Result in the real sample: TC 22,890; non_treed_veg 12,825; TM 6,085; TB 4,928; non_veg_land 2,693; water 577; other 2.

### Scene 5. Function `stratified_sample(df, target_n, opening_frac, seed)`: set-up
INPUT: a DataFrame of eligible polygons (attributes only). OUTPUT: the sampled rows with extra columns.
1. Create a random generator `np.random.default_rng(seed)` and copy the frame.
2. Add `cover_grp` (Scene 4) and `age_grp` (Scene 3).
3. Add `bec_grp`: BEC_ZONE_CODE with missing -> "UNK", stripped and upper-cased. Keep only the 12 most frequent zones, and rename all others to "OTHER".
4. Add `is_opening` = OPENING_IND equals "Y" (a clearcut, burn or other disturbed opening).
5. Add `stratum` = bec_grp + "|" + cover_grp + "|" + age_grp, for example "SBS|TC|mature_31_100".
6. Quotas. `n_open_target = min(round(target_n x opening_frac), number of openings available)`. With 50,000 and 0.35 that is 17,500. `n_undist_target = target_n - n_open_target` = 32,500.
HOST B: "Why oversample openings?"
HOST A: "Openings are rare, but they carry the change signal. A uniform sample would hold too few of them for the model to learn disturbance."

### Scene 6. Nested function `alloc_proportional_min(sub, quota)`
INPUT: a subset (openings only, or undisturbed only) and its quota. OUTPUT: the chosen rows.
Step by step:
1. If the subset has no more rows than the quota, return all of it.
2. `vc` = number of rows per stratum. weights = square root of each count. raw = weights / sum(weights) x quota.
3. take = floor(raw), then capped at the stratum's size.
4. Remainder `rem = quota - sum(take)`. Visit strata in order of largest fractional part (`raw - take`) and add 1 where the stratum still has spare rows, until `rem` is 0.
5. If a remainder is still left (some strata were capped), loop over all strata adding 1 wherever capacity exists, until the quota is met or no capacity remains.
6. For each stratum with take > 0, draw that many rows at random without replacement using the generator. Concatenate.
WORKED EXAMPLE (show on screen): quota = 10, three strata with sizes 100, 25 and 4.
- sqrt -> 10, 5, 2. Sum = 17.
- raw = 5.88, 2.94, 1.18. floor -> 5, 2, 1. Total 8, so rem = 2.
- Fractional parts: 0.88, 0.94, 0.18. The two largest are stratum 2 and stratum 1, so they each get +1.
- Final take = 6, 3, 1. Total 10.
- Compare with plain proportional allocation: 7.8, 1.9, 0.3. The square root gives the small strata a larger share.
HOST B: "So rare strata are over-represented relative to their size?"
HOST A: "Yes, deliberately dampened. Not equal shares, not proportional shares, something in between."

### Scene 7. End of `stratified_sample`
1. `s_open = alloc_proportional_min(df[df.is_opening], n_open_target)`.
2. `s_undist = alloc_proportional_min(df[~df.is_opening], n_undist_target)`.
3. Concatenate and return. The result has the original attributes plus cover_grp, age_grp, bec_grp, is_opening, stratum.
OUTPUT SHAPE: 50,000 rows (17,500 opening + 32,500 undisturbed), the same column set plus the 5 new columns, and the `fid` column carried through.

### Scene 8. Function `assign_spatial_splits(df, block_m, seed)`
INPUT: the sampled rows with `x_3005` and `y_3005`. OUTPUT: the same rows plus `spatial_block` and `split`.
1. For each point compute block indices bx = floor(x / block_m) and by = floor(y / block_m). Default block_m = 50,000 m.
2. `spatial_block` = "bx_by" as text.
   Worked example: x = 1,234,567 and y = 987,654 -> bx = floor(24.69) = 24 and by = floor(19.75) = 19 -> block "24_19".
3. Sort the unique blocks, then shuffle them with the seeded generator (`rng.permutation`).
4. n_test = round(15% of the number of blocks) (at least 1). n_val = the same. The first n_test blocks of the shuffled list are test, the next n_val are val, the rest are train. With 440 blocks: 66 test, 66 val, 308 train.
5. The inner helper `lab(b)` returns "test", "val" or "train" for a block, and every point gets its block's label.
RESULT: 34,112 train (68.2%), 7,789 val (15.6%), 8,099 test (16.2%). The point counts differ from 70/15/15 because blocks hold different numbers of points. No block appears in two splits.
HOST A: "Randomising points would put neighbours in both train and test. Neighbouring pixels are nearly identical, so the test score would be inflated. Whole blocks stop that."

### Scene 9. `main()`, part 1: arguments, extraction and the attribute-only read
1. Arguments and defaults: `--vri-root data/veletation-new`, `--out-dir vegetationtraining`, `--anchor-year 2012`, `--n-samples 50000`, `--opening-frac 0.35`, `--block-m 50000`, `--min-area-ha 1.0`, `--seed 42`.
2. Create the output folder. Start a timer.
3. `find_r1_zip` (Scene 2) locates the archive. It is extracted into a temporary directory (so reads are fast and nothing is left on disk afterwards).
4. Find the first layer name with `pyogrio.list_layers` and read its metadata with `read_info`. Build `avail` (Scene 1).
5. PASS 1: `pyogrio.raw.read(..., columns=avail, read_geometry=False, return_fids=True)`. Geometry is skipped, so it is quick and uses little memory. The columns become a DataFrame, and the row ids go into `df["fid"]`.
VISUAL: Table labelled "all 2012 polygons: attributes only + fid".

### Scene 10. `main()`, part 2: eligibility filter and the stratified draw
1. `area = POLYGON_AREA` as numeric. `l2` = BCLCS_LEVEL_2 cleaned.
2. keep = area >= 1 ha AND l2 in {T, N, W, L}. Reason: a 30 m Landsat pixel (0.09 ha) must sit inside the polygon, and only valid land-cover classes are useful.
3. `df_filt` = the kept rows, index reset. Print the count.
4. Call `stratified_sample(df_filt, n_samples, opening_frac, seed)` (Scenes 5-7) and print the number of openings.
OUTPUT: `sampled`, 50,000 rows, still without coordinates.

### Scene 11. `main()`, part 3: pass 2, the geometry of the chosen rows
VISUAL: A polygon with its representative point, compared to a centroid falling outside a crescent-shaped polygon.
1. `sampled_fids` = the sorted list of the sampled `fid` values.
2. Loop in chunks of 1,000 fids (to avoid database limits on long IN lists). Each chunk is read with `read_geometry=True, columns=[]`, so no attributes this time.
3. `from_wkb` decodes the geometry. For each non-empty geometry, `representative_point()` gives a point guaranteed to lie inside the polygon (a centroid can fall outside for L-shaped or crescent polygons).
4. Store the point's x and y in two dictionaries keyed by fid. Print progress every 10 chunks.
5. The temporary directory is deleted when the `with` block ends.
HOST B: "Why read geometry twice?"
HOST A: "Geometry is the expensive part. Reading it for all polygons would take a lot of memory and time. We read it only for the 50,000 we kept."

### Scene 12. `main()`, part 4: coordinates, ids, splits, column order and files
1. Map the dictionaries onto `sampled`: `x_3005`, `y_3005`. Drop rows that have no coordinates and reset the index.
2. `Transformer.from_crs("EPSG:3005", "EPSG:4326", always_xy=True)` converts to `lon`, `lat` (needed by Google Earth Engine later).
3. Add `anchor_year` (2012). Add `sample_id` = 0 to N-1 (int64). This is the key all later tables use.
4. Call `assign_spatial_splits` (Scene 8), which adds `spatial_block` and `split`.
5. Reorder columns: first `sample_id, split, spatial_block, anchor_year, lon, lat, x_3005, y_3005, bec_grp, cover_grp, age_grp, is_opening`; then all remaining columns, except `fid` and `stratum`, which are dropped.
6. Write `sample_50k_polygons.parquet` and `sample_50k_polygons.csv`.
VISUAL: The final table's header with the first 12 columns highlighted.

### Scene 13. `main()`, part 5: the summary file, the recap and the limits
1. `split_summary.json` records: anchor_year, n_samples, min_area_ha, opening_frac_target, opening_count (17,500), spatial_block_m, n_spatial_blocks (440), and the counts by split, cover group, BEC zone and age group, plus the elapsed time.
2. The script prints the JSON and the parquet size, and returns 0. `raise SystemExit(main())` makes that the exit code.
3. RECAP card, in order: find the zip -> unzip -> attributes only -> filter (>= 1 ha, T/N/W/L) -> group columns (BEC top 12, cover, age, opening) -> strata -> quotas (17,500 / 32,500) -> square-root allocation -> random draw -> geometry for the 50,000 -> representative points -> lon/lat -> sample_id -> 50 km block split -> save.
4. HOW TO RUN: `python vegetationtraining/build_50k_sample.py` with pyogrio installed. Same inputs and the same seed give the same sample.
5. LIMITS to mention: (a) The sample is drawn from 2012 polygons, so later years are matched by location, not by polygon identity. (b) The module docstring mentions a labels file, but this script does not write it. Labels are produced by a separate script (`extract_vri_labels.py`). (c) The sample size per split depends on how many points fall in each block, so the split is close to, but not exactly, 70/15/15.
