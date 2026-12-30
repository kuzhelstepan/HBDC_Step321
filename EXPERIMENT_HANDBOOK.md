# BC VRI Hindcasting Experiment Handbook

## Train, backtest, and generate historic vegetation data with a VRI-like structure (1984–2001)

This handbook explains how to use the datasets already built in `vegetationtraining/` to:

1. Train a model that predicts VRI stand attributes from Landsat.
2. **Backtest** that model strictly backwards in time (e.g. train on 2012–2022, predict 2002–2011).
3. **Hindcast** VRI-like vegetation records for **1984–2001** for the 50k sample polygons.
4. Apply the same trained model around the **2,280 salmon census sites** to create historic vegetation features aligned with your existing salmon-site VRI summaries.

> **Important scope note:** the output is a *VRI-like reconstruction*, not an official BC VRI product. It cannot recover exact old-growth ages, exact species composition, or timber volume after optical saturation. Report it as modeled/hindcast vegetation data with uncertainty and QA flags.

---

## 1. Inputs you already have

All paths below are relative to `/Users/Volodymyr_Kuzhel/stepan/bigdataproject` unless stated otherwise.

| File | Shape / coverage | Purpose |
|---|---:|---|
| `vegetationtraining/sample_50k_polygons.parquet` | 50,000 rows | One representative point per sampled BC polygon. Columns include `sample_id`, `split`, `spatial_block`, `lon`, `lat`, `x_3005`, `y_3005`, stratum columns (`bec_grp`, `cover_grp`, `age_grp`, `is_opening`), and the 2012 anchor VRI attributes. |
| `vegetationtraining/vri_labels_2002_2024.parquet` | 1,150,000 rows | VRI labels at each sample point for 2002–2024 (50,000 × 23). Includes `matched`, land-cover fields, species fields, stand metrics, `ref_year`, `projected_date`, `ref_year_num`, and `is_ref_year_updated`. |
| `vegetationtraining/landsat_features_1984_2024.parquet` | 2,050,000 rows | Annual Landsat C2 L2 June–September median features for 1984–2024 (50,000 × 41). Columns: `blue`, `green`, `red`, `nir`, `swir1`, `swir2`, `ndvi`, `nbr`, `ndmi`, `tcb`, `tcg`, `tcw`, `clear_obs_count`, `sensor_group`. |
| `vegetationtraining/chips/<year>/<sample_id>.tif` | Optional image chips | 32×32 px (`960×960 m`), EPSG:3005, int16 6-band SR GeoTIFFs (scaled ×10,000) for 2,500 polygons × 41 years. Use these only if you switch from tabular features to a CNN/vision model. |
| `data/vegetation-new/vri_site_summary_all_years.parquet` | 52,440 rows | Separate salmon-site dataset: 2,280 sites × 23 years (2002–2024), with `gfe_id`-level aggregated VRI summaries. Use this later to join hindcast features to salmon/site-years. |

### Spatial splits already assigned (do not re-randomize)

From `vegetationtraining/split_summary.json`:

| Split | Polygons | Use |
|---|---:|---|
| `train` | 34,112 | Model fitting |
| `val` | 7,789 | Early stopping / threshold and hyperparameter selection |
| `test` | 8,099 | Final evaluation only |

These splits use **440 non-overlapping 50 km × 50 km blocks in EPSG:3005**, so neighboring polygons do not leak across splits. Join `sample_id` → `split` from `sample_50k_polygons.parquet` whenever you merge tables.

---

## 2. Experimental design at a glance

The recommended experiment has **two linked tasks**:

### Task A — Spectral-only temporal prediction

Predict a VRI attribute at year `target_year` from Landsat features in a window around that year.

```text
Features (one row per sample_id × target_year):
  Landsat features at target_year
  + optional means/differences over [target_year-2, target_year+2]
  + clear_obs_count and sensor_group
Target:
  VRI label at target_year
```

Use Task A to estimate how much information is in Landsat alone.

### Task B — Anchor-aware hindcast (primary production mode)

Predict a VRI attribute at an earlier year using:

```text
Landsat features at target_year
+ Landsat trend between target_year and the anchor year
+ known VRI anchor attributes from the anchor year
+ elapsed years = anchor_year - target_year
```

Example: predict 1995 using 1995 Landsat + the change from 1995 → 2012 + known 2012 VRI.

For undisturbed polygons, the anchor is powerful information. For disturbed polygons, the anchor can be misleading if a harvest/fire occurred between the target year and the anchor year, so disturbance/change features and a disturbance classifier are essential.

### Evaluation protocol

1. **Spatial generalization:** keep the supplied `train/val/test` block split unchanged.
2. **Temporal backtest (primary validation):**
   - Train on years **2012–2022**.
   - Validate hyperparameters on `val` split.
   - Backtest strictly backwards on **2002–2011** using `test` polygons.
   - Compare against the **naive persistence baseline**: copy 2012 VRI backwards and only subtract elapsed years from age.
3. **Forward sanity check (optional):** train through 2022 and evaluate on **2023–2024**.
4. **Report disturbed vs. undisturbed performance separately.** Aggregate accuracy hides the main hindcast risk.

---

## 3. Data preparation

### 3.1 Load and join the three core tables

```python
import numpy as np
import pandas as pd

vt = "vegetationtraining"

sample = pd.read_parquet(f"{vt}/sample_50k_polygons.parquet")
labels = pd.read_parquet(f"{vt}/vri_labels_2002_2024.parquet")
landsat = pd.read_parquet(f"{vt}/landsat_features_1984_2024.parquet")

print(sample.shape)    # (50000, 35)
print(labels.shape)    # (1150000, 27)
print(landsat.shape)   # (2050000, 16)
```

### 3.2 Recommended targets

Start with a small, defensible target set rather than every VRI column:

| Target group | VRI columns | Model type | Notes |
|---|---|---|---|
| Land cover | `bclcs_l2` (`T`, `N`, `W`, `L`) | Multiclass classification | Strongest expected signal. |
| Detailed dominant cover | `bclcs_l4` (`TC`, `TB`, `TM`, etc.) | Multiclass classification | Evaluate conifer/broadleaf/mixed separately. |
| Disturbance/opening | `opening_ind == 'Y'` | Binary classification | Use for QA and disturbed/undisturbed stratification. |
| Crown closure | `crown_closure` | Regression | Expected to work comparatively well. |
| Height | `proj_height_1` | Regression | Expect saturation in dense old growth. |
| Basal area | `basal_area` | Regression | Moderate feasibility. |
| Live volume | `live_stand_vol_125` | Regression | Prefer the stand-total field; use species volumes only for composition checks. |
| Dead stems | `dead_stems` | Regression (or hurdle: presence + amount) | Expect many zeros and skew; report separately. |
| Species composition | `sp_cd_1`, `sp_pct_1`, `sp_cd_2`, `sp_pct_2` | Classification + share regression | Treat exact species as low-feasibility from 30 m Landsat alone. Anchor-aware mode can rank broad groups better. |

Do **not** initially train models for exact old-growth age (`proj_age_1 > 100`) as a precise regression target. Treat age as a secondary/baseline-adjusted output and audit it by age class.

### 3.3 Handling `REFERENCE_YEAR` lag (required)

VRI annual files are not all fresh measurements. In the labels table:

- `matched == True` for **1,143,694 / 1,150,000** sample-years.
- only **6.848%** of rows are flagged `is_ref_year_updated == True`.

That flag means the numeric reference year increased relative to the previous available year for that sample point. It is a useful audit field, not proof of a new field survey.

Recommended label-quality tiers:

```python
labels["label_tier"] = "projected_or_unknown"
labels.loc[labels["is_ref_year_updated"], "label_tier"] = "ref_year_advanced"
labels.loc[labels["ref_year_num"].isna(), "label_tier"] = "missing_ref_year"
```

Use these tiers in three ways:

1. **Primary training:** use all matched labels, but include `ref_year_num`, `years_since_ref = year - ref_year_num`, and `is_ref_year_updated` as diagnostic/QA fields.
2. **Sensitivity training:** repeat the main model using only `is_ref_year_updated == True` rows (much smaller; check stability).
3. **Evaluation:** report metrics for `is_ref_year_updated` and non-updated rows separately. If performance collapses on updated rows, the model may be learning projection behavior rather than observable vegetation change.

Never use a future label to construct a feature for an earlier prediction year except in the explicitly defined anchor task, where the anchor year is known and the backtest respects the same information boundary.

### 3.4 Build an analysis table

Start from labels, then join sample metadata and Landsat features on `(sample_id, year)`.

```python
features = [
    "blue", "green", "red", "nir", "swir1", "swir2",
    "ndvi", "nbr", "ndmi", "tcb", "tcg", "tcw",
    "clear_obs_count",
]

df = (
    labels
    .merge(
        sample[
            [
                "sample_id", "split", "spatial_block", "lon", "lat",
                "x_3005", "y_3005", "bec_grp", "cover_grp", "age_grp", "is_opening",
            ]
        ],
        on="sample_id",
        how="left",
        validate="many_to_one",
    )
    .merge(
        landsat[["sample_id", "year", *features, "sensor_group"]],
        on=["sample_id", "year"],
        how="left",
        validate="one_to_one",
    )
)

df["opening_flag"] = df["opening_ind"].fillna("").astype(str).str.upper().eq("Y")
df["years_since_ref"] = df["year"] - df["ref_year_num"]

# Keep a model-ready subset first; expand deliberately, not implicitly.
model_df = df[df["matched"]].copy()
print(model_df.shape)
print(model_df.groupby("split").size())
```

### 3.5 Add temporal window features (leakage-safe)

For a prediction at year `t`, use Landsat years in `[t-2, t+2]` only. Do not use future VRI labels as features. For the anchor task, Landsat between `t` and the anchor year is the intended change window.

```python
landsat_sorted = landsat.sort_values(["sample_id", "year"]).copy()

window_parts = []
for offset in (-2, -1, 0, 1, 2):
    part = landsat_sorted[["sample_id", "year", *features]].copy()
    part["year"] = part["year"] - offset  # row now aligns landsat year = target_year + offset
    part = part.add_suffix(f"_m{abs(offset)}" if offset < 0 else f"_p{offset}" if offset > 0 else "_0")
    part = part.rename(columns={
        f"sample_id_m{abs(offset)}" if offset < 0 else f"sample_id_p{offset}" if offset > 0 else "sample_id_0": "sample_id",
    })
    window_parts.append(part)

# The suffix approach above is intentionally compact for a handbook;
# in a script, rename explicitly to avoid collisions.
```

A clearer production pattern is to build lag/lead features with explicit names:

```python
base = landsat_sorted.set_index(["sample_id", "year"])

feature_frames = [model_df[["sample_id", "year"]].copy()]
for lag in (-2, -1, 0, 1, 2):
    shifted = landsat_sorted.copy()
    shifted["year"] = shifted["year"] - lag
    shifted = shifted.rename(columns={c: f"{c}_{lag:+d}" for c in features})
    feature_frames.append(shifted[["sample_id", "year", *[f"{c}_{lag:+d}" for c in features]]])

for i in range(1, len(feature_frames)):
    feature_frames[0] = feature_frames[0].merge(
        feature_frames[i], on=["sample_id", "year"], how="left", validate="one_to_one"
    )

window_df = feature_frames[0]
model_df = model_df.merge(window_df, on=["sample_id", "year"], how="left", validate="one_to_one")
```

Then add simple change features over the window:

```python
for c in ["ndvi", "nbr", "ndmi", "nir", "swir1", "swir2"]:
    model_df[f"{c}_change_p2_m2"] = model_df[f"{c}_+2"] - model_df[f"{c}_-2"]
    model_df[f"{c}_range"] = model_df[[f"{c}_-2", f"{c}_-1", f"{c}_0", f"{c}_+1", f"{c}_+2"]].max(axis=1) - \
                             model_df[[f"{c}_-2", f"{c}_-1", f"{c}_0", f"{c}_+1", f"{c}_+2"]].min(axis=1)
```

### 3.6 Build anchor features for hindcasting

For each polygon, choose an anchor year (for example `2012` for the main backtest, or `2002` for production hindcast to 1984–2001). The anchor VRI row comes from `vri_labels_2002_2024.parquet`; anchor Landsat comes from the same year in `landsat_features_1984_2024.parquet`.

```python
anchor_year = 2012

anchor_vri = labels[labels["year"].eq(anchor_year)].add_suffix("_anchor")
anchor_vri = anchor_vri.rename(columns={"sample_id_anchor": "sample_id"})

anchor_landsat = landsat[landsat["year"].eq(anchor_year)].add_suffix("_anchor")
anchor_landsat = anchor_landsat.rename(columns={"sample_id_anchor": "sample_id"})

hindcast_df = (
    model_df
    .merge(anchor_vri, on="sample_id", how="left", validate="many_to_one")
    .merge(anchor_landsat, on="sample_id", how="left", validate="many_to_one")
)
hindcast_df["anchor_delta_years"] = anchor_year - hindcast_df["year"]

for c in ["ndvi", "nbr", "ndmi"]:
    hindcast_df[f"{c}_anchor_minus_target"] = hindcast_df[f"{c}_anchor"] - hindcast_df[f"{c}_0"]
```

**Anti-leakage rule:** when backtesting target years `2002–2011` with a `2012` anchor, that is legitimate because the task is explicitly *hindcasting from a known later inventory*. Do not use VRI labels from intermediate target years as features in that backtest.

---

## 4. Baseline models to run first

Always establish baselines before tuning a complex model.

### 4.1 Naive persistence / age-adjustment baseline

For each polygon and target year `t`:

```python
baseline = labels[labels["year"].eq(2012)][
    ["sample_id", "bclcs_l2", "bclcs_l4", "crown_closure", "proj_height_1", "proj_age_1", "basal_area"]
].copy()
baseline = baseline.add_suffix("_2012").rename(columns={"sample_id_2012": "sample_id"})

backtest = model_df[model_df["year"].between(2002, 2011)].merge(
    baseline, on="sample_id", how="left", validate="many_to_one"
)
backtest["age_naive"] = backtest["proj_age_1_2012"] - (2012 - backtest["year"])
backtest["age_naive"] = backtest["age_naive"].clip(lower=0)
```

Compare the ML model against this baseline. A model that cannot beat persistence + age rollback on undisturbed polygons is not ready for production hindcast.

### 4.2 LightGBM tabular model (recommended first ML model)

Install if needed:

```bash
cd /Users/Volodymyr_Kuzhel/stepan/bigdataproject
.venv/bin/python -m pip install lightgbm scikit-learn
```

Example regression for crown closure:

```python
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

TARGET = "crown_closure"
X_COLS = [c for c in hindcast_df.columns if c.endswith(("_0", "_anchor", "_change_p2_m2", "_range")) or c in features]

train = hindcast_df[
    hindcast_df["split"].eq("train")
    & hindcast_df["year"].between(2012, 2022)
    & hindcast_df[TARGET].notna()
]
val = hindcast_df[
    hindcast_df["split"].eq("val")
    & hindcast_df["year"].between(2012, 2022)
    & hindcast_df[TARGET].notna()
]
test_back = hindcast_df[
    hindcast_df["split"].eq("test")
    & hindcast_df["year"].between(2002, 2011)
    & hindcast_df[TARGET].notna()
]

model = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=800,
    learning_rate=0.04,
    num_leaves=63,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
)
model.fit(train[X_COLS], train[TARGET], eval_set=[(val[X_COLS], val[TARGET])], eval_metric="mae")

for name, part in [("val 2012-2022", val), ("test backtest 2002-2011", test_back)]:
    pred = model.predict(part[X_COLS])
    mae = mean_absolute_error(part[TARGET], pred)
    rmse = mean_squared_error(part[TARGET], pred) ** 0.5
    print(name, f"MAE={mae:.2f} RMSE={rmse:.2f} n={len(part):,}")
```

For classification (`bclcs_l2`, `bclcs_l4`, species group, opening flag), switch to `LGBMClassifier` and report balanced accuracy, macro-F1, and per-class precision/recall.

### 4.3 Optional image-chip model

Only use `vegetationtraining/chips/` if the tabular model plateaus and you specifically want spatial texture/context:

- Input: `32×32×6` int16 GeoTIFF chips (divide by `10,000` to recover reflectance).
- Pair each chip with the same `(sample_id, year)` VRI label.
- Keep the same spatial `split` and the same temporal backtest design.
- Expect much higher I/O and training cost; do not start here.

---

## 5. Validation and acceptance gates

Do not generate production hindcasts until these checks pass.

### 5.1 Required evaluations

| Check | Population | Minimum reporting |
|---|---|---|
| Spatial generalization | `val` split, 2012–2022 | Overall + by BEC zone, cover group, age group |
| Temporal backtest | `test` split, predict 2002–2011 from 2012 anchor | Overall + disturbed vs. undisturbed |
| Reference-year sensitivity | `is_ref_year_updated` true vs. false | Metrics separately |
| Naive baseline comparison | Same backtest rows | MAE/RMSE or F1 gain over persistence + age rollback |
| Calibration / plausibility | Predicted distributions by year | No impossible values; no abrupt province-wide jumps |

### 5.2 Suggested acceptance criteria

Tune thresholds to your project, but a reasonable first gate is:

- Land-cover macro-F1 on the temporal backtest **beats naive persistence by at least 0.03**.
- Crown-closure MAE on the temporal backtest is **no worse than persistence**, and improves on disturbed polygons.
- Height/basal-area/volume predictions are clipped to observed VRI ranges and show no systematic bias by BEC zone greater than your pre-registered tolerance.
- Every output row has QA fields (`matched`, `clear_obs_count`, `model_version`, `anchor_year`, uncertainty proxy where available).

If the model fails the backtest, do not hindcast to 1984. Instead, improve features/label tiers or narrow the claim to disturbance timing and land cover.

---

## 6. Generate historic VRI-like data for 1984–2001

### 6.1 Production inference table for the 50k polygons

For each `sample_id` and each hindcast year `1984–2001`, create one row:

```python
hindcast_years = range(1984, 2002)
anchor_year = 2002  # earliest real VRI label year; use 2012 only for the backtest experiment

# Landsat rows to predict
targets = sample[["sample_id", "split", "spatial_block", "lon", "lat", "x_3005", "y_3005"]].copy()
targets = targets.assign(year=list(hindcast_years)).explode("year")
targets["year"] = targets["year"].astype(int)

# Attach Landsat at target year + window features (same code as §3.5)
# Attach anchor VRI + anchor Landsat from 2002 (same code as §3.6, anchor_year=2002)

# Predict with the final model trained on the accepted configuration
targets["bclcs_l2_pred"] = model_l2.predict(targets[X_COLS])
targets["bclcs_l4_pred"] = model_l4.predict(targets[X_COLS])
targets["crown_closure_pred"] = model_cc.predict(targets[X_COLS])
targets["proj_height_1_pred"] = model_h.predict(targets[X_COLS])
targets["basal_area_pred"] = model_ba.predict(targets[X_COLS])
targets["live_stand_vol_125_pred"] = model_vol.predict(targets[X_COLS])
targets["opening_flag_pred"] = model_open.predict(targets[X_COLS])
```

### 6.2 Undisturbed rollback rules (apply after ML, with care)

For polygons classified as undisturbed between target year and anchor year:

```python
undisturbed = targets["opening_flag_pred"] == 0
targets.loc[undisturbed, "proj_age_1_hindcast"] = (
    targets.loc[undisturbed, "proj_age_1_anchor"] - (anchor_year - targets.loc[undisturbed, "year"])
).clip(lower=0)
```

Keep the species anchor from the earliest reliable VRI year for undisturbed polygons unless the model provides a clearly better validated species-group prediction. Do not invent exact species percentages when the backtest shows low feasibility.

### 6.3 Output schema (VRI-like)

Save one row per `sample_id × year` with both predictions and provenance:

```python
output_cols = [
    "sample_id", "year", "split", "spatial_block", "lon", "lat", "x_3005", "y_3005",
    "anchor_year", "bec_zone_pred_or_anchor", "bclcs_l1_pred", "bclcs_l2_pred", "bclcs_l4_pred",
    "opening_flag_pred", "sp_cd_1_anchor_or_pred", "sp_pct_1_anchor_or_pred",
    "sp_cd_2_anchor_or_pred", "sp_pct_2_anchor_or_pred",
    "proj_age_1_hindcast", "proj_height_1_pred", "crown_closure_pred",
    "basal_area_pred", "site_index_anchor", "live_stems_pred", "dead_stems_pred",
    "live_stand_vol_125_pred", "dead_stand_vol_125_pred",
    "clear_obs_count", "sensor_group", "model_version", "qa_flag",
]
hindcast_50k = targets[output_cols].sort_values(["sample_id", "year"])
hindcast_50k.to_parquet("vegetationtraining/hindcast_vri_like_1984_2001.parquet", index=False)
hindcast_50k.to_csv("vegetationtraining/hindcast_vri_like_1984_2001.csv", index=False)
```

Recommended `qa_flag` values:

- `ok` — matched Landsat composite with adequate clear observations and plausible prediction.
- `low_clear_obs` — `clear_obs_count` below your threshold (for example `< 2`).
- `disturbance_uncertain` — opening probability near 0.5 or conflicting change signals.
- `anchor_mismatch` — anchor VRI missing or unmatched.
- `extrapolation_old_growth` — predicted/anchor age in the range where optical saturation is expected.

### 6.4 Apply the model at salmon sites

The 50k-polygon model learns the Landsat → VRI mapping. To create historic vegetation features for the salmon sites:

1. Use site coordinates from `data/vegetation-new/vri_site_summary_all_years.parquet` (or `cleandata/rivers.parquet` for `gfe_id`, `waterbody`, `area`, `lat`, `lon`).
2. Join each `gfe_id` to the known `2002` site-summary anchor (or a chosen anchor year used consistently in validation).
3. Attach Landsat features for `1984–2001` at the site point — note: the current `landsat_features_1984_2024.parquet` is for the 50k sample points, so you will need a small additional Earth Engine extraction for the 2,280 salmon site points if site-level values are required.
4. Run the accepted models and write:

```text
vegetationtraining/hindcast_salmon_sites_1984_2001.parquet
columns: gfe_id, year, waterbody, area, lat, lon,
         bclcs_l2_pred, bclcs_l4_pred, crown_closure_pred,
         proj_height_1_pred, basal_area_pred, live_stand_vol_125_pred,
         opening_flag_pred, clear_obs_count, sensor_group, qa_flag
```

5. Join by `(gfe_id, year)` to `cleandata/salmon_clean.parquet` only after QA gates pass.

---

## 7. Reproducibility and runbook

### Environment

```bash
cd /Users/Volodymyr_Kuzhel/stepan/bigdataproject
.venv/bin/python -m pip install lightgbm scikit-learn pyarrow
```

### Rebuild tabular inputs (only if needed)

```bash
# 50k stratified sample (anchor year 2012)
PYTHONPATH=/tmp/vri_pyogrio .venv/bin/python -u vegetationtraining/build_50k_sample.py

# VRI labels 2002-2024 at the 50k points
PYTHONPATH=/tmp/vri_pyogrio .venv/bin/python -u vegetationtraining/extract_vri_labels.py --years 2002-2024

# Landsat features 1984-2024 at the 50k points
.venv/bin/python -u vegetationtraining/extract_landsat_features.py --years 1984-2024
```

### Experiment log template

Record for every run:

```text
Experiment ID:
Date:
Git commit / script version:
Anchor year:
Training years:
Validation years:
Backtest years:
Split definition:
Label tier filter (all matched / is_ref_year_updated only):
Features:
Targets:
Model + hyperparameters:
Baseline metrics:
Model metrics (overall / undisturbed / disturbed):
Failure modes by BEC zone / cover / age:
Decision: accept / revise / reject for hindcast
```

### Common failure modes to inspect

- **Optical saturation:** height/volume predictions flatten for dense old growth.
- **SLC-off artifacts:** Landsat 7 gaps after May 2003 if compositing is too narrow.
- **Phenology mismatch:** June–September medians can hide early/late-season disturbance timing.
- **Polygon-boundary mismatch:** representative-point sampling avoids mixed pixels but does not represent whole-polygon averages.
- **Projection leakage:** metrics look excellent on projected rows but poor on `is_ref_year_updated` rows.
- **Disturbance timing errors:** correct that a disturbance happened, wrong year or wrong pre-disturbance state.

---

## 8. Minimal end-to-end checklist

- [ ] Load `sample_50k_polygons.parquet`, `vri_labels_2002_2024.parquet`, and `landsat_features_1984_2024.parquet`.
- [ ] Verify `matched==True`, counts, and spatial split integrity.
- [ ] Build window features and anchor features without using future VRI labels.
- [ ] Train naive persistence + age-rollback baseline.
- [ ] Train LightGBM models for the chosen targets on `train` (2012–2022).
- [ ] Tune/check on `val` (2012–2022).
- [ ] Backtest on `test` polygons for 2002–2011 from the 2012 anchor.
- [ ] Report metrics overall, by disturbance flag, by label tier, and by BEC/cover/age strata.
- [ ] Only if gates pass: hindcast 1984–2001 for the 50k polygons.
- [ ] Extract Landsat features for the 2,280 salmon sites, run the accepted model, clip predictions to plausible VRI ranges, and attach QA flags.
- [ ] Save predictions with model version, anchor year, sensor group, and clear-observation counts.
- [ ] Archive the experiment log with metrics and failure-mode notes.

---

## 9. Running the experiment (start, pause, resume, status)

`vegetationtraining/run_experiment.py` runs the whole experiment as a restartable pipeline. Every unit of work (a target year, a model, a hindcast year) writes its output atomically and is recorded in `vegetationtraining/runs/<exp-id>/state.json`, so a pause, crash, reboot or `kill -9` loses at most the current unit. LightGBM training additionally checkpoints every 50 rounds and resumes from the last checkpoint.

All commands are run from `/Users/Volodymyr_Kuzhel/stepan/bigdataproject`. The default experiment id is `vri_hindcast_v1`; use `--exp-id` for others.

```bash
R=".venv/bin/python vegetationtraining/run_experiment.py"
```

### Start

```bash
# quick smoke test first (3,000 polygons, 60 rounds, three targets; about 1 minute)
$R run --exp-id smoke --max-polygons 3000 --rounds 60 --targets bclcs_l2,opening,crown_closure

# full experiment in the background (survives closing the terminal; uses caffeinate to prevent sleep)
$R run --background
```

Without `--background` the run stays in the foreground and logs to the terminal (Ctrl+C pauses it).

Config options (`--max-polygons`, `--rounds`, `--targets`, `--anchors-per-target`, `--threads`, `--seed`) are fixed when the run is first created. Re-running with different values is refused. To change them, use a new `--exp-id`, or edit `runs/<exp-id>/config.json` and `reset` from the affected stage. Targets: `bclcs_l2, opening, crown_closure, proj_height_1, basal_area, live_stand_vol_125` (default) plus optional `bclcs_l4`.

### Pause

```bash
$R pause --wait        # waits until the process has actually stopped
```

Or press Ctrl+C once in a foreground run, or `kill -TERM <pid>`. Pause takes effect at the next safe point. During model training that is the next boosting round, after a checkpoint is saved. A second Ctrl+C stops immediately; the current unit is redone on restart.

### Resume / restart

```bash
$R run --background    # same command as start; finished units are skipped
```

This is also the way to recover from a crash or reboot (`status` shows `INTERRUPTED`), or to retry a `FAILED` unit after fixing the cause. Only one process can run an experiment at a time (file lock).

### Check progress and status

```bash
$R status                  # state, % complete, current unit, ETA, per-stage table, last log lines
$R status --watch 10       # refresh every 10 s
$R status --json           # machine-readable
$R list                    # all experiments
tail -f vegetationtraining/runs/vri_hindcast_v1/run.log
```

States: `RUNNING`, `PAUSE REQUESTED`, `PAUSED`, `INTERRUPTED` (process died; `run` to resume), `FAILED` (traceback in `state.json` under the failed unit), `GATE_FAILED` (see below), `COMPLETED`. During training, `current:` shows the boosting round, for example `train/bclcs_l2  350/800 val multi_logloss=0.31`. The ETA uses the average time of finished units per stage, so it appears only after the first unit of a stage finishes and is a lower bound.

### Stages and outputs

| Stage | Units | Output (`runs/<exp-id>/`) |
|---|---|---|
| `audit` | 1 | `audit/audit.json` (split integrity, matched rate, ref-year lag, sensor NaN rates; fails the run on problems) |
| `prep` | 1 | `prep/` (cached arrays, category vocabularies, sample subset) |
| `pairs` | 1 per target year 2002-2023 | `pairs/pairs_t<year>.parquet` (target year, later anchor year, features, labels) |
| `baseline` | 1 per target | `baseline/<target>.json` (persistence metrics) |
| `train` | 1 per target | `train/<target>.txt` + `.meta.json` (trained on target years 2012-2023) |
| `evaluate` | 1 per target | `evaluate/<target>.json` (backtest on test polygons, target years 2002-2011) |
| `gate` | 1 | `gate/gate.json`, `report.md` |
| `final_train` | 1 per target | `final_train/` (retrained on all target years 2002-2023) |
| `hindcast` | 1 per year 1984-2001, plus `merge` | `hindcast/hindcast_vri_like_1984_2001.parquet` |

If the gate fails (section 5.2 criteria), the run stops as `GATE_FAILED` before `final_train` and no hindcast is produced. Read `report.md`, then either improve the setup (`reset`, below) or override deliberately with `$R run --force-gate`.

### Reset a stage

```bash
$R reset --from-stage train --yes     # deletes outputs of `train` and every later stage
```

Stage order: `audit, prep, pairs, baseline, train, evaluate, gate, final_train, hindcast`.

### How the runner differs from the code sketches in sections 3-6

- **Pair-based anchoring.** Training rows are `(sample, target year t, anchor year a > t)` with `delta = a - t` as a feature. The earlier sketch (2012 anchor, targets 2012-2022) gave training rows with the anchor equal to or before the target, which does not match the backtest or production setting. Backtest rows use anchors 2012-2024, so `delta` reaches 22 while training sees at most 12. The `delta_bucket` strata therefore show how far the model extrapolates.
- **No year, coordinate or 2012-stratum features.** `cover_grp`, `age_grp` and `is_opening` come from 2012 labels, so they are used only for stratified reporting.
- **Disturbance flag for reporting:** `disturbed` is 1 if the opening status differs between target and anchor, or the anchor age rolled back by `delta` is below 0.
- **Label vintage strata:** `survey_at_or_after_t` vs. `survey_before_t` (from `ref_year_num`), because the 2002-2011 labels are lagged projections (section 3.3).
- **Scope not implemented:** the salmon-site step (section 6.4) needs new Earth Engine extraction on point grids inside each 3 km box and is not part of the runner. Species and exact age are carried from the anchor, not predicted. The hindcast writes Parquet only (no CSV).
- The 50k sample is 35% openings and is not representative of BC. Report province-level claims by stratum.

---

## 10. Historical vegetation for the salmon sites and the repeated experiments

This section reproduces the 1984-2001 vegetation panel for the 2,280 salmon sites and the repeat of Experiments 1, 2, 3 and 3b on it. Run everything from `/Users/Volodymyr_Kuzhel/stepan/bigdataproject`. Outputs are described in `reports/salmon_vegetation_hindcast_summary_en.pdf`.

### 10.1 Models (run `vri_hindcast_v2`)

```bash
R=".venv/bin/python vegetationtraining/run_experiment.py"
$R run --exp-id vri_hindcast_v2 --force-gate --background    # 8 targets incl. cover detail (conifer/broadleaf/mixed) and age
```

`--force-gate` is needed because the land-cover gain over persistence (+0.022 macro-F1) is below the 0.03 threshold; all other checks pass (see `runs/vri_hindcast_v2/report.md`).

### 10.2 Site inputs

```bash
.venv/bin/python vegetationtraining/build_site_points.py                      # 5 x 5 points (600 m) in each 3 x 3 km summary box -> 57,000 points
S=vegetationtraining/salmon_sites
.venv/bin/python -u vegetationtraining/extract_landsat_features.py --sample $S/site_points.parquet --out-dir $S/landsat_tabular --years 1984-2013   # Earth Engine, about 2 min per year
PYTHONPATH=/tmp/vri_pyogrio .venv/bin/python -u vegetationtraining/extract_vri_labels.py --sample $S/site_points.parquet --out-dir $S --years 2002-2024  # about 4 min per year
.venv/bin/python build_climate_extended.py                                    # Daymet 1981-2024 -> cleandata/climate_features_1984_2024.parquet
```

Both extraction scripts are resumable per year; running them again with a wider year range only fills the missing years and recombines the table. Run them with distinct `--years` ranges in separate processes to parallelize, then run once more over the full range to rebuild the combined file.

### 10.3 Site run (restartable, same controls as section 9)

```bash
$R run --exp-id salmon_sites_v1 --set 'models_from="vri_hindcast_v2"' \
  --set 'sample_path="vegetationtraining/salmon_sites/site_points.parquet"' \
  --set 'labels_path="vegetationtraining/salmon_sites/vri_labels_2002_2024.parquet"' \
  --set 'landsat_path="vegetationtraining/salmon_sites/landsat_features_1984_2024.parquet"' \
  --set 'save_proba=true'
$R status --exp-id salmon_sites_v1
```

Stages: `prep`, `hindcast` (one unit per year 1984-2001, anchor 2002, models from `vri_hindcast_v2/final_train`), `sites` (`backtest`, `extend`). Pause, resume and reset work as in section 9; `--set` values are fixed when the run is created. Key outputs in `runs/salmon_sites_v1/sites/`:

| File | Content |
|---|---|
| `vri_site_summary_extended_1984_2024.parquet` | official summaries 2002-2024 (`source=observed`) plus 1984-2001 (`source=hindcast`) |
| `vri_site_summary_carried_1984_2024.parquet` | control: 1984-2001 filled with the official 2002 values (created by the snippet in the report appendix) |
| `site_backtest_summary.csv`, `calibration_choice.json` | site-level backtest on held-out sites and the chosen confidence threshold and shrinkage per variable |
| `grid_vs_official_agreement.csv`, `boundary_2001_2002.json` | how well the 25-point grid reproduces the official summaries, and the 2001 to 2002 jump |

How the hindcast values are produced: per grid point the models predict the 1984-2001 state from the 2002 VRI and Landsat; a point keeps its 2002 class unless the model is more than `tau` confident in another class; the change relative to the observed 2002 grid summary, multiplied by a shrinkage weight `lambda`, is added to the **official** 2002 site summary. `tau` and `lambda` are chosen per variable on sites with even `gfe_id` and scored on odd ones. For every cover share (forest, conifer, broadleaf, mixed, non-treed, water, land, openings) the backtest chose `lambda = 0`, so those variables are the 2002 official value carried back. Stand age, height, crown closure, basal area and volume carry modeled changes. Species, site index and stems are carried from 2002.

### 10.4 Repeating the experiments

The notebooks `salmon_vegetation_experiment_hindcast.ipynb` and `ocean_entry_experiment_hindcast.ipynb` are generated from the originals by `make_hindcast_notebooks.py` and `make_hindcast_ocean_notebook.py` (explicit, asserted substitutions). With `HIND_PANEL=official` they reproduce the original results byte for byte; the originals are untouched. `HIND_VARIANT=carried` selects the control panel.

```bash
# Experiments 3 and 3b (about 30 s each)
HIND_PANEL=extended EXP_OUT=reports/ocean_entry_experiment_hindcast .venv/bin/jupyter nbconvert --to notebook --execute --output executed_exp3.ipynb --output-dir reports/ocean_entry_experiment_hindcast ocean_entry_experiment_hindcast.ipynb
HIND_PANEL=extended HIND_VARIANT=carried EXP_OUT=reports/ocean_entry_experiment_carried .venv/bin/jupyter nbconvert --to notebook --execute --output executed_exp3.ipynb --output-dir reports/ocean_entry_experiment_carried ocean_entry_experiment_hindcast.ipynb

# Experiment 2 (about 30-60 min) and Experiment 1 (hours)
HIND_PANEL=extended EXP_SELECT=1 EXP_OUT=reports/experiment_hindcast EXP_THREADS=4 .venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output executed.ipynb --output-dir reports/experiment_hindcast salmon_vegetation_experiment_hindcast.ipynb
HIND_PANEL=extended EXP_SELECT=0 EXP_OUT=reports/experiment_all_rivers_hindcast EXP_THREADS=9 .venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output executed.ipynb --output-dir reports/experiment_all_rivers_hindcast salmon_vegetation_experiment_hindcast.ipynb
```

Add `HIND_VARIANT=carried EXP_OUT=reports/experiment_carried` with `EXP_SELECT=1` for the Experiment 2 control. The report is built with `.venv/bin/python build_hindcast_summary.py` (needs `tectonic`).

### 10.5 Cautions that apply to every result on the extended panel

- The official annual summaries are not a clean time series. The 2008 and 2012 files cover only about 60% of each site box, and mean forest cover rises from 42% (2002) to 62% (2024) mostly through inventory updates. A Landsat-based model cannot reproduce these changes, which is why cover shares are carried rather than modeled.
- Before 2002 the cover shares are constant by construction, so level outcomes averaged over 1984-2024 and changes measured from 1984-86 differ from the original ones mainly through the added constant years. Compare with the carried-flat control before reading any difference as new information.
- Site-level validation uses 2002-2012 targets from a 2013 anchor (shorter than the up-to-18-year hindcast distance).

---

## 11. Experiment 4: riparian greenness versus spawning density

A stream-edge test of Dennert (2023) (see `reports/riparian_greenness_experiment_en.pdf`). The protocol (hypotheses H1-H3, decision rule) is fixed in the header of `riparian_lib.py` and was written before any outcome was examined.

```bash
# 1. points: 16 per site at 60 and 120 m from the site coordinate
.venv/bin/python vegetationtraining/build_ring_points.py
S=vegetationtraining/salmon_sites
# 2. Landsat 1984-2024 at the ring points (about 2.5 min per year; split the years over processes to go faster)
.venv/bin/python -u vegetationtraining/extract_landsat_features.py --sample $S/ring_points.parquet --out-dir $S/ring/landsat_tabular --years 1984-2024
# 3. 3 km grid years beyond 2013 (the far-from-stream comparison)
.venv/bin/python -u vegetationtraining/extract_landsat_features.py --sample $S/site_points.parquet --out-dir $S/landsat_tabular --years 2014-2024
# 4. experiment (add --dry-run first: it scrambles outcomes within site to test the code), extras, report
.venv/bin/python run_riparian_experiment.py
.venv/bin/python riparian_extras.py
.venv/bin/python build_riparian_report.py
```

Outputs are in `reports/riparian_greenness_experiment/` (`results.csv`, `permutation.json`, `extras.json`, `panel.parquet`). `riparian_lib.py` contains the exposure construction, the fixed-effects regression with clustered standard errors and the circular-shift permutation test; both were validated on simulated outcomes with known effects.
