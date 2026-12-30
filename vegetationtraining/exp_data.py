"""Data stages: audit, prep (cached arrays), anchor-aware pair/feature construction."""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd

from exp_core import HERE, ROOT, RUNS_DIR, atomic_json, atomic_parquet

SAMPLE_PQ = HERE / "sample_50k_polygons.parquet"
LABELS_PQ = HERE / "vri_labels_2002_2024.parquet"
LANDSAT_PQ = HERE / "landsat_features_1984_2024.parquet"
SPLIT_JSON = HERE / "split_summary.json"

LS_Y0, LS_Y1 = 1984, 2024
LB_Y0, LB_Y1 = 2002, 2024
SPLIT_CODE = {"train": 0, "val": 1, "test": 2, "site": 3}

LANDSAT_BASE = ["blue", "green", "red", "nir", "swir1", "swir2", "ndvi", "nbr", "ndmi", "tcb", "tcg", "tcw"]
WINDOW_VARS = ["ndvi", "nbr", "ndmi", "nir", "swir1"]
LAGNAME = {-2: "m2", -1: "m1", 1: "p1", 2: "p2"}
LAB_NUM = ["crown_closure", "proj_height_1", "basal_area", "live_stand_vol_125", "proj_age_1",
           "site_index", "sp_pct_1", "sp_pct_2", "live_stems", "dead_stems", "ref_year_num"]
LAB_CAT = ["bclcs_l1", "bclcs_l2", "bclcs_l4", "bec_zone", "opening_ind", "sp_cd_1", "sp_cd_2"]

# categorical feature column -> category vocabulary key
CAT_FEATURES = {
    "sensor_group_0": "sensor_group", "sensor_group_a": "sensor_group",
    "an_bclcs_l1": "bclcs_l1", "an_bclcs_l2": "bclcs_l2", "an_bclcs_l4": "bclcs_l4",
    "an_bec_zone": "bec_zone", "an_opening_ind": "opening_ind",
    "an_sp_cd_1": "sp_cd_1", "an_sp_cd_2": "sp_cd_2",
}

# name -> (kind, target column in pairs, anchor/baseline column in pairs)
TARGETS = {
    "bclcs_l2": ("multiclass", "y_bclcs_l2", "an_bclcs_l2"),
    "bclcs_l4": ("multiclass", "y_bclcs_l4", "an_bclcs_l4"),
    "opening": ("binary", "y_opening_ind", "an_opening_ind"),
    "crown_closure": ("reg", "y_crown_closure", "an_crown_closure"),
    "proj_height_1": ("reg", "y_proj_height_1", "an_proj_height_1"),
    "basal_area": ("reg", "y_basal_area", "an_basal_area"),
    "live_stand_vol_125": ("reg", "y_live_stand_vol_125", "an_live_stand_vol_125"),
    "proj_age_1": ("reg", "y_proj_age_1", "an_age_rolled"),
}
CLASS_VOCAB = {"bclcs_l2": "bclcs_l2", "bclcs_l4": "bclcs_l4", "opening": "opening_ind"}
META_COLS = {"sidx", "sample_id", "split", "t", "a", "disturbed"}


def pair_years(cfg) -> range:
    lo = min(cfg["backtest_years"][0], cfg["final_years"][0], cfg["train_years"][0])
    hi = min(max(cfg["train_years"][1], cfg["final_years"][1]), LB_Y1 - 1)
    return range(lo, hi + 1)


# ---------------------------------------------------------------- audit
def unit_audit(run):
    s = pd.read_parquet(SAMPLE_PQ)
    lab = pd.read_parquet(LABELS_PQ)
    ls = pd.read_parquet(LANDSAT_PQ)
    out = {"shapes": {"sample": s.shape, "labels": lab.shape, "landsat": ls.shape}}
    problems = []
    if s.sample_id.duplicated().any():
        problems.append("duplicate sample_id in sample table")
    if lab.duplicated(["sample_id", "year"]).any() or ls.duplicated(["sample_id", "year"]).any():
        problems.append("duplicate (sample_id, year) rows")
    if len(lab) != len(s) * (LB_Y1 - LB_Y0 + 1):
        problems.append("labels table is not complete (sample x year)")
    if len(ls) != len(s) * (LS_Y1 - LS_Y0 + 1):
        problems.append("landsat table is not complete (sample x year)")
    counts = s.split.value_counts().to_dict()
    out["split_counts"] = counts
    expected = json.loads(SPLIT_JSON.read_text())["split_counts"]
    if counts != expected:
        problems.append(f"split counts {counts} != split_summary.json {expected}")
    blocks = s.groupby("spatial_block").split.nunique()
    out["blocks_in_multiple_splits"] = int((blocks > 1).sum())
    if (blocks > 1).any():
        problems.append("spatial blocks leak across splits")
    out["matched_rate"] = float(lab.matched.mean())
    out["landsat_nan_rate_by_sensor"] = ls.groupby("sensor_group").ndvi.apply(lambda x: float(x.isna().mean())).to_dict()
    out["clear_obs_mean_by_sensor"] = ls.groupby("sensor_group").clear_obs_count.mean().round(2).to_dict()
    g = lab.groupby("year")
    out["ref_year_median_by_year"] = g.ref_year_num.median().to_dict()
    out["ref_updated_share_by_year"] = g.is_ref_year_updated.mean().round(4).to_dict()
    piv = lab[lab.year.isin([2002, 2012, 2024])].pivot(index="sample_id", columns="year", values="opening_ind")
    out["opening_N_to_Y_2002_2024"] = int(((piv[2002] == "N") & (piv[2024] == "Y")).sum())
    out["opening_Y_to_N_2002_2024"] = int(((piv[2002] == "Y") & (piv[2024] == "N")).sum())
    out["problems"] = problems
    atomic_json(run.dir / "audit" / "audit.json", out)
    run.log(f"audit: matched={out['matched_rate']:.4f} N->Y={out['opening_N_to_Y_2002_2024']} problems={problems}")
    if problems:
        raise RuntimeError("audit failed: " + "; ".join(problems))


# ---------------------------------------------------------------- prep
def _clean_str(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.where(s != "", pd.NA)


def _input_paths(cfg):
    from pathlib import Path

    def p(v, default):
        return default if not v else (Path(v) if Path(v).is_absolute() else ROOT / v)

    return (p(cfg.get("sample_path"), SAMPLE_PQ), p(cfg.get("labels_path"), LABELS_PQ),
            p(cfg.get("landsat_path"), LANDSAT_PQ))


def unit_prep(run):
    cfg = run.cfg
    sp, lp, lsp = _input_paths(cfg)
    want = ["sample_id", "gfe_id", "split", "spatial_block", "lon", "lat", "x_3005", "y_3005",
            "bec_grp", "cover_grp", "age_grp", "is_opening"]
    import pyarrow.parquet as pq
    have = set(pq.read_schema(sp).names)
    samples = pd.read_parquet(sp, columns=[c for c in want if c in have])
    for c, default in (("split", "site"), ("spatial_block", "NA"), ("bec_grp", "NA"), ("cover_grp", "NA"),
                       ("age_grp", "NA"), ("is_opening", False)):
        if c not in samples:
            samples[c] = default
    if cfg["max_polygons"]:
        samples = samples.sample(n=int(cfg["max_polygons"]), random_state=cfg["seed"])
    samples = samples.sort_values("sample_id").reset_index(drop=True)
    samples["split_code"] = samples.split.map(SPLIT_CODE).astype("int8")
    n = len(samples)
    idx = pd.Index(samples.sample_id.to_numpy())
    flt = [("sample_id", "in", idx.tolist())] if cfg["max_polygons"] else None
    vocab_src = None
    if cfg.get("models_from"):
        vocab_src = json.loads((RUNS_DIR / cfg["models_from"] / "prep" / "categories.json").read_text())

    def vocab_for(name, values):
        if vocab_src is not None:
            return vocab_src[name]
        return ["N", "Y"] if name == "opening_ind" else sorted(values.dropna().unique().tolist())

    lab = pd.read_parquet(lp, filters=flt)
    lab = lab[lab.sample_id.isin(idx)]
    ny = LB_Y1 - LB_Y0 + 1
    pos, yr = idx.get_indexer(lab.sample_id.to_numpy()), lab.year.to_numpy() - LB_Y0
    ok = (pos >= 0) & (yr >= 0) & (yr < ny)
    pos, yr, lab = pos[ok], yr[ok], lab[ok]
    arrays, cats = {}, {}
    m = np.zeros((n, ny), bool)
    m[pos, yr] = lab.matched.to_numpy()
    arrays["matched"] = m
    u = np.zeros((n, ny), bool)
    u[pos, yr] = lab.is_ref_year_updated.to_numpy()
    arrays["is_ref_year_updated"] = u
    for v in LAB_NUM:
        a = np.full((n, ny), np.nan, np.float32)
        a[pos, yr] = lab[v].to_numpy(dtype=np.float32, na_value=np.nan)
        arrays[f"lab_{v}"] = a
    for c in LAB_CAT:
        s = _clean_str(lab[c])
        cats[c] = vocab_for(c, s)
        codes = pd.Categorical(s.astype(object).where(s.notna(), None), categories=cats[c]).codes
        a = np.full((n, ny), -1, np.int16)
        a[pos, yr] = codes
        arrays[f"labc_{c}"] = a
    run.log(f"prep: labels cover {int(m.sum()):,} matched of {n * ny:,} point-years")
    del lab

    ls = pd.read_parquet(lsp, filters=flt)
    ls = ls[ls.sample_id.isin(idx)]
    nl = LS_Y1 - LS_Y0 + 1
    pos, yr = idx.get_indexer(ls.sample_id.to_numpy()), ls.year.to_numpy() - LS_Y0
    ok = (pos >= 0) & (yr >= 0) & (yr < nl)
    pos, yr, ls = pos[ok], yr[ok], ls[ok]
    for v in LANDSAT_BASE + ["clear_obs_count"]:
        a = np.full((n, nl), np.nan, np.float32)
        a[pos, yr] = ls[v].to_numpy(dtype=np.float32, na_value=np.nan)
        arrays[f"lw_{v}"] = a
    sg = ls.sensor_group.astype("string")
    cats["sensor_group"] = vocab_for("sensor_group", sg)
    a = np.full((n, nl), -1, np.int8)
    a[pos, yr] = pd.Categorical(sg.astype(object), categories=cats["sensor_group"]).codes
    arrays["sens"] = a
    run.log(f"prep: landsat years {int(ls.year.min())}-{int(ls.year.max())}")

    out = run.dir / "prep"
    out.mkdir(parents=True, exist_ok=True)
    atomic_parquet(samples, out / "samples.parquet")
    atomic_json(out / "categories.json", cats)
    buf = out / "arrays.npz.tmp"
    with open(buf, "wb") as f:
        np.savez(f, **arrays)
    os.replace(buf, out / "arrays.npz")
    run.log(f"prep: {n} samples, {len(arrays)} arrays cached")


def load_prep(run):
    if run._data is None:
        z = np.load(run.dir / "prep" / "arrays.npz")
        D = {k: z[k] for k in z.files}
        samples = pd.read_parquet(run.dir / "prep" / "samples.parquet")
        cats = json.loads((run.dir / "prep" / "categories.json").read_text())
        run._data = (D, samples, cats)
    return run._data


# ---------------------------------------------------------------- features
def _nan(n):
    return np.full(n, np.nan, np.float32)


def build_features(run, ii: np.ndarray, t: int, aa: np.ndarray, with_targets: bool) -> pd.DataFrame:
    D, samples, _ = load_prep(run)
    n = len(ii)
    yrs = np.arange(LS_Y0, LS_Y1 + 1)
    f: dict[str, np.ndarray] = {}
    ty = t - LS_Y0
    for v in LANDSAT_BASE + ["clear_obs_count"]:
        f[f"{v}_0"] = D[f"lw_{v}"][ii, ty]
    f["sensor_group_0"] = D["sens"][ii, ty].astype(np.int16)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for v in WINDOW_VARS:
            cols = []
            for lag in (-2, -1, 0, 1, 2):
                y = t + lag
                if lag == 0:
                    col = f[f"{v}_0"]
                elif LS_Y0 <= y <= LS_Y1:
                    col = D[f"lw_{v}"][ii, y - LS_Y0]
                else:
                    col = _nan(n)
                if lag != 0:
                    f[f"{v}_{LAGNAME[lag]}"] = col
                cols.append(col)
            S = np.stack(cols, 1)
            f[f"{v}_win_change"] = S[:, 4] - S[:, 0]
            f[f"{v}_win_range"] = np.nanmax(S, 1) - np.nanmin(S, 1)

    ai = aa - LS_Y0
    for v in LANDSAT_BASE:
        av = D[f"lw_{v}"][ii, ai]
        f[f"a_{v}"] = av
        f[f"d_{v}"] = av - f[f"{v}_0"]
    f["a_clear_obs_count"] = D["lw_clear_obs_count"][ii, ai]
    f["sensor_group_a"] = D["sens"][ii, ai].astype(np.int16)

    mask = (yrs[None, :] >= t) & (yrs[None, :] <= aa[:, None])
    rows = np.arange(n)
    for v in ("ndvi", "nbr"):
        M = D[f"lw_{v}"][ii]
        valid = mask & ~np.isnan(M)
        has = valid.any(1)
        mn = np.where(valid, M, np.inf)
        mx = np.where(valid, M, -np.inf)
        amn, amx = mn.argmin(1), mx.argmax(1)
        f[f"{v}_btw_min"] = np.where(has, mn[rows, amn], np.nan).astype(np.float32)
        f[f"{v}_btw_max"] = np.where(has, mx[rows, amx], np.nan).astype(np.float32)
        f[f"{v}_btw_argmin_dt"] = np.where(has, amn + LS_Y0 - t, np.nan).astype(np.float32)
        f[f"{v}_btw_argmax_dt"] = np.where(has, amx + LS_Y0 - t, np.nan).astype(np.float32)

    li = aa - LB_Y0
    for v in LAB_NUM:
        f[f"an_{v}"] = D[f"lab_{v}"][ii, li]
    for c in LAB_CAT:
        f[f"an_{c}"] = D[f"labc_{c}"][ii, li]
    f["an_matched"] = D["matched"][ii, li].astype(np.float32)
    f["an_is_ref_year_updated"] = D["is_ref_year_updated"][ii, li].astype(np.float32)
    delta = (aa - t).astype(np.float32)
    f["delta"] = delta
    f["an_age_rolled"] = f["an_proj_age_1"] - delta
    f["an_ref_gap"] = (t - f["an_ref_year_num"]).astype(np.float32)
    f["an_survey_age"] = (aa - f["an_ref_year_num"]).astype(np.float32)

    if with_targets:
        ti = t - LB_Y0
        m = D["matched"][ii, ti]
        for v in LAB_NUM:
            x = D[f"lab_{v}"][ii, ti].copy()
            x[~m] = np.nan
            f[f"y_{v}"] = x
        for c in LAB_CAT:
            x = D[f"labc_{c}"][ii, ti].astype(np.float32)
            x[(x < 0) | ~m] = np.nan
            f[f"y_{c}"] = x
        f["y_is_ref_year_updated"] = D["is_ref_year_updated"][ii, ti].astype(np.float32)
        f["y_matched"] = m.astype(np.float32)
        ao = f["an_opening_ind"].astype(np.float32)
        ao[ao < 0] = np.nan
        yo = f["y_opening_ind"]
        changed = (yo != ao) & ~np.isnan(yo) & ~np.isnan(ao)
        f["disturbed"] = (changed | (f["an_age_rolled"] < 0)).astype(np.int8)

    df = pd.DataFrame({k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in f.items()})
    df.insert(0, "a", aa.astype(np.int16))
    df.insert(0, "t", np.int16(t))
    df.insert(0, "split", samples.split_code.to_numpy()[ii])
    df.insert(0, "sample_id", samples.sample_id.to_numpy()[ii])
    df.insert(0, "sidx", ii.astype(np.int32))
    return df


def unit_pairs(run, t: int):
    cfg = run.cfg
    D, samples, _ = load_prep(run)
    n = len(samples)
    rng = np.random.default_rng([cfg["seed"], t])
    hi = LB_Y1
    cols = [rng.integers(max(t + 1, cfg["min_backtest_anchor"]), hi + 1, n)]
    for _ in range(cfg["anchors_per_target"] - 1):
        cols.append(rng.integers(t + 1, hi + 1, n))
    A = np.stack(cols, 1)
    key = np.unique(np.repeat(np.arange(n, dtype=np.int64), A.shape[1]) * 4096 + A.ravel())
    ii, aa = key // 4096, key % 4096
    df = build_features(run, ii.astype(np.int64), t, aa.astype(np.int64), with_targets=True)
    atomic_parquet(df, run.dir / "pairs" / f"pairs_t{t}.parquet")
    run.log(f"pairs t={t}: {len(df):,} rows x {df.shape[1]} cols")


def load_pairs(run, years) -> pd.DataFrame:
    parts = [pd.read_parquet(run.dir / "pairs" / f"pairs_t{y}.parquet") for y in years]
    return pd.concat(parts, ignore_index=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS and not c.startswith("y_")]


def to_model_frame(df: pd.DataFrame, feats: list[str], cats: dict) -> pd.DataFrame:
    X = df[feats].copy()
    for c, vocab in CAT_FEATURES.items():
        if c in X.columns:
            X[c] = pd.Categorical.from_codes(X[c].to_numpy().astype(np.int64), categories=cats[vocab])
    return X
