"""Gate, report and production hindcast stages."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from exp_core import atomic_json, atomic_parquet, atomic_write_text
from exp_data import build_features, load_prep
from exp_models import load_model, predict

REG_TARGETS = ["crown_closure", "proj_height_1", "basal_area", "live_stand_vol_125"]
KEY_METRIC = {"reg": "mae", "binary": "macro_f1", "multiclass": "macro_f1"}


def _load(run, stage: str, name: str):
    p = run.dir / stage / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _get(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def unit_gate(run):
    cfg = run.cfg
    checks = []

    def add(name, value, thr, passed, note=""):
        checks.append({"check": name, "value": value, "threshold": thr, "passed": passed, "note": note})

    if "bclcs_l2" in cfg["targets"]:
        b, m = _load(run, "baseline", "bclcs_l2"), _load(run, "evaluate", "bclcs_l2")
        gain = _get(m, "backtest", "overall", "macro_f1")
        base = _get(b, "backtest", "overall", "macro_f1")
        g = None if gain is None or base is None else gain - base
        add("land-cover macro-F1 gain over persistence (backtest)", g, cfg["gate_min_f1_gain"],
            g is not None and g >= cfg["gate_min_f1_gain"])
    if "crown_closure" in cfg["targets"]:
        b, m = _load(run, "baseline", "crown_closure"), _load(run, "evaluate", "crown_closure")
        mm, bm = _get(m, "backtest", "overall", "mae"), _get(b, "backtest", "overall", "mae")
        add("crown-closure MAE no worse than persistence (backtest)", None if mm is None else mm - bm, 0.0,
            mm is not None and mm <= bm)
        md, bd = _get(m, "backtest", "disturbed", "disturbed", "mae"), _get(b, "backtest", "disturbed", "disturbed", "mae")
        add("crown-closure MAE improves on disturbed pairs", None if md is None or bd is None else md - bd, 0.0,
            md is not None and bd is not None and md < bd)
    passed = bool(checks) and all(c["passed"] for c in checks)
    atomic_json(run.dir / "gate" / "gate.json", {"passed": passed, "checks": checks})
    write_report(run, checks, passed)
    run.log(f"gate: {'PASSED' if passed else 'FAILED'} {[c['check'] for c in checks if not c['passed']]}")


def gate_passed(run, force: bool) -> bool:
    p = run.dir / "gate" / "gate.json"
    return force or (p.exists() and json.loads(p.read_text())["passed"])


def _fmt(x):
    return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def write_report(run, checks, passed):
    lines = [f"# Experiment report: {run.exp_id}", "", f"Gate: **{'PASSED' if passed else 'FAILED'}**", "",
             "| Check | Value | Threshold | Pass |", "|---|---:|---:|:--:|"]
    for c in checks:
        lines.append(f"| {c['check']} | {_fmt(c['value'])} | {_fmt(c['threshold'])} | {'yes' if c['passed'] else 'NO'} |")
    for name in run.cfg["targets"]:
        b, m = _load(run, "baseline", name), _load(run, "evaluate", name)
        if not b or not m:
            continue
        metric = KEY_METRIC[m["kind"]]
        lines += ["", f"## {name} ({m['kind']}, key metric: {metric}; backtest, test split)", "",
                  "| Stratum | n | Persistence | Model |", "|---|---:|---:|---:|"]
        bt_b, bt_m = b["backtest"], m["backtest"]
        lines.append(f"| overall | {_fmt(bt_m['overall'].get('n'))} | {_fmt(bt_b['overall'].get(metric))} | "
                     f"{_fmt(bt_m['overall'].get(metric))} |")
        for g in ("disturbed", "delta_bucket", "label_vintage", "ref_year_updated", "sensor", "cover_grp", "age_grp"):
            for v, mm in bt_m.get(g, {}).items():
                lines.append(f"| {g}={v} | {mm['n']} | {_fmt(_get(bt_b, g, v, metric))} | {_fmt(mm.get(metric))} |")
    atomic_write_text(run.dir / "report.md", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- hindcast
def _models(run, tag: str = "final_train"):
    cache = run.__dict__.setdefault("_model_cache", {})
    if tag not in cache:
        src = run
        if run.cfg.get("models_from"):
            from exp_core import Run
            src = Run(run.cfg["models_from"])
        cache[tag] = {n: load_model(src, tag, n) for n in src.cfg["targets"]}
    return cache[tag]


def predict_points(run, year: int, anchor: int, tag: str = "final_train") -> pd.DataFrame:
    """Predict every sample point for `year` using the VRI of `anchor` (a later year) and the models in `tag`."""
    cfg = run.cfg
    D, samples, cats = load_prep(run)
    n = len(samples)
    ii = np.arange(n, dtype=np.int64)
    df = build_features(run, ii, year, np.full(n, anchor, np.int64), with_targets=False)
    out = pd.DataFrame({"sample_id": samples.sample_id.to_numpy(), "year": year, "split": samples.split.to_numpy(),
                        "lon": samples.lon.to_numpy(), "lat": samples.lat.to_numpy(),
                        "x_3005": samples.x_3005.to_numpy(), "y_3005": samples.y_3005.to_numpy(),
                        "anchor_year": anchor, "delta": anchor - year})
    if "gfe_id" in samples:
        out.insert(1, "gfe_id", samples.gfe_id.to_numpy())

    def dec(col, vocab):
        return pd.Categorical.from_codes(df[col].to_numpy().astype(np.int64), categories=cats[vocab]).astype(object)

    out["bec_zone_anchor"] = dec("an_bec_zone", "bec_zone")
    out["bclcs_l1_anchor"] = dec("an_bclcs_l1", "bclcs_l1")
    models = _models(run, tag)
    p_open = np.full(n, np.nan)
    for name, (booster, meta) in models.items():
        pred, conf = predict(run, booster, meta, df)
        proba_full = predict.last_proba if meta["kind"] == "multiclass" else None
        if name == "opening":
            p_open = conf
            out["opening_prob"] = conf.astype(np.float32)
            out["opening_flag_pred"] = pred.astype(np.int8)
        elif meta["kind"] == "multiclass":
            out[f"{name}_pred"] = np.array(meta["classes"], dtype=object)[pred]
            out[f"{name}_conf"] = conf.astype(np.float32)
            if run.cfg.get("save_proba"):
                for k, cl in enumerate(meta["classes"]):
                    out[f"p_{name}_{cl}"] = proba_full[:, k].astype(np.float32)
        else:
            out[f"{name}_pred"] = pred.astype(np.float32)
    if "bclcs_l4_pred" not in out:
        out["bclcs_l4_anchor"] = dec("an_bclcs_l4", "bclcs_l4")
    out["sp_cd_1_anchor"], out["sp_cd_2_anchor"] = dec("an_sp_cd_1", "sp_cd_1"), dec("an_sp_cd_2", "sp_cd_2")
    out["sp_pct_1_anchor"], out["sp_pct_2_anchor"] = df["an_sp_pct_1"].to_numpy(), df["an_sp_pct_2"].to_numpy()
    out["site_index_anchor"] = df["an_site_index"].to_numpy()
    out["live_stems_anchor"], out["dead_stems_anchor"] = df["an_live_stems"].to_numpy(), df["an_dead_stems"].to_numpy()
    age = df["an_age_rolled"].clip(lower=0).to_numpy()
    undisturbed = (p_open < 0.5) if "opening" in models else np.ones(n, bool)
    out["proj_age_1_hindcast"] = np.where(undisturbed, age, np.nan).astype(np.float32)
    out["clear_obs_count"] = df["clear_obs_count_0"].to_numpy()
    out["sensor_group"] = dec("sensor_group_0", "sensor_group")
    out["model_version"] = run.cfg.get("models_from") or run.exp_id
    clear = out["clear_obs_count"].to_numpy()
    qa = np.full(n, "ok", dtype=object)
    qa[df["an_age_rolled"].to_numpy() > 100] = "extrapolation_old_growth"
    qa[(p_open > 0.35) & (p_open < 0.65)] = "disturbance_uncertain"
    qa[np.isnan(clear) | (clear < cfg["low_clear_obs"])] = "low_clear_obs"
    qa[df["an_matched"].to_numpy() != 1] = "anchor_mismatch"
    out["qa_flag"] = qa
    return out


def unit_hindcast_year(run, year: int):
    out = predict_points(run, year, run.cfg["hindcast_anchor"])
    atomic_parquet(out, run.dir / "hindcast" / f"hindcast_{year}.parquet")
    run.log(f"hindcast {year}: {len(out):,} rows, qa={out.qa_flag.value_counts().to_dict()}")


def unit_hindcast_merge(run):
    y0, y1 = run.cfg["hindcast_years"]
    parts = [pd.read_parquet(run.dir / "hindcast" / f"hindcast_{y}.parquet") for y in range(y0, y1 + 1)]
    full = pd.concat(parts, ignore_index=True).sort_values(["sample_id", "year"])
    atomic_parquet(full, run.dir / "hindcast" / f"hindcast_vri_like_{y0}_{y1}.parquet")
    run.log(f"hindcast merged: {len(full):,} rows -> hindcast_vri_like_{y0}_{y1}.parquet")
