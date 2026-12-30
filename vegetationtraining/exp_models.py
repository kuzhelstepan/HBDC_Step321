"""Modeling stages: metrics, persistence baseline, checkpointed LightGBM training, evaluation."""
from __future__ import annotations

import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from exp_core import Paused, atomic_json
from exp_data import (CLASS_VOCAB, TARGETS, feature_columns, load_pairs, load_prep, to_model_frame)

DELTA_BINS = [0, 5, 10, 15, 100]
DELTA_LABELS = ["1-5", "6-10", "11-15", "16+"]


# ---------------------------------------------------------------- metrics
def calc_metrics(kind: str, y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None = None) -> dict:
    n = int(len(y))
    if n == 0:
        return {"n": 0}
    if kind == "reg":
        err = pred - y
        return {"n": n, "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
                "bias": float(err.mean())}
    yi, pi = y.astype(int), pred.astype(int)
    labels = np.unique(np.concatenate([yi, pi]))
    out = {"n": n, "macro_f1": float(f1_score(yi, pi, labels=labels, average="macro", zero_division=0)),
           "accuracy": float(accuracy_score(yi, pi)), "balanced_acc": float(balanced_accuracy_score(yi, pi))}
    if kind == "binary" and proba is not None and len(np.unique(yi)) == 2:
        out["auc"] = float(roc_auc_score(yi, proba))
    return out


def strata_metrics(run, kind: str, d: pd.DataFrame, y: np.ndarray, pred: np.ndarray, proba=None) -> dict:
    _, samples, cats = load_prep(run)
    s = samples.iloc[d["sidx"].to_numpy()]
    ref = d["y_ref_year_num"].to_numpy()
    sg = np.array(cats["sensor_group"], dtype=object)[d["sensor_group_0"].to_numpy().astype(int)]
    groups = {
        "disturbed": np.where(d["disturbed"].to_numpy() == 1, "disturbed", "undisturbed"),
        "delta_bucket": pd.cut(d["delta"], DELTA_BINS, labels=DELTA_LABELS).astype(object).to_numpy(),
        "label_vintage": np.where(np.isnan(ref), "missing_ref", np.where(ref >= d["t"].to_numpy(),
                                  "survey_at_or_after_t", "survey_before_t")),
        "ref_year_updated": np.where(d["y_is_ref_year_updated"].to_numpy() == 1, "updated", "not_updated"),
        "sensor": sg,
        "bec_grp": s.bec_grp.to_numpy(), "cover_grp": s.cover_grp.to_numpy(), "age_grp": s.age_grp.to_numpy(),
    }
    out = {"overall": calc_metrics(kind, y, pred, proba)}
    for g, vals in groups.items():
        out[g] = {}
        for v in pd.unique(vals):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            m = vals == v
            if m.sum() >= 20:
                out[g][str(v)] = calc_metrics(kind, y[m], pred[m], None if proba is None else proba[m])
    return out


# ---------------------------------------------------------------- eval sets
def eval_sets(run, name: str) -> dict:
    """Rows scored for a target: label present AND anchor value present (same rows for model and baseline)."""
    cfg = run.cfg
    kind, ycol, bcol = TARGETS[name]
    b0, b1 = cfg["backtest_years"]
    t0, t1 = cfg["train_years"]
    out = {}
    for tag, (y0, y1), split in (("backtest", (b0, b1), 2), ("val_spatial", (t0, t1), 1)):
        df = load_pairs(run, range(y0, y1 + 1))
        m = (df["split"] == split) & df[ycol].notna()
        if tag == "backtest":
            m &= df["a"] >= cfg["min_backtest_anchor"]
        base = df[bcol].astype(np.float32)
        if kind != "reg":
            base = base.where(base >= 0)
        m &= base.notna()
        out[tag] = (df[m].reset_index(drop=True), base[m].to_numpy())
    return out


def unit_baseline(run, name: str):
    kind, ycol, _ = TARGETS[name]
    res = {"target": name, "kind": kind}
    for tag, (d, base) in eval_sets(run, name).items():
        y = d[ycol].to_numpy()
        res[tag] = strata_metrics(run, kind, d, y, base, None)
    atomic_json(run.dir / "baseline" / f"{name}.json", res)
    ov = res["backtest"]["overall"]
    run.log(f"baseline {name}: backtest {ov}")


# ---------------------------------------------------------------- training
def lgb_params(run, kind: str, n_classes: int) -> dict:
    c = run.cfg
    p = dict(learning_rate=c["learning_rate"], num_leaves=c["num_leaves"], min_data_in_leaf=c["min_data_in_leaf"],
             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
             seed=c["seed"], verbosity=-1, num_threads=c["threads"])
    if kind == "reg":
        p.update(objective="regression", metric="l1")
    elif kind == "binary":
        p.update(objective="binary", metric="binary_logloss")
    else:
        p.update(objective="multiclass", num_class=n_classes, metric="multi_logloss")
    return p


def train_model(run, name: str, tag: str, years):
    cfg = run.cfg
    kind, ycol, _ = TARGETS[name]
    _, _, cats = load_prep(run)
    key = f"{tag}/{name}"
    outdir = run.dir / tag
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt, ckpt_meta = outdir / f"{name}.ckpt.txt", outdir / f"{name}.ckpt.json"

    df = load_pairs(run, range(years[0], years[1] + 1))
    ok = df[ycol].notna()
    tr, va = df[ok & (df["split"] == 0)], df[ok & (df["split"] == 1)]
    if len(tr) == 0 or len(va) == 0:
        raise RuntimeError(f"{key}: empty train ({len(tr)}) or val ({len(va)}) set")
    feats = feature_columns(df)
    Xtr, Xva = to_model_frame(tr, feats, cats), to_model_frame(va, feats, cats)
    ytr, yva = tr[ycol].to_numpy(), va[ycol].to_numpy()
    if kind != "reg":
        ytr, yva = ytr.astype(int), yva.astype(int)
    n_classes = len(cats[CLASS_VOCAB[name]]) if name in CLASS_VOCAB else 1
    dtr = lgb.Dataset(Xtr, label=ytr)
    dva = lgb.Dataset(Xva, label=yva, reference=dtr)

    done = json.loads(ckpt_meta.read_text())["iterations"] if ckpt.exists() and ckpt_meta.exists() else 0
    total = cfg["rounds"]
    if done:
        run.log(f"{key}: resuming from checkpoint at iteration {done}/{total}")
    t_start = time.time()

    def checkpoint_cb(env):
        it = env.iteration + 1
        score = env.evaluation_result_list[0][2] if env.evaluation_result_list else float("nan")
        run.progress(key, it, total, f"val {env.evaluation_result_list[0][1]}={score:.4f}"
                     if env.evaluation_result_list else "")
        if it % cfg["checkpoint_every"] == 0 or run.pause_requested():
            tmp = ckpt.with_name(ckpt.name + ".tmp")
            env.model.save_model(str(tmp))
            os.replace(tmp, ckpt)
            atomic_json(ckpt_meta, {"iterations": it})
            if run.pause_requested():
                run.progress(key, it, total, "paused (checkpoint saved)", force=True)
                raise Paused

    checkpoint_cb.order = 40
    booster = None
    if done < total:
        booster = lgb.train(
            lgb_params(run, kind, n_classes), dtr, num_boost_round=total - done, valid_sets=[dva],
            valid_names=["val"], init_model=str(ckpt) if done else None,
            callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False), checkpoint_cb],
        )
    else:
        booster = lgb.Booster(model_file=str(ckpt))
    best = int(booster.best_iteration or 0)
    tmp = outdir / f"{name}.txt.tmp"
    booster.save_model(str(tmp), num_iteration=best if best > 0 else -1)
    os.replace(tmp, outdir / f"{name}.txt")
    score = {k: dict(v) for k, v in booster.best_score.items()} if booster.best_score else {}
    meta = {"target": name, "kind": kind, "tag": tag, "features": feats, "best_iteration": best,
            "iterations_run": int(booster.current_iteration()), "n_train": int(len(tr)), "n_val": int(len(va)),
            "years": list(years), "val_score": score, "seconds": round(time.time() - t_start, 1),
            "classes": cats[CLASS_VOCAB[name]] if name in CLASS_VOCAB else None}
    if kind == "reg":
        meta["clip"] = [float(np.nanmin(ytr)), float(np.nanmax(ytr))]
    atomic_json(outdir / f"{name}.meta.json", meta)
    for p in (ckpt, ckpt_meta):
        if p.exists():
            p.unlink()
    run.log(f"{key}: done best_iter={best} n_train={len(tr):,} n_val={len(va):,} val={score}")


def unit_train(run, name: str):
    train_model(run, name, "train", run.cfg["train_years"])


def unit_final_train(run, name: str):
    train_model(run, name, "final_train", run.cfg["final_years"])


# ---------------------------------------------------------------- predict / evaluate
def load_model(run, tag: str, name: str):
    meta = json.loads((run.dir / tag / f"{name}.meta.json").read_text())
    return lgb.Booster(model_file=str(run.dir / tag / f"{name}.txt")), meta


def predict(run, booster, meta, df: pd.DataFrame):
    _, _, cats = load_prep(run)
    p = booster.predict(to_model_frame(df, meta["features"], cats))
    if meta["kind"] == "reg":
        lo, hi = meta["clip"]
        return np.clip(p, lo, hi), None
    if meta["kind"] == "binary":
        return (p > 0.5).astype(int), p
    predict.last_proba = p
    return p.argmax(1), p.max(1)


def unit_evaluate(run, name: str):
    kind, ycol, _ = TARGETS[name]
    booster, meta = load_model(run, "train", name)
    res = {"target": name, "kind": kind}
    for tag, (d, _) in eval_sets(run, name).items():
        y = d[ycol].to_numpy()
        if len(d) == 0:
            res[tag] = {"overall": {"n": 0}}
            continue
        pred, conf = predict(run, booster, meta, d)
        res[tag] = strata_metrics(run, kind, d, y, pred, conf if kind == "binary" else None)
    imp = pd.Series(booster.feature_importance("gain"), index=booster.feature_name()).sort_values(ascending=False)
    res["top_features_gain"] = (imp / imp.sum()).head(20).round(4).to_dict()
    atomic_json(run.dir / "evaluate" / f"{name}.json", res)
    run.log(f"evaluate {name}: backtest {res['backtest']['overall']}")
