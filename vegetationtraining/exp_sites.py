"""Salmon-site stages: grid-point aggregation, site-level backtest, extended 1984-2024 vegetation panel."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from exp_core import ROOT, atomic_json, atomic_parquet
from exp_data import LB_Y0, load_prep
from exp_final import predict_points

OFFICIAL = ROOT / "data" / "vegetation-new" / "vri_site_summary_all_years.parquet"
OFFICIAL_SPP = ROOT / "data" / "vegetation-new" / "vri_species_shares_all_years.parquet"
N_PTS = 25

PCT_COLS = ["forest_pct", "conifer_pct", "broadleaf_pct", "mixed_pct", "non_treed_veg_pct", "water_pct",
            "non_veg_land_pct", "opening_pct"]
STAND_COLS = ["age_mean_w", "age_median", "height_mean_w", "height_median", "crown_closure_mean_w",
              "crown_closure_median", "basal_area_mean_w", "basal_area_median", "live_volume_125_mean_w"]
CAL_COLS = PCT_COLS + STAND_COLS
CARRIED = ["site_index_mean_w", "live_stems_per_ha_mean_w", "dead_stems_per_ha_mean_w", "live_vol_spp1_125_mean_w",
           "dead_volume_125_mean_w", "dominant_species_cd", "dominant_species_pct", "species_shares_json",
           "top_species_1_cd", "top_species_1_pct", "top_species_2_cd", "top_species_2_pct", "top_species_3_cd",
           "top_species_3_pct", "top_species_4_cd", "top_species_4_pct", "top_species_5_cd", "top_species_5_pct",
           "waterbody", "area", "lat", "lon", "clip_radius_m", "clip_box_area_ha", "covered_area_ha"]


SHARE_SRC = {"forest_pct": "f_forest", "conifer_pct": "f_conifer", "broadleaf_pct": "f_broadleaf", "mixed_pct": "f_mixed",
             "non_treed_veg_pct": "f_nontreed", "water_pct": "f_water", "non_veg_land_pct": "f_nonveg", "opening_pct": "f_open"}


def aggregate(d: pd.DataFrame) -> pd.DataFrame:
    """Point table -> site summary columns of the official format.

    Shares come from per-point class indicators (observed, 0/1) or class probabilities (predicted); stand
    statistics are means/medians over the points flagged `stand`."""
    g = d.gfe_id
    cover = d.cover.to_numpy().astype(float)
    stand = d.stand.to_numpy()
    out = pd.DataFrame({c: 100.0 * pd.Series(d[f].to_numpy() * cover).groupby(g.to_numpy()).sum() / N_PTS
                        for c, f in SHARE_SRC.items()})
    for col, src in (("age", "age"), ("height", "h"), ("crown_closure", "cc"), ("basal_area", "ba")):
        x = d[src].where(stand)
        gm = x.groupby(g)
        out[f"{col}_mean_w"] = gm.mean()
        out[f"{col}_median"] = gm.median()
    out["live_volume_125_mean_w"] = d["vol"].where(stand).groupby(g).mean()
    out["n_stand_points"] = pd.Series(stand).groupby(g.to_numpy()).sum()
    out.index.name = "gfe_id"
    return out.reset_index()


def observed_points(run, year: int) -> pd.DataFrame:
    D, samples, cats = load_prep(run)
    i = year - LB_Y0

    def s(c):
        codes = D[f"labc_{c}"][:, i].astype(np.int64)
        return pd.Categorical.from_codes(codes, categories=cats[c]).astype(object)

    l2, l4 = s("bclcs_l2"), s("bclcs_l4")
    op = D["labc_opening_ind"][:, i]
    cover = D["matched"][:, i]
    sp1 = D["labc_sp_cd_1"][:, i] >= 0
    f = lambda m: np.asarray(m, dtype=float)
    return pd.DataFrame({
        "gfe_id": samples.gfe_id.to_numpy(), "cover": cover, "stand": cover & ((l2 == "T") | sp1), "l2": l2, "l4": l4,
        "f_forest": f(l2 == "T"), "f_conifer": f(l4 == "TC"), "f_broadleaf": f(l4 == "TB"), "f_mixed": f(l4 == "TM"),
        "f_nontreed": f(l2 == "N"), "f_water": f(l2 == "W"), "f_nonveg": f(l2 == "L"), "f_open": f(op == 1),
        "cc": D["lab_crown_closure"][:, i], "h": D["lab_proj_height_1"][:, i], "ba": D["lab_basal_area"][:, i],
        "vol": D["lab_live_stand_vol_125"][:, i], "age": D["lab_proj_age_1"][:, i],
    })


TAUS = (0.5, 0.7, 0.9)
LAMS = (0.25, 0.5, 0.75, 1.0)


def _conservative(p, name, anchor_labels, tau):
    """Predicted class, but a point keeps its anchor class unless the model is more than `tau` confident in another."""
    cols = [c for c in p.columns if c.startswith(f"p_{name}_")]
    cls = np.array([c[len(f"p_{name}_"):] for c in cols], dtype=object)
    P = p[cols].to_numpy()
    top, conf = cls[P.argmax(1)], P.max(1)
    anchor = np.asarray(anchor_labels, dtype=object)
    known = pd.notna(anchor)
    return np.where(known & (conf <= tau), anchor, top)


def predicted_points(p: pd.DataFrame, anchor: pd.DataFrame, tau: float = 0.5) -> pd.DataFrame:
    """Predicted points for one year. Coverage and the stand set are those of the anchor year, so the aggregate
    differs from the anchor aggregate only through predicted change at the same points."""
    assert (p.gfe_id.to_numpy() == anchor.gfe_id.to_numpy()).all()
    l2 = _conservative(p, "bclcs_l2", anchor.l2.to_numpy(), tau)
    l4 = _conservative(p, "bclcs_l4", anchor.l4.to_numpy(), tau)
    po = p.opening_prob.to_numpy().astype(float)
    ao = anchor.f_open.to_numpy()
    new_open = np.where((ao == 0) & (po > tau), 1.0, np.where((ao == 1) & (po < 1 - tau), 0.0, ao))
    f = lambda m: np.asarray(m, dtype=float)
    return pd.DataFrame({
        "gfe_id": p.gfe_id.to_numpy(), "cover": anchor.cover.to_numpy(), "stand": anchor.stand.to_numpy(),
        "f_forest": f(l2 == "T"), "f_conifer": f(l4 == "TC"), "f_broadleaf": f(l4 == "TB"), "f_mixed": f(l4 == "TM"),
        "f_nontreed": f(l2 == "N"), "f_water": f(l2 == "W"), "f_nonveg": f(l2 == "L"), "f_open": new_open,
        "cc": p.crown_closure_pred.to_numpy(), "h": p.proj_height_1_pred.to_numpy(), "ba": p.basal_area_pred.to_numpy(),
        "vol": p.live_stand_vol_125_pred.to_numpy(), "age": p.proj_age_1_pred.to_numpy(),
    })


def _official():
    return pd.read_parquet(OFFICIAL).sort_values(["gfe_id", "year"]).reset_index(drop=True)


def calibrate(raw_pred: pd.DataFrame, raw_obs_anchor: pd.DataFrame, official_anchor: pd.DataFrame, lam: float = 1.0, cols=None) -> pd.DataFrame:
    """Official anchor-year level plus the grid-estimated change from the anchor year."""
    o = official_anchor.set_index("gfe_id")
    base = raw_obs_anchor.set_index("gfe_id")
    out = raw_pred.set_index("gfe_id").copy()
    for c in (cols or CAL_COLS):
        out[c] = o[c].reindex(out.index) + lam * (out[c] - base[c].reindex(out.index))
        out[c] = out[c].clip(lower=0, upper=100 if c in PCT_COLS or c.startswith("crown_closure") else None)
    return out.reset_index()


# ---------------------------------------------------------------- units
def unit_site_backtest(run):
    """Predict 2002-2012 at the site grid from the 2013 VRI with the models trained on 2012-2023 targets.

    2013 is the anchor because the official 2008 and 2012 files cover only about 60% of each box, and 2013 is the
    first later year with full coverage; years whose official summaries are partial are not scored. For every
    variable the confidence threshold (shares) and the shrinkage of the estimated change are chosen on sites with an
    even id and scored on sites with an odd id."""
    a = 2013
    off = _official()
    cov = off.groupby("year").covered_area_ha.mean()
    off_a = off[off.year == a]
    anchor_pts = observed_points(run, a)
    obs_a = aggregate(anchor_pts)
    rows = []
    for t in range(2002, 2013):
        if cov[t] < 800:
            run.log(f"site backtest year {t} skipped (official coverage {cov[t]:.0f} ha)")
            continue
        p = predict_points(run, t, a, tag="train")
        truth = off[off.year == t].set_index("gfe_id")
        for tau in TAUS:
            raw = aggregate(predicted_points(p, anchor_pts, tau))
            for lam in (0.0,) + LAMS:
                cal = calibrate(raw, obs_a, off_a, lam)
                idx = cal.gfe_id.to_numpy()
                for c in CAL_COLS:
                    y, pr = truth[c].reindex(idx).to_numpy(), cal[c].to_numpy()
                    for half, m in (("even", idx % 2 == 0), ("odd", idx % 2 == 1)):
                        ok = m & np.isfinite(y) & np.isfinite(pr)
                        rows.append({"year": t, "variable": c, "tau": tau, "lam": lam, "half": half, "n": int(ok.sum()),
                                     "abs_err_sum": float(np.abs(pr[ok] - y[ok]).sum()), "err_sum": float((pr[ok] - y[ok]).sum())})
        run.log(f"site backtest year {t} done")
    g = pd.DataFrame(rows).groupby(["variable", "tau", "lam", "half"])[["n", "abs_err_sum", "err_sum"]].sum().reset_index()
    g["mae"], g["bias"] = g.abs_err_sum / g.n, g.err_sum / g.n
    out = run.dir / "sites"
    out.mkdir(exist_ok=True)
    g.to_csv(out / "site_backtest_grid.csv", index=False)

    choice, summ = {}, []
    for c in CAL_COLS:
        d = g[g.variable == c]
        base = d[(d.lam == 0.0) & (d.tau == 0.5)].set_index("half").mae
        cand = d[(d.half == "even") & (d.lam > 0) & ((d.tau == 0.5) | (c in PCT_COLS))]
        best = cand.loc[cand.mae.idxmin()]
        use = best.mae < base["even"]
        tau, lam = (float(best.tau), float(best.lam)) if use else (0.5, 0.0)
        choice[c] = {"tau": tau, "lam": lam}
        sel = d[(d.tau == tau) & (d.lam == lam)].set_index("half").mae
        summ.append({"variable": c, "tau": tau, "lambda": lam, "mae_persistence_odd": base["odd"], "mae_model_odd": sel["odd"],
                     "skill_odd_pct": 100 * (1 - sel["odd"] / base["odd"]), "mae_persistence_even": base["even"],
                     "mae_model_even": sel["even"], "skill_even_pct": 100 * (1 - sel["even"] / base["even"]),
                     "raw_change_lambda1_tau05_odd_skill_pct": 100 * (1 - d[(d.tau == 0.5) & (d.lam == 1.0)].set_index("half").mae["odd"] / base["odd"])})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "site_backtest_summary.csv", index=False)
    atomic_json(out / "calibration_choice.json", choice)
    run.log("site backtest (odd-id sites held out; persistence = 2013 official summary):\n" + summ.round(2).to_string())


def unit_extend(run):
    cfg = run.cfg
    h0, h1 = cfg["hindcast_years"]
    off = _official()
    off_a = off[off.year == cfg["hindcast_anchor"]].reset_index(drop=True)
    obs = {y: aggregate(observed_points(run, y)) for y in range(2002, 2025)}
    obs_a = obs[cfg["hindcast_anchor"]]
    anchor_pts = observed_points(run, cfg["hindcast_anchor"])

    # grid vs official agreement on the observed years: how much of the site summary a 25-point grid reproduces
    agree = []
    for y, g in obs.items():
        o = off[off.year == y].set_index("gfe_id")
        gg = g.set_index("gfe_id")
        for c in CAL_COLS:
            a_, b_ = gg[c].reindex(o.index).to_numpy(), o[c].to_numpy()
            ok = np.isfinite(a_) & np.isfinite(b_)
            agree.append({"year": y, "variable": c, "n": int(ok.sum()), "mae": float(np.abs(a_[ok] - b_[ok]).mean()),
                          "bias": float((a_[ok] - b_[ok]).mean()),
                          "corr": float(np.corrcoef(a_[ok], b_[ok])[0, 1]) if ok.sum() > 2 else np.nan})
    out = run.dir / "sites"
    out.mkdir(exist_ok=True)
    pd.DataFrame(agree).to_csv(out / "grid_vs_official_agreement.csv", index=False)

    choice = json.loads((run.dir / "sites" / "calibration_choice.json").read_text())
    raws, cals = [], []
    for y in range(h0, h1 + 1):
        p = pd.read_parquet(run.dir / "hindcast" / f"hindcast_{y}.parquet")
        by_tau = {tau: aggregate(predicted_points(p, anchor_pts, tau)).set_index("gfe_id") for tau in TAUS}
        raw = by_tau[0.5].copy()
        cal = raw.copy()
        for c in CAL_COLS:
            ch = choice[c]
            r = by_tau[ch["tau"]][[c]]
            cal[c] = calibrate(r.reset_index(), obs_a, off_a, ch["lam"], cols=[c]).set_index("gfe_id")[c]
        raw.insert(0, "year", y)
        cal.insert(0, "year", y)
        raws.append(raw.reset_index())
        cals.append(cal.reset_index())
    raw_h, cal_h = pd.concat(raws, ignore_index=True), pd.concat(cals, ignore_index=True)
    raw_h.to_parquet(out / "site_year_hindcast_grid_raw.parquet", index=False)

    carry = off_a.set_index("gfe_id")[CARRIED]
    h = cal_h.drop(columns="n_stand_points").merge(carry.reset_index(), on="gfe_id", how="left")
    h["source"] = "hindcast"
    o = off.copy()
    o["source"] = "observed"
    ext = pd.concat([h, o], ignore_index=True).sort_values(["gfe_id", "year"]).reset_index(drop=True)
    atomic_parquet(ext, out / f"vri_site_summary_extended_{h0}_2024.parquet")

    spp = pd.read_parquet(OFFICIAL_SPP)
    base = spp[spp.year == cfg["hindcast_anchor"]]
    extra = pd.concat([base.assign(year=y) for y in range(h0, h1 + 1)], ignore_index=True)
    atomic_parquet(pd.concat([extra, spp], ignore_index=True).sort_values(["gfe_id", "year"]),
                   out / f"vri_species_shares_extended_{h0}_2024.parquet")

    boundary = {}
    a1 = ext[ext.year == h1].set_index("gfe_id")
    a2 = ext[ext.year == h1 + 1].set_index("gfe_id")
    for c in CAL_COLS:
        d = (a1[c] - a2[c]).dropna()
        boundary[c] = {"mean_abs_jump_2001_to_2002": float(d.abs().mean()), "mean_signed": float(d.mean())}
    atomic_json(out / "boundary_2001_2002.json", boundary)
    run.log(f"extended panel: {len(ext):,} site-years, {ext.gfe_id.nunique()} sites, {ext.year.min()}-{ext.year.max()}")
