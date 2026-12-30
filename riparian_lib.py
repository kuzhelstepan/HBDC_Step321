"""Library for the riparian greenness experiment: salmon exposure, outcomes and fixed-effects regression.

PROTOCOL (fixed before any outcome was looked at, 29 Dec 2026)
  Question  Do riparian plants near the stream edge get greener after more spawning salmon (Dennert 2023, Ch. 4;
            Kieran et al. 2021)?
  Exposure  x = log(1 + D3), D3 = mean over the three years before year t of chum + pink escapement converted to kg
            (pink 1.05 kg, chum 3.1 kg, as in the thesis) per metre of river, using surveyed years only; spawning in
            year t itself happens after most of the June-September Landsat window and is not used.
  Outcome   Landsat NDVI (June-September composite) of vegetated pixels (NDVI >= 0.2) in two rings 60 and 120 m around the
            site coordinate; secondary outcomes TCG and NDMI. Comparison outcome: the same for the outer 16 points of
            the 3 km grid (1.2-1.7 km away).
  H1  beta > 0 in  NDVI_ring = beta * x + site FE + (DFO area x year) FE, standard errors clustered by site.
  H2  beta > 0 for  NDVI_ring - NDVI_far  (effect concentrated at the stream edge), same fixed effects.
  H3  beta is larger in the central coast (DFO areas 6-8, the thesis region) than elsewhere.
  Decision  Holm correction over H1-H3 at 0.05. H1 counts as supported only if the future-exposure placebo
            (mean of years t+1..t+3) is not significant and the circular-shift permutation p-value agrees.
  Everything else (other outcomes, species, VRI-based outcomes, dose bins) is exploratory.
"""
import numpy as np
import pandas as pd
from scipy import stats

ROOT = __import__("pathlib").Path(__file__).resolve().parent
WEIGHT_KG = {"Pink": 1.05, "Chum": 3.1, "Coho": 3.0, "Sockeye": 2.5, "Chinook": 9.0}
CENTRAL_COAST_AREAS = {"6", "7", "8"}


# ---------------------------------------------------------------- exposure
def site_year_density(species=("Chum", "Pink")) -> pd.DataFrame:
    """kg of spawners per metre of river by site and year; a year without a record of these species stays missing."""
    s = pd.read_parquet(ROOT / "cleandata" / "salmon_clean.parquet", columns=["gfe_id", "analysis_yr", "species", "escapement", "is_outlier"])
    s = s[s.species.isin(species)].copy()
    s["e"] = s.escapement.astype(float).where(~s.is_outlier.astype(bool))
    s["kg"] = s.e * s.species.map(WEIGHT_KG)
    sy = s.groupby(["gfe_id", "analysis_yr"]).kg.sum(min_count=1).dropna().reset_index()
    rl = pd.read_parquet(ROOT / "cleandata" / "river_length_site.parquet", columns=["gfe_id", "river_length_m"]).dropna()
    rl = rl[rl.river_length_m > 0].drop_duplicates("gfe_id")
    sy = sy.merge(rl, on="gfe_id")
    sy["D"] = sy.kg / sy.river_length_m
    return sy.rename(columns={"analysis_yr": "year"})[["gfe_id", "year", "D"]]


def lagged_mean(sy: pd.DataFrame, years, lags) -> pd.DataFrame:
    """Mean of D over the given year offsets (e.g. [-3,-2,-1]) from surveyed years only; missing if none was surveyed."""
    piv = sy.pivot(index="gfe_id", columns="year", values="D").reindex(columns=range(1940, 2035))
    out = {}
    for y in years:
        cols = [y + l for l in lags]
        out[y] = piv[cols].mean(axis=1, skipna=True)
    return pd.DataFrame(out).stack().rename("D").reset_index().rename(columns={"level_1": "year"})


# ---------------------------------------------------------------- fixed-effects regression
def _demean(M, g1, g2, tol=1e-9, it=200):
    M = M.copy()
    i1 = pd.factorize(g1)[0]
    i2 = pd.factorize(g2)[0]
    n1, n2 = i1.max() + 1, i2.max() + 1
    c1, c2 = np.bincount(i1, minlength=n1), np.bincount(i2, minlength=n2)
    for _ in range(it):
        old = M.copy()
        for k in range(M.shape[1]):
            M[:, k] -= (np.bincount(i1, weights=M[:, k], minlength=n1) / c1)[i1]
            M[:, k] -= (np.bincount(i2, weights=M[:, k], minlength=n2) / c2)[i2]
        if np.abs(M - old).max() < tol:
            break
    return M


def fe_ols(df, y, xs, site="gfe_id", cell="cell_year", cluster="gfe_id"):
    """OLS with site and (area x year) fixed effects, standard errors clustered by `cluster`. Returns a dict per regressor."""
    d = df.dropna(subset=[y] + list(xs) + [site, cell, cluster]).copy()
    cnt = d.groupby(cell)[site].transform("nunique")
    d = d[cnt >= 2]
    M = _demean(d[[y] + list(xs)].to_numpy(float), d[site].to_numpy(), d[cell].to_numpy())
    yv, X = M[:, 0], M[:, 1:]
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ yv)
    e = yv - X @ beta
    codes = pd.factorize(d[cluster])[0]
    G = codes.max() + 1
    S = np.zeros((G, X.shape[1]))
    for k in range(X.shape[1]):
        S[:, k] = np.bincount(codes, weights=X[:, k] * e, minlength=G)
    n, k = X.shape
    V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / (G - 1)) * ((n - 1) / max(n - k - d[site].nunique(), 1))
    se = np.sqrt(np.diag(V))
    tt = beta / se
    p = 2 * stats.t.sf(np.abs(tt), G - 1)
    return {x: dict(beta=float(b), se=float(s), t=float(t_), p=float(pp), n=int(n), sites=int(d[site].nunique()), clusters=int(G),
                    lo=float(b - stats.t.ppf(0.975, G - 1) * s), hi=float(b + stats.t.ppf(0.975, G - 1) * s))
            for x, b, s, t_, pp in zip(xs, beta, se, tt, p)}


def circular_shift_permutation(df, y, x, n_perm=300, seed=0, **kw):
    """Null distribution of beta when each site's exposure series is circularly shifted by a random number of years."""
    rng = np.random.default_rng(seed)
    obs = fe_ols(df, y, [x], **kw)[x]["beta"]
    wide = df.pivot(index="gfe_id", columns="year", values=x)
    years = wide.columns.to_numpy()
    betas = []
    for _ in range(n_perm):
        sh = rng.integers(1, len(years), len(wide))
        arr = np.stack([np.roll(wide.iloc[i].to_numpy(), s) for i, s in enumerate(sh)])
        shifted = pd.DataFrame(arr, index=wide.index, columns=pd.Index(years, name="year")).stack().rename("xs").reset_index()
        d2 = df.drop(columns=[x]).merge(shifted.rename(columns={"xs": x}), on=["gfe_id", "year"], how="left")
        betas.append(fe_ols(d2, y, [x], **kw)[x]["beta"])
    betas = np.array(betas)
    return obs, betas, float((1 + (np.abs(betas) >= abs(obs)).sum()) / (1 + n_perm))
