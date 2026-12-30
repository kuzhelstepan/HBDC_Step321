import json

cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)})


md("""
# Ocean-entry experiment: same outlet, different salmon presence

The first experiment followed the **same river through time**. This one compares **different rivers at the same time**: sites whose water reaches the
ocean at the same place (same ocean-entry group, so similar regional climate and the same marine access) but which differ in how consistently salmon
are present. If salmon subsidise riparian forest, sites with consistent presence should differ in vegetation from sites where salmon are intermittent
or rare, *within the same ocean-entry group*.

* **Ocean entry**: large river systems whose watershed code has a `000000` mainstem (Fraser, Skeena, ...) are one entry per first segment, because every tributary reaches
  the sea through the same mouth. Coastal streams (the 900-series) each have their own mouth, so neighbouring streams are merged into an **inlet group** when they are in the same DFO
  marine area and all lie within 10 km of each other (complete linkage, so groups cannot chain along a coast). Sites without a watershed code join the nearest coded site's entry
  when it is in the same area within 25 km.
* **Salmon presence class** (per site, surveyed years only, at least 10 surveyed years): **present** = escapement above zero in at least 90 % of surveyed years,
  **intermittent / rare** = at most 60 %. The gap between the two keeps the classes apart. Sites in between are left out of the binary contrast.
* **Outcomes**: vegetation summaries of the 3 x 3 km landscape around each site, averaged over 2002-2024 (levels) and the change from 2002-04 to 2022-24.
* **Estimator**: within-entry comparison (entry fixed effects), with and without site controls; standard errors clustered by ocean entry, plus a within-entry
  permutation test. Robustness: exposure measured before 2002 only, presence share as a continuous exposure, nearest-neighbour pairs within 50 km, stricter classes, the watershed-code-only entry rule and 25 km inlet groups.
* This is an observational contrast. Salmon access also depends on gradient, barriers and river size, so controls are included, but a difference is an association, not proof of a salmon effect.
""")

md("## 0. Setup")
code('''
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import false_discovery_control

warnings.filterwarnings("ignore")
ROOT = Path.cwd()
while not (ROOT / "cleandata").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
CLEAN, VEG, OUT = ROOT / "cleandata", ROOT / "data" / "vegetation-new", ROOT / "reports" / "ocean_entry_experiment"
OUT.mkdir(parents=True, exist_ok=True)

SEED, N_PERM = 0, 5000
rng = np.random.default_rng(SEED)
Y_FIRST, Y_LAST = 2002, 2024
MIN_SURVEYED, HI, LO = 10, 0.90, 0.60
MAX_PAIR_KM = 50
pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
''')

md("""
## 1. Ocean-entry groups

The watershed code is `group-stream-...`. For a river system the first segment identifies the whole basin. For coastal 900-series strips the second segment identifies one stream with its own
mouth; streams that are close together and in the same marine area discharge into the same inlet or estuary region, so they are merged (complete-linkage clusters with a maximum diameter of
`INLET_KM`, using each stream's mean site position). There is no coastline layer in the project, so this is a distance proxy for a shared inlet, not a traced shoreline.
""")
code('''
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

INLET_KM, INLET_KM_WIDE, ATTACH_KM = 10, 25, 25


def km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


rivers = pd.read_parquet(CLEAN / "rivers.parquet", columns=["gfe_id", "waterbody", "area", "watershed_cde", "lat", "lon"])
veg_ids = pd.read_parquet(VEG / "vri_site_summary_all_years.parquet", columns=["gfe_id"]).gfe_id.unique()
rivers = rivers[rivers.gfe_id.isin(veg_ids)].copy()
seg = rivers.watershed_cde.str.split("-", expand=True)
rivers["g1"], rivers["g2"] = seg[0], seg[1]
has_main = rivers.dropna(subset=["g1"]).groupby("g1").g2.apply(lambda x: (x == "000000").any())
rivers["is_basin"] = rivers.g1.map(has_main).fillna(False).astype(bool)
rivers["entry_code"] = np.where(rivers.is_basin, rivers.g1, rivers.g1 + "-" + rivers.g2)
rivers["code_depth"] = seg.iloc[:, 1:].apply(lambda r: sum(1 for x in r if isinstance(x, str) and set(x) != {"0"}), axis=1)

coded = rivers[rivers.watershed_cde.notna()]
n_no_code, n_attached = int(rivers.watershed_cde.isna().sum()), 0
for i, r in rivers[rivers.watershed_cde.isna()].iterrows():
    c = coded[coded.area == r.area]
    j = km(r.lat, r.lon, c.lat.to_numpy(), c.lon.to_numpy()).argmin() if len(c) else None
    if j is not None and km(r.lat, r.lon, c.lat.iloc[j], c.lon.iloc[j]) <= ATTACH_KM:
        rivers.loc[i, ["entry_code", "is_basin"]] = [c.entry_code.iloc[j], c.is_basin.iloc[j]]
        n_attached += 1
    else:
        rivers.loc[i, "entry_code"] = f"nocode-{r.gfe_id}"


def inlet_entries(radius_km):
    streams = rivers[~rivers.is_basin].groupby("entry_code").agg(lat=("lat", "mean"), lon=("lon", "mean"), area=("area", lambda x: str(x.mode().iat[0])))
    lab = {}
    for a, g in streams.groupby("area"):
        if len(g) == 1:
            lab[g.index[0]] = f"inlet {a}-0"
            continue
        D = km(g.lat.to_numpy()[:, None], g.lon.to_numpy()[:, None], g.lat.to_numpy()[None, :], g.lon.to_numpy()[None, :])
        cl = fcluster(linkage(squareform(D, checks=False), "complete"), radius_km, "distance")
        lab.update({s: f"inlet {a}-{c}" for s, c in zip(g.index, cl)})
    return np.where(rivers.is_basin, rivers.entry_code, rivers.entry_code.map(lab))


rivers["entry"], rivers["entry_wide"] = inlet_entries(INLET_KM), inlet_entries(INLET_KM_WIDE)
entry_name = rivers.sort_values("code_depth").groupby("entry").waterbody.first()
print(f"{len(rivers):,} vegetation sites;  {n_no_code} without a watershed code, {n_attached} attached to a neighbouring coded site;  "
      f"ocean-entry groups: {rivers.entry_code.nunique():,} by watershed code -> {rivers.entry.nunique():,} with {INLET_KM} km inlet groups;  "
      f"groups with >= 2 sites: {(rivers.groupby('entry_code').size() >= 2).sum()} -> {(rivers.groupby('entry').size() >= 2).sum()}")
''')

md("""
## 2. Salmon presence per site

A year with a survey is **present** when summed escapement (outliers dropped) is above zero. Unsurveyed years are not counted. `presence_share` is the share of
surveyed years that were present.
""")
code('''
sal = pd.read_parquet(CLEAN / "salmon_clean.parquet", columns=["gfe_id", "analysis_yr", "escapement", "is_outlier"])
sal = sal[sal.gfe_id.isin(rivers.gfe_id)].copy()
sal["escapement"] = sal.escapement.astype(float).where(~sal.is_outlier.astype(bool))
sy = sal.groupby(["gfe_id", "analysis_yr"]).escapement.sum(min_count=1).dropna().reset_index()
sy["present"] = (sy.escapement > 0).astype(int)
sy["log_esc"] = np.log1p(sy.escapement)


def presence(lo, hi):
    d = sy[sy.analysis_yr.between(lo, hi)].groupby("gfe_id").agg(n_surveyed=("present", "size"), presence_share=("present", "mean"), mean_log_esc=("log_esc", "mean"))
    d = d[d.n_surveyed >= MIN_SURVEYED].copy()
    d["cls"] = np.where(d.presence_share >= HI, "present", np.where(d.presence_share <= LO, "intermittent", "mid"))
    return d


pres = presence(1950, Y_LAST)
print(f"sites with >= {MIN_SURVEYED} surveyed years: {len(pres):,};  classes: {pres.cls.value_counts().to_dict()}")
''')

md("""
## 3. Vegetation outcomes per site

Same derived variables as the first experiment (vegetated non-water share, log tree-to-non-tree ratio, conifer and broadleaf shares of forest, which are missing when
forest is zero). Levels are means over 2002-2024. Changes are the mean of 2022-24 minus the mean of 2002-04; stand age is left out of the change outcomes because VRI age
jumps when a polygon is re-inventoried.
""")
code('''
v = pd.read_parquet(VEG / "vri_site_summary_all_years.parquet")
v = v[v.gfe_id.isin(rivers.gfe_id) & v.year.between(Y_FIRST, Y_LAST)].copy()
den = v.forest_pct + v.non_treed_veg_pct + v.non_veg_land_pct
v["veg_nonwater_pct"] = 100 * (v.forest_pct + v.non_treed_veg_pct) / den.where(den > 0)
v["tree_ratio_log"] = np.log((v.forest_pct + 1) / (v.non_treed_veg_pct + 1))
forest = v.forest_pct.where(v.forest_pct > 0)
v["conifer_share"], v["broadleaf_share"] = 100 * v.conifer_pct / forest, 100 * v.broadleaf_pct / forest

LEVELS = {"forest_pct": "Forest cover (%)", "veg_nonwater_pct": "Vegetated non-water (%)", "tree_ratio_log": "Tree : non-tree (log)",
          "conifer_share": "Conifer share of forest (%)", "broadleaf_share": "Broadleaf share of forest (%)", "opening_pct": "Openings (%)",
          "height_mean_w": "Canopy height (m)", "crown_closure_mean_w": "Crown closure (%)", "age_mean_w": "Stand age (yr)",
          "basal_area_mean_w": "Basal area", "site_index_mean_w": "Site index", "live_volume_125_mean_w": "Live volume"}
CHANGES = {"forest_pct": "Forest cover (%)", "veg_nonwater_pct": "Vegetated non-water (%)", "opening_pct": "Openings (%)",
           "height_mean_w": "Canopy height (m)", "crown_closure_mean_w": "Crown closure (%)"}
out = v.groupby("gfe_id")[list(LEVELS)].mean()
early = v[v.year <= Y_FIRST + 2].groupby("gfe_id")[list(CHANGES)].mean()
late = v[v.year >= Y_LAST - 2].groupby("gfe_id")[list(CHANGES)].mean()
chg = (late - early).add_prefix("chg_")
OUTCOMES = {**{c: ("level", n) for c, n in LEVELS.items()}, **{f"chg_{c}": ("change", f"Change: {n}") for c, n in CHANGES.items()}}
outcomes = out.join(chg)
print(f"{len(outcomes):,} sites with outcomes;  {len(OUTCOMES)} outcomes ({len(LEVELS)} levels, {len(CHANGES)} changes)")
''')

md("""
## 4. Site controls and the comparison table

Controls (site level): elevation, 2002-2024 climate normals (growing-season degree days, growing-season precipitation, winter snowfall), log river length,
maximum stream order and log covered area. They are the main routes by which access for salmon and vegetation can both depend on the same terrain.
""")
code('''
clim = pd.read_parquet(CLEAN / "climate_features_all.parquet")
clim = clim[clim.year.between(Y_FIRST, Y_LAST)]
cn = clim.groupby("gfe_id").agg(clim_elevation_m=("clim_elevation_m", "first"), gdd5=("clim_gdd5", "mean"),
                                grow_precip=("clim_grow_precip_mm", "mean"), winter_snow=("clim_winter_snowfall_mm", "mean"))
riv = pd.read_parquet(CLEAN / "river_length_site.parquet", columns=["gfe_id", "river_length_m", "river_stream_order_max"]).set_index("gfe_id")
cov_area = pd.read_parquet(VEG / "vri_site_summary_all_years.parquet", columns=["gfe_id", "covered_area_ha"]).groupby("gfe_id").covered_area_ha.median()
ctrl = cn.join(riv).join(cov_area)
ctrl["log_river_length"], ctrl["log_covered_area"] = np.log(ctrl.river_length_m.clip(lower=1)), np.log(ctrl.covered_area_ha.clip(lower=1))
CTRL = ["clim_elevation_m", "gdd5", "grow_precip", "winter_snow", "log_river_length", "river_stream_order_max", "log_covered_area"]

sites = rivers.set_index("gfe_id")[["waterbody", "entry", "entry_code", "entry_wide", "lat", "lon"]].join(pres).join(outcomes).join(ctrl[CTRL])
print("missing control values among classified sites:", sites[sites.cls.isin(["present", "intermittent"])][CTRL].isna().sum()[lambda s: s > 0].to_dict() or "none")


def comparison_frame(df):
    d = df[df.cls.isin(["present", "intermittent"])].copy()
    d["T"] = (d.cls == "present").astype(float)
    ok = d.groupby("entry")["T"].transform(lambda s: s.nunique() > 1)
    return d[ok]


cmp_ = comparison_frame(sites)
grp = cmp_.groupby("entry").agg(n_present=("T", "sum"), n_sites=("T", "size"))
grp["n_interm"] = grp.n_sites - grp.n_present
pp = cmp_.groupby(["entry", "T"]).presence_share.mean().unstack()
grp["presence_present"], grp["presence_interm"] = pp[1.0], pp[0.0]
grp.insert(0, "name", entry_name.reindex(grp.index))
grp = grp.sort_values("n_sites", ascending=False)
grp["n_present"] = grp.n_present.astype(int)
grp.round(2).to_csv(OUT / "ocean_entry_groups.csv")
print(f"comparison set: {len(cmp_):,} sites in {cmp_.entry.nunique()} ocean-entry groups  (present {int(cmp_['T'].sum())}, intermittent/rare {int((cmp_['T'] == 0).sum())})")
grp.round(2)
''')

md("""
## 5. Estimators

* **Within estimate**: demean the outcome and the indicator inside each ocean-entry group and regress (entry fixed effects), i.e. the average present-minus-intermittent difference
  inside groups, weighted toward groups where both classes are common. The adjusted version adds the controls (standardised). Standard errors are clustered by entry
  (t distribution with groups - 1 degrees of freedom).
* **Standardised effect**: the difference divided by the within-entry standard deviation of the outcome, so outcomes in different units can sit on one axis.
* **Permutation p-value**: class labels are shuffled inside each group 5,000 times (unadjusted estimate).
* **Groups agreeing**: groups where the present sites have the higher mean outcome.
""")
code('''
def within(df, y, x="T", controls=(), group="entry", cluster=None):
    cluster = cluster or group
    cols = [x] + list(controls)
    d = df.dropna(subset=[y] + list(controls)).copy()
    d = d[d.groupby(group)[x].transform(lambda s: s.nunique() > 1)]
    if d[cluster].nunique() < 3 or len(d) < 10:
        return None
    Z = d[cols + [y]].astype(float).copy()
    for c in controls:
        Z[c] = (Z[c] - Z[c].mean()) / (Z[c].std() or 1.0)
    Z = Z - Z.groupby(d[group].to_numpy()).transform("mean")
    X, yv = Z[cols].to_numpy(), Z[y].to_numpy()
    A = np.linalg.pinv(X.T @ X)
    b = A @ X.T @ yv
    u = yv - X @ b
    ci = pd.factorize(d[cluster])[0]
    S = np.zeros((ci.max() + 1, X.shape[1]))
    np.add.at(S, ci, X * u[:, None])
    G = len(S)
    V = G / (G - 1) * A @ (S.T @ S) @ A
    se = float(np.sqrt(V[0, 0]))
    tcrit = stats.t.ppf(0.975, G - 1)
    sd = float(yv.std())
    gd = d.groupby(group).apply(lambda g: g.loc[g[x] == 1, y].mean() - g.loc[g[x] == 0, y].mean())
    return dict(n_sites=len(d), n_groups=d[group].nunique(), diff=b[0], se=se, ci_low=b[0] - tcrit * se, ci_high=b[0] + tcrit * se,
                p=float(2 * stats.t.sf(abs(b[0] / se), G - 1)), within_sd=sd, std_effect=b[0] / sd, std_low=(b[0] - tcrit * se) / sd,
                std_high=(b[0] + tcrit * se) / sd, groups_agree=int((gd > 0).sum()), groups_n=int(gd.notna().sum()))


def perm_p(df, y, x="T", group="entry", B=N_PERM):
    d = df.dropna(subset=[y])
    d = d[d.groupby(group)[x].transform(lambda s: s.nunique() > 1)]
    T, yv = d[x].to_numpy(float), d[y].to_numpy(float)
    gi = pd.factorize(d[group])[0]
    idx = [np.where(gi == k)[0] for k in range(gi.max() + 1)]
    gm = pd.Series(T).groupby(gi).transform("mean").to_numpy()
    yd = yv - pd.Series(yv).groupby(gi).transform("mean").to_numpy()
    obs = ((T - gm) * yd).sum() / ((T - gm) ** 2).sum()
    cnt = 0
    for _ in range(B):
        Tp = T.copy()
        for ix in idx:
            Tp[ix] = rng.permutation(T[ix])
        bp = ((Tp - gm) * yd).sum() / ((Tp - gm) ** 2).sum()
        cnt += abs(bp) >= abs(obs) - 1e-12
    return (cnt + 1) / (B + 1)


def run_all(df, x="T", group="entry", cluster=None, perm=False):
    rows = []
    for y, (kind, label) in OUTCOMES.items():
        r0, r1 = within(df, y, x, (), group, cluster), within(df, y, x, CTRL, group, cluster)
        if r0 is None or r1 is None:
            continue
        row = dict(outcome=y, label=label, kind=kind, **{f"unadj_{k}": val for k, val in r0.items()}, **{f"adj_{k}": val for k, val in r1.items()})
        if perm:
            row["unadj_perm_p"] = perm_p(df, y, x, group)
        rows.append(row)
    res = pd.DataFrame(rows)
    for m in ("unadj", "adj"):
        res[f"{m}_q"] = false_discovery_control(res[f"{m}_p"].to_numpy())
    return res
''')

md("""
## 6. Balance: do the two classes differ in terrain and climate inside the same group?

Standardised present-minus-intermittent difference of each control inside ocean-entry groups. Large values mean the classes are not alike, which is why the adjusted
model is the one to read first.
""")
code('''
bal = []
for c in CTRL + ["presence_share", "n_surveyed"]:
    r = within(cmp_, c)
    bal.append(dict(variable=c, std_diff=r["std_effect"], ci_low=r["std_low"], ci_high=r["std_high"], p=r["p"]))
bal = pd.DataFrame(bal)
bal.round(3).to_csv(OUT / "balance_within_entry.csv", index=False)
bal.round(3)
''')

md("## 7. Results: primary comparison (present vs intermittent / rare, same ocean entry)")
code('''
res = run_all(cmp_, perm=True)
res.round(4).to_csv(OUT / "results_primary.csv", index=False)
show = res[["label", "kind", "adj_n_sites", "adj_n_groups", "unadj_std_effect", "unadj_p", "unadj_perm_p", "unadj_q", "adj_diff", "adj_std_effect", "adj_std_low", "adj_std_high",
            "adj_p", "adj_q", "adj_groups_agree", "adj_groups_n"]].copy()
show.columns = ["outcome", "kind", "n", "groups", "std_unadj", "p_unadj", "p_perm", "q_unadj", "diff_adj", "std_adj", "lo", "hi", "p_adj", "q_adj", "groups_agree", "of"]
show.round(3)
''')

md("""
### Chart: standardised difference, present minus intermittent / rare

Each row is one vegetation outcome. Points are the within-group difference in standard deviations of the outcome with a 95 % interval (clustered by ocean entry). Filled markers pass a
5 % false-discovery threshold across the 17 outcomes; hollow markers do not. Blue is the unadjusted comparison, orange adds terrain and climate controls.
""")
code('''
S1, S2, SURF, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
order = res.sort_values(["kind", "adj_std_effect"], ascending=[True, True]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8.6, 6.6), facecolor=SURF)
ax.set_facecolor(SURF)
off = 0.17
for i, r in order.iterrows():
    for m, col, dy in (("unadj", S1, off), ("adj", S2, -off)):
        sig = r[f"{m}_q"] < 0.05
        ax.plot([r[f"{m}_std_low"], r[f"{m}_std_high"]], [i + dy] * 2, color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(r[f"{m}_std_effect"], i + dy, "o", ms=8, mfc=col if sig else SURF, mec=col, mew=2, zorder=3)
ax.axvline(0, color=MUTED, lw=1, zorder=1)
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order.label, color=INK, fontsize=9)
ax.set_xlabel("Present minus intermittent / rare, in within-group standard deviations of the outcome", color=MUTED, fontsize=9)
ax.tick_params(colors=MUTED, length=0)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for sp in ax.spines.values():
    sp.set_visible(False)
nlev = (order.kind == "change").sum()
ax.axhline(nlev - 0.5, color=GRID, lw=1)
ax.text(ax.get_xlim()[1], nlev - 0.5, "  levels above", color=MUTED, fontsize=8, va="bottom", ha="right")
ax.text(ax.get_xlim()[1], nlev - 0.5, "changes below  ", color=MUTED, fontsize=8, va="top", ha="right")
h = [plt.Line2D([], [], marker="o", ls="-", color=S1, mfc=S1, ms=8, lw=2, label="Within group"),
     plt.Line2D([], [], marker="o", ls="-", color=S2, mfc=S2, ms=8, lw=2, label="Within group + controls"),
     plt.Line2D([], [], marker="o", ls="", color=MUTED, mfc=SURF, ms=8, mew=2, label="Hollow: q >= 0.05")]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=False, fontsize=9, labelcolor=INK)
fig.tight_layout()
fig.savefig(OUT / "forest_plot_primary.png", dpi=160, facecolor=SURF)
plt.show()
''')

md("""
## 8. Robustness

Each variant keeps the adjusted within-group model and changes one thing.

* **Pre-2002 exposure**: classes from survey years 1950-2001 only, so exposure precedes every vegetation year.
* **Continuous exposure**: presence share (not classes) on all groups with at least two sites that differ; effect shown for a 0.3 higher presence share (about the gap between the classes).
* **Matched pairs within 50 km**: each intermittent site is paired with the nearest present site in the same ocean entry (up to 50 km); the pair is the fixed-effect group, standard errors are clustered by ocean entry.
* **Stricter classes**: present at least 95 %, intermittent at most 70 %.
* **Entry rule**: watershed code only (no inlet groups), and wider inlet groups (25 km).
""")
code('''
variants = {}

d = sites.drop(columns=["n_surveyed", "presence_share", "mean_log_esc", "cls"]).join(presence(1950, 2001))
variants["pre-2002 exposure"] = run_all(comparison_frame(d))

c2 = sites[sites.n_surveyed.notna()].copy()
c2["T"] = c2.presence_share
c2 = c2[c2.groupby("entry")["T"].transform(lambda s: s.nunique() > 1)]
rc = run_all(c2)
for col in ("std_effect", "std_low", "std_high"):
    rc[f"adj_{col}"] *= 0.3
variants["continuous presence (+0.3)"] = rc


def haversine(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[:, 0], b[:, 1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


pairs = []
for e, g in cmp_.groupby("entry"):
    P, A = g[g["T"] == 1], g[g["T"] == 0]
    for gid, a in A.iterrows():
        dist = haversine((a.lat, a.lon), P[["lat", "lon"]].to_numpy())
        j = int(np.argmin(dist))
        if dist[j] <= MAX_PAIR_KM:
            pairs += [dict(gfe_id=gid, pair=f"{gid}", entry=e, T=0.0), dict(gfe_id=P.index[j], pair=f"{gid}", entry=e, T=1.0)]
pairs = pd.DataFrame(pairs)
mp = pairs.merge(sites.drop(columns=["entry"]), left_on="gfe_id", right_index=True)
print(f"matched pairs within {MAX_PAIR_KM} km: {pairs.pair.nunique()} pairs in {pairs.entry.nunique()} ocean-entry groups")
variants[f"matched pairs <= {MAX_PAIR_KM} km"] = run_all(mp, group="pair", cluster="entry")

HI0, LO0 = HI, LO
HI, LO = 0.95, 0.70
variants["stricter classes (95 / 70 %)"] = run_all(comparison_frame(sites.drop(columns=["cls"]).join(presence(1950, Y_LAST)[["cls"]])))
HI, LO = HI0, LO0
variants["stricter classes (95 / 70 %)"].shape
variants["entry: watershed code only"] = run_all(comparison_frame(sites.assign(entry=sites.entry_code)))
variants[f"entry: inlet groups {INLET_KM_WIDE} km"] = run_all(comparison_frame(sites.assign(entry=sites.entry_wide)))
for lab, col in (("watershed code only", "entry_code"), (f"inlet {INLET_KM} km (primary)", "entry"), (f"inlet {INLET_KM_WIDE} km", "entry_wide")):
    f = comparison_frame(sites.assign(entry=sites[col]))
    print(f"{lab:26s} {f.entry.nunique():3d} groups, {len(f):4d} sites (present {int(f['T'].sum())}, intermittent {int((f['T'] == 0).sum())})")
''')
code('''
tab = pd.DataFrame({"primary (adjusted)": res.set_index("outcome").adj_std_effect})
ptab = pd.DataFrame({"primary (adjusted)": res.set_index("outcome").adj_q})
for k, r in variants.items():
    r = r.set_index("outcome")
    tab[k], ptab[k] = r.adj_std_effect, r.adj_q
tab.insert(0, "outcome", res.set_index("outcome").label)
tab.round(3).to_csv(OUT / "robustness_std_effects.csv")
ptab.round(4).to_csv(OUT / "robustness_q_values.csv")
print("standardised adjusted effect (present minus intermittent), by variant:")
display(tab.round(2))
print("outcomes with q < 0.05 by variant:")
print((ptab < 0.05).sum().to_string())
''')

md("""
## 9. Pairs of rivers with a *significant* difference in salmon presence (same ocean entry)

The classes in sections 2-8 come from fixed thresholds on presence share. This section tests the difference directly. For every pair of sites in the same ocean entry that were both surveyed in at
least `MIN_COMMON` years, presence is compared **on the years both were surveyed** (so the era, e.g. the decline of presence after 1990, cancels out) with an exact McNemar test: among the years
where exactly one of the two sites had fish, is it the same site more often than chance? P-values are adjusted over all tested pairs (Benjamini-Hochberg). A pair counts as **significantly
different** when q < 0.05 *and* the presence shares on the common years differ by at least `MIN_GAP` (a large sample can make a trivial difference significant). In each pair the site with more
presence is the *high* site.

For each pair the vegetation outcome difference **high minus low** is the unit of analysis. Every ocean entry has total weight 1 (otherwise the Fraser and Shuswap groups, with hundreds of pairs each, would
decide the result), standard errors are clustered by ocean entry, and the adjusted model includes the high-minus-low difference in each control. A sign-flip test on the entry-level means
(5,000 random sign flips) gives a p-value that does not rely on the clustered normal approximation.
""")
code('''
from scipy.stats import binomtest

MIN_COMMON, MIN_GAP, PAIR_Q = 10, 0.20, 0.05
M = sy[sy.analysis_yr.between(1950, Y_LAST)].pivot(index="gfe_id", columns="analysis_yr", values="present")
ent_sub = sites.entry[sites.index.isin(M.index)]
rows = []
for e, ids in ent_sub.groupby(ent_sub).groups.items():
    ids = list(ids)
    if len(ids) < 2:
        continue
    X = M.loc[ids].to_numpy(float)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            m = ~np.isnan(X[i]) & ~np.isnan(X[j])
            n = int(m.sum())
            if n < MIN_COMMON:
                continue
            a_only, b_only = int(((X[i] == 1) & (X[j] == 0) & m).sum()), int(((X[i] == 0) & (X[j] == 1) & m).sum())
            k = a_only + b_only
            gap = X[i][m].mean() - X[j][m].mean()
            rows.append(dict(entry=e, site_a=ids[i], site_b=ids[j], n_common=n, share_a=X[i][m].mean(), share_b=X[j][m].mean(), gap=gap,
                             p=binomtest(a_only, k, 0.5).pvalue if k else 1.0))
pairs_all = pd.DataFrame(rows)
pairs_all["q"] = false_discovery_control(pairs_all.p.to_numpy())
pairs_all["km"] = km(sites.loc[pairs_all.site_a, "lat"].to_numpy(), sites.loc[pairs_all.site_a, "lon"].to_numpy(),
                     sites.loc[pairs_all.site_b, "lat"].to_numpy(), sites.loc[pairs_all.site_b, "lon"].to_numpy())
flip = pairs_all.gap < 0
pairs_all["high"], pairs_all["low"] = np.where(flip, pairs_all.site_b, pairs_all.site_a), np.where(flip, pairs_all.site_a, pairs_all.site_b)
pairs_all["share_high"], pairs_all["share_low"] = np.where(flip, pairs_all.share_b, pairs_all.share_a), np.where(flip, pairs_all.share_a, pairs_all.share_b)
pairs_all["gap"] = pairs_all.gap.abs()
pairs_all = pairs_all.drop(columns=["site_a", "site_b", "share_a", "share_b"])


def significant(min_gap=MIN_GAP, max_km=None):
    s = pairs_all[(pairs_all.q < PAIR_Q) & (pairs_all.gap >= min_gap)]
    return s if max_km is None else s[s.km <= max_km]


sig = significant()
sig.round(4).to_csv(OUT / "significant_pairs.csv", index=False)
print(f"pairs tested (>= {MIN_COMMON} common surveyed years): {len(pairs_all):,} in {pairs_all.entry.nunique()} ocean entries;  q < {PAIR_Q}: {(pairs_all.q < PAIR_Q).sum():,};  "
      f"and presence gap >= {MIN_GAP}: {len(sig):,} pairs in {sig.entry.nunique()} entries, {len(set(sig.high) | set(sig.low))} distinct sites")
print(f"in significant pairs: median common years {sig.n_common.median():.0f}, mean presence share high {sig.share_high.mean():.2f} vs low {sig.share_low.mean():.2f}, median distance {sig.km.median():.0f} km")
sig.groupby("entry").size().sort_values(ascending=False).head(8).rename("pairs").to_frame().join(entry_name.rename("name"))
''')
code('''
OUT_COLS = list(OUTCOMES)
CSD = {c: float(sites[c].std()) for c in CTRL}


def pair_table(sig_pairs):
    h, l = sites.loc[sig_pairs.high], sites.loc[sig_pairs.low]
    d = pd.DataFrame({"entry": sig_pairs.entry.to_numpy(), "km": sig_pairs.km.to_numpy()})
    for y in OUT_COLS:
        d[f"d_{y}"] = h[y].to_numpy() - l[y].to_numpy()
    for c in CTRL:
        d[f"d_{c}"] = (h[c].to_numpy() - l[c].to_numpy()) / CSD[c]
    return d


def within_sd(y, entries):
    s = sites[sites.entry.isin(entries)][[y, "entry"]].dropna()
    return float((s[y] - s.groupby("entry")[y].transform("mean")).std())


def pair_effect(P, y, controls=(), weight="entry", flips=0):
    cols = [f"d_{c}" for c in controls]
    d = P.dropna(subset=[f"d_{y}"] + cols)
    if d.entry.nunique() < 3:
        return None
    Xm = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in cols])
    w = (1 / d.groupby("entry").entry.transform("size")).to_numpy() if weight == "entry" else np.ones(len(d))
    yv = d[f"d_{y}"].to_numpy()
    A = np.linalg.pinv(Xm.T @ (Xm * w[:, None]))
    b = A @ (Xm.T @ (w * yv))
    u = yv - Xm @ b
    ci = pd.factorize(d.entry)[0]
    S = np.zeros((ci.max() + 1, Xm.shape[1]))
    np.add.at(S, ci, Xm * (w * u)[:, None])
    G = len(S)
    se = float(np.sqrt((G / (G - 1) * A @ (S.T @ S) @ A)[0, 0]))
    tcrit = stats.t.ppf(0.975, G - 1)
    sd = within_sd(y, d.entry.unique())
    out = dict(n_pairs=len(d), n_entries=G, diff=b[0], se=se, p=float(2 * stats.t.sf(abs(b[0] / se), G - 1)), std_effect=b[0] / sd,
               std_low=(b[0] - tcrit * se) / sd, std_high=(b[0] + tcrit * se) / sd)
    if flips:
        m = pd.Series(yv).groupby(ci).mean().to_numpy()
        obs = m.mean()
        sg = rng.choice([-1.0, 1.0], size=(flips, len(m)))
        out["flip_p"] = (1 + (np.abs((sg * m).mean(1)) >= abs(obs) - 1e-12).sum()) / (flips + 1)
    return out


def run_pairs(sig_pairs, weight="entry", flips=0):
    P = pair_table(sig_pairs)
    rows = []
    for y, (kind, label) in OUTCOMES.items():
        r0, r1 = pair_effect(P, y, (), weight, flips), pair_effect(P, y, CTRL, weight)
        if r0 is None or r1 is None:
            continue
        rows.append(dict(outcome=y, label=label, kind=kind, **{f"unadj_{k}": v for k, v in r0.items()}, **{f"adj_{k}": v for k, v in r1.items()}))
    r = pd.DataFrame(rows)
    for m in ("unadj", "adj"):
        r[f"{m}_q"] = false_discovery_control(r[f"{m}_p"].to_numpy())
    return r


res_pairs = run_pairs(sig, flips=N_PERM)
res_pairs.round(4).to_csv(OUT / "results_pairs.csv", index=False)
show = res_pairs[["label", "kind", "adj_n_pairs", "adj_n_entries", "unadj_std_effect", "unadj_p", "unadj_flip_p", "unadj_q", "adj_std_effect", "adj_std_low", "adj_std_high", "adj_p", "adj_q"]].copy()
show.columns = ["outcome", "kind", "pairs", "entries", "std_unadj", "p_unadj", "p_flip", "q_unadj", "std_adj", "lo", "hi", "p_adj", "q_adj"]
show.round(3)
''')
md("""
### Chart: high minus low presence, pairs with a significant difference

Standardised vegetation difference between the site with more salmon presence and the site with less, inside the same ocean entry, with 95 % intervals clustered by ocean entry. Filled markers pass q < 0.05 across the
17 outcomes.
""")
code('''
def forest_plot(res, fname, xlabel, legend_labels):
    order = res.sort_values(["kind", "adj_std_effect"], ascending=[True, True]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.6, 6.6), facecolor=SURF)
    ax.set_facecolor(SURF)
    for i, r in order.iterrows():
        for m, col, dy in (("unadj", S1, 0.17), ("adj", S2, -0.17)):
            sig_ = r[f"{m}_q"] < 0.05
            ax.plot([r[f"{m}_std_low"], r[f"{m}_std_high"]], [i + dy] * 2, color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(r[f"{m}_std_effect"], i + dy, "o", ms=8, mfc=col if sig_ else SURF, mec=col, mew=2, zorder=3)
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order.label, color=INK, fontsize=9)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    nch = (order.kind == "change").sum()
    ax.axhline(nch - 0.5, color=GRID, lw=1)
    ax.text(ax.get_xlim()[1], nch - 0.5, "  levels above", color=MUTED, fontsize=8, va="bottom", ha="right")
    ax.text(ax.get_xlim()[1], nch - 0.5, "changes below  ", color=MUTED, fontsize=8, va="top", ha="right")
    h = [plt.Line2D([], [], marker="o", ls="-", color=S1, mfc=S1, ms=8, lw=2, label=legend_labels[0]),
         plt.Line2D([], [], marker="o", ls="-", color=S2, mfc=S2, ms=8, lw=2, label=legend_labels[1]),
         plt.Line2D([], [], marker="o", ls="", color=MUTED, mfc=SURF, ms=8, mew=2, label="Hollow: q >= 0.05")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=160, facecolor=SURF)
    plt.show()


S1, S2, SURF, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
forest_plot(res_pairs, "forest_plot_pairs.png", "High minus low salmon presence, in within-entry standard deviations of the outcome", ("Pair difference", "Pair difference + controls"))
''')
md("""
### Robustness of the pair design

* **No minimum gap**: every pair with q < 0.05.
* **Closer pairs**: only pairs whose sites are within 50 km of each other.
* **Large gap**: presence shares differ by at least 0.4.
* **Pair weights**: every pair counts equally instead of every entry.
""")
code('''
pair_variants = {"primary (adjusted)": res_pairs,
                 "no minimum gap": run_pairs(significant(min_gap=0.0)),
                 f"pairs within {MAX_PAIR_KM} km": run_pairs(significant(max_km=MAX_PAIR_KM)),
                 "gap >= 0.4": run_pairs(significant(min_gap=0.4)),
                 "every pair weighted equally": run_pairs(sig, weight="pair")}
ptab_eff = pd.DataFrame({k: r.set_index("outcome").adj_std_effect for k, r in pair_variants.items()})
ptab_q = pd.DataFrame({k: r.set_index("outcome").adj_q for k, r in pair_variants.items()})
ptab_eff.insert(0, "label", res_pairs.set_index("outcome").label)
ptab_eff.round(3).to_csv(OUT / "robustness_pairs_std_effects.csv")
ptab_q.round(4).to_csv(OUT / "robustness_pairs_q_values.csv")
info = {k: (significant(min_gap=0.0).shape[0] if k == "no minimum gap" else significant(max_km=MAX_PAIR_KM).shape[0] if "km" in k else significant(min_gap=0.4).shape[0] if "0.4" in k else len(sig)) for k in pair_variants}
print("significant pairs per variant:", info)
print("outcomes with q < 0.05 by variant:")
print((ptab_q < 0.05).sum().to_string())
ptab_eff.drop(columns="label").round(2)
''')

md("""
## 9. Summary

Read section 6 first: it shows how different the two classes are in terrain and climate even inside one ocean entry. Section 7 gives the outcome-by-outcome contrast; a result that
survives the false-discovery threshold *and* keeps its sign in section 8 (pre-2002 exposure, continuous exposure, close pairs, stricter classes) is the evidence worth reporting. A
difference that appears only without controls is more likely terrain than salmon.
""")
code('''
q = res.set_index("outcome")
sig = q[q.adj_q < 0.05]
print(f"adjusted model: {len(sig)} of {len(q)} outcomes pass q < 0.05;  unadjusted: {(q.unadj_q < 0.05).sum()} of {len(q)}")
if len(sig):
    print(sig[["label", "adj_std_effect", "adj_std_low", "adj_std_high", "adj_q"]].round(3).to_string())
same_sign = tab.drop(columns="outcome").apply(lambda r: np.sign(r.dropna()).nunique() == 1, axis=1)
print(f"\\noutcomes whose adjusted effect has the same sign in the primary model and in every variant: {int(same_sign.sum())} of {len(tab)}")
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": ".venv (3.14.10)", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("ocean_entry_experiment.ipynb", "w"), indent=1, ensure_ascii=False)
print("written", len(cells), "cells")
