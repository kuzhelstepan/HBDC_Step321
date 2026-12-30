"""Report parts about the repeated experiments: statistics, comparison tables and figures."""
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REP = ROOT / "reports"
FIG = REP / "figures"
BLUE, ORANGE, GREEN, SURF, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1b7f5c", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SK = ["skill_S2_%", "skill_S3_%", "skill_S4_%"]

BASE = {"vegetated_nonwater_pct": "Vegetated non-water", "tree_to_nontree_logratio": "Tree : non-tree (log)", "conifer_share": "Conifer share",
        "broadleaf_share": "Broadleaf share", "forest_pct": "Forest cover", "crown_closure": "Crown closure", "height": "Canopy height", "opening_pct": "Openings"}


def tlabel(t):
    if t == "forest_loss_3yr":
        return "Forest loss over 3 yr"
    if t == "vegetation_decline_flag":
        return "Decline flag"
    if t == "disturbance_flag":
        return "Disturbance flag"
    b, h = t.rsplit("_h", 1)
    return f"{BASE[b]}, " + ("$t{+}1$" if h == "1" else "mean $t{+}1..3$")


def esc(s):
    return str(s).replace("\\", r"\textbackslash{}").replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("#", r"\#")


def pm(x, d=2):
    return f"{x:+.{d}f}".replace("-", "$-$")


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "$-$")


def thou(n):
    return f"{int(n):,}".replace(",", "{,}")


# ---------------------------------------------------------------- experiments 1 and 2
def exp12(d: Path, table: Path):
    r, a = pd.read_csv(d / "results_regression_mae.csv"), pd.read_csv(d / "salmon_ablation.csv")
    g = pd.read_csv(d / "feature_importance_by_group.csv", index_col=0)
    c = pd.read_csv(d / "results_classification.csv")
    out = {"r": r, "a": a, "g": g, "c": c}
    for split in ("temporal_test", "spatial_oof"):
        x = r[r.split == split].set_index("target")[SK].max(axis=1)
        out[f"skill_{split}"] = x
        y = a[a.split == split]
        out[f"abl_{split}"] = dict(helps=int(y.salmon_helps.sum()), hurts=int(y.salmon_hurts.sum()), n=len(y),
                                   max_gain=float(y[y.salmon_helps].rel_gain_pct.max()) if y.salmon_helps.any() else float("nan"),
                                   max_loss=float(y[y.salmon_hurts].rel_gain_pct.min()) if y.salmon_hurts.any() else float("nan"))
    t = a[a.split == "temporal_test"].set_index("target")
    reg_t = r[r.split == "temporal_test"].set_index("target")
    hreg = [x for x in t.index[t.salmon_helps.astype(bool)] if x in reg_t.index]
    out["help_reg"] = len(hreg)
    out["help_useful"] = int(sum(reg_t.loc[x, "skill_S4_%"] > 0 for x in hreg))
    out["salmon_share"], out["salmon_share_max"] = 100 * g.salmon.mean(), 100 * g.salmon.max()
    out["veg_share"], out["clim_share"], out["site_share"] = 100 * g.vegetation.mean(), 100 * g.climate.mean(), 100 * g.site.mean()
    x = pd.read_parquet(table, columns=["gfe_id", "year", "y_forest_pct_h1", "forest_pct", "y_decline_flag", "y_disturbance_flag"])
    out["rows"], out["sites"] = len(x), x.gfe_id.nunique()
    out["years"] = (int(x.year.min()), int(x.year.max()))
    out["zero_forest_change"] = float(((x.y_forest_pct_h1 - x.forest_pct).dropna() == 0).mean())
    out["decline_prev"], out["disturb_prev"] = float(x.y_decline_flag.mean()), float(x.y_disturbance_flag.mean())
    return out


def skill_cell(x):
    return "--" if x is None or pd.isna(x) else (r"\hl{" + f"{x:+.1f}".replace("-", "$-$") + "}" if x > 0 else f"{x:+.1f}".replace("-", "$-$"))


def skill_table(cols):
    """cols: list of (header, exp12 dict); rows are targets, values are temporal-test error reduction (%)."""
    tg = sorted(cols[0][1]["skill_temporal_test"].index, key=lambda t: (t == "forest_loss_3yr", t))
    return "\n".join(f"{tlabel(t)} & " + " & ".join(skill_cell(e["skill_temporal_test"].get(t)) for _, e in cols) + r" \\" for t in tg)


def ablation_table(rows):
    out = []
    for name, e in rows:
        t, s = e["abl_temporal_test"], e["abl_spatial_oof"]
        out.append(f"{name} & {thou(e['rows'])} & {t['helps']} / {t['hurts']} & {s['helps']} / {s['hurts']} & "
                   f"{'--' if pd.isna(t['max_gain']) else num(t['max_gain'], 1) + chr(92) + '%'} & {e['salmon_share']:.1f}\\% \\\\")
    return "\n".join(out)


def fig_ablation(sets, fname, title_names):
    """sets: list of (color, exp12 dict, label). One forest plot per split with all sets overlaid."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.4), sharey=True, facecolor=SURF)
    tg = list(dict.fromkeys(sets[0][1]["a"].target))
    n = len(sets)
    for ax, split, title in zip(axes, ("temporal_test", "spatial_oof"), ("Temporal test (2017 onward)", "Spatial block CV")):
        ax.set_facecolor(SURF)
        for k, (col, e, _) in enumerate(sets):
            dy = (k - (n - 1) / 2) * 0.28
            dd = e["a"][e["a"].split == split].set_index("target").reindex(tg)
            for i, t in enumerate(tg):
                if t not in dd.index or pd.isna(dd.loc[t, "rel_gain_pct"]):
                    continue
                r = dd.loc[t]
                lo, hi = 100 * r.ci_low / r.S3_error, 100 * r.ci_high / r.S3_error
                sig = bool(r.salmon_helps or r.salmon_hurts)
                ax.plot([lo, hi], [i + dy] * 2, color=col, lw=2, solid_capstyle="round", zorder=2)
                ax.plot(r.rel_gain_pct, i + dy, "o", ms=6.5, mfc=col if sig else SURF, mec=col, mew=2, zorder=3)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(title, color=INK, fontsize=10.5, loc="left")
        ax.set_xlabel("Error reduction from adding salmon history (%)", color=MUTED, fontsize=9)
        ax.tick_params(colors=MUTED, length=0)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_yticks(range(len(tg)))
    axes[0].set_yticklabels([tlabel(t).replace("$t{+}1$", "t+1").replace("mean $t{+}1..3$", "mean t+1..3") for t in tg], color=INK, fontsize=8.5)
    axes[0].invert_yaxis()
    h = [plt.Line2D([], [], marker="o", ls="-", color=c, ms=7, lw=2, label=l) for c, _, l in sets]
    h.append(plt.Line2D([], [], marker="o", ls="", color=MUTED, mfc=SURF, ms=7, mew=2, label="Hollow: interval includes 0"))
    fig.legend(handles=h, loc="upper center", ncol=min(len(h), 3), frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / fname, dpi=170, facecolor=SURF)
    plt.close(fig)


# ---------------------------------------------------------------- experiments 3 and 3b
def nb_text(nb_path: Path) -> str:
    cells = json.loads(Path(nb_path).read_text())["cells"]
    return "\n".join("".join(o.get("text", [])) for c in cells for o in c.get("outputs", []) if o.get("output_type") == "stream")


def pair_counts(nb_path: Path) -> dict:
    t = nb_text(nb_path)
    m = re.search(r"pairs tested \(>= 10 common surveyed years\): ([\d,]+) in (\d+) ocean entries;\s+q < 0.05: ([\d,]+);\s+and presence gap >= 0.2: ([\d,]+) pairs in (\d+) entries, (\d+) distinct sites", t)
    k = re.search(r"in significant pairs: median common years (\d+), mean presence share high ([\d.]+) vs low ([\d.]+), median distance (\d+) km", t)
    c = re.search(r"comparison set: ([\d,]+) sites in (\d+) ocean-entry groups\s+\(present (\d+), intermittent/rare (\d+)\)", t)
    f = lambda s: int(s.replace(",", ""))
    return dict(tested=f(m[1]), entries_tested=int(m[2]), q05=f(m[3]), pairs=f(m[4]), entries=int(m[5]), sites=int(m[6]),
                med_years=int(k[1]), share_high=float(k[2]), share_low=float(k[3]), med_km=int(k[4]),
                set_sites=f(c[1]), set_groups=int(c[2]), n_present=int(c[3]), n_inter=int(c[4]))


def exp3(d: Path):
    p = pd.read_csv(d / "results_primary.csv").set_index("outcome")
    pr = pd.read_csv(d / "results_pairs.csv").set_index("outcome")
    rob = pd.read_csv(d / "robustness_q_values.csv")
    rob = rob.rename(columns={rob.columns[0]: "key"}).set_index("key")
    robp = pd.read_csv(d / "robustness_pairs_q_values.csv")
    robp = robp.rename(columns={robp.columns[0]: "key"}).set_index("key")
    nb = d / "executed_exp3.ipynb"
    return {"p": p, "pr": pr, "rob": rob, "robp": robp, "pc": pair_counts(nb if nb.exists() else ROOT / "ocean_entry_experiment.ipynb"),
            "groups": int(p.adj_n_groups.max()), "sites": int(p.adj_n_sites.max())}


def q_cell(eff, q):
    s = f"{pm(eff)}\\,({q:.3f})"
    return r"\hl{" + s + "}" if q < 0.05 else s


def outcome_table(items, key):
    """items: list of exp3 dicts; key 'p' or 'pr'. Cells: adjusted effect (q)."""
    base = items[0][key]
    rows = []
    for kind in ("level", "change"):
        for o in base[base.kind == kind].index:
            rows.append(f"{esc(base.loc[o, 'label'])} & " + " & ".join(q_cell(e[key].loc[o, "adj_std_effect"], e[key].loc[o, "adj_q"]) for e in items) + r" \\")
        if kind == "level":
            rows.append(r"\midrule")
    return "\n".join(rows)


# ---------------------------------------------------------------- old vs new comparison
def diff_outcomes(a: dict, b: dict, key: str) -> dict:
    """Compare adjusted standardised effects and q-values of two exp3 results (same outcomes)."""
    ea, eb = a[key].adj_std_effect, b[key].adj_std_effect.reindex(a[key].index)
    qa, qb = a[key].adj_q, b[key].adj_q.reindex(a[key].index)
    d = eb - ea
    flips = [esc(a[key].loc[o, "label"]) for o in a[key].index if (qa[o] < 0.05) != (qb[o] < 0.05)]
    return dict(corr=float(np.corrcoef(ea, eb)[0, 1]), same_sign=int((np.sign(ea) == np.sign(eb)).sum()), n=len(ea),
                mean_abs=float(d.abs().mean()), max_abs=float(d.abs().max()), max_label=esc(a[key].loc[d.abs().idxmax(), "label"]),
                flips=flips, sig_a=int((qa < 0.05).sum()), sig_b=int((qb < 0.05).sum()),
                rank_corr=float(ea.rank().corr(eb.rank())))


def diff_table(old: dict, new: dict, ctrl: dict, key: str, top: int = 6) -> str:
    """Outcomes with the largest change old -> new: effect (q) old, control, new, and the two shifts."""
    o, n, c = old[key], new[key].reindex(old[key].index), ctrl[key].reindex(old[key].index)
    d = (n.adj_std_effect - o.adj_std_effect).abs().sort_values(ascending=False).head(top).index
    rows = []
    for k in d:
        rows.append(f"{esc(o.loc[k, 'label'])} & {q_cell(o.loc[k, 'adj_std_effect'], o.loc[k, 'adj_q'])} & {q_cell(c.loc[k, 'adj_std_effect'], c.loc[k, 'adj_q'])} & "
                    f"{q_cell(n.loc[k, 'adj_std_effect'], n.loc[k, 'adj_q'])} & {pm(c.loc[k, 'adj_std_effect'] - o.loc[k, 'adj_std_effect'])} & "
                    f"{pm(n.loc[k, 'adj_std_effect'] - c.loc[k, 'adj_std_effect'])} \\\\")
    return "\n".join(rows)


def diff_exp12(old: dict, new: dict) -> dict:
    """Compare temporal-test skill (same 2017+ test rows in both panels) and ablation counts."""
    a, b = old["skill_temporal_test"], new["skill_temporal_test"].reindex(old["skill_temporal_test"].index)
    d = b - a
    flips = [tlabel(t) for t in a.index if (a[t] > 0) != (b[t] > 0)]
    return dict(corr=float(np.corrcoef(a, b)[0, 1]), mean_abs=float(d.abs().mean()), max_abs=float(d.abs().max()),
                max_label=tlabel(d.abs().idxmax()), mean_signed=float(d.mean()), flips=flips,
                better=int((d > 0.5).sum()), worse=int((d < -0.5).sum()), n=len(d))
