"""Functions for notebook 06 (reviewer checks). Built on cit_audit_lib; same definitions as notebooks 02-05.

Feature construction follows src/02_features.py: raw ratios, consecutive-year changes from raw values,
winsorising with limits from the training years only, then robust peer deviations computed separately for
each set of years (so no evaluation-year return enters a training-year peer group and vice versa).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from cit_audit_lib import *

RATIOS = ["gm", "oer", "ctr", "tpm", "par", "oir", "atr", "apr", "d_log_turnover", "d_pbt", "d_tpm"]
RAW_COLS = ["company_id", "year", "Division", "TaxOffice", "Turnover", "Cost Of Sales", "Gross Profit", "Other Income",
            "Operating Expenses", "Profit/Loss Before Tax", "Non-Current Assets", "Current Assets",
            "Profit Adjustments", "Assessable Profit", "Loss Relieved", "Capital Allowance Relieved",
            "Balancing Charge", "Total Profit", "CIT"]
N_TREES, PSI, SEED = 500, 4096, 20261221


def size_band(T):
    return np.select([T <= 25e6, T < 100e6], ["small", "medium"], "large")


def raw_ratios(df):
    """Unclipped ratios and flags for every row (same formulas as 02_features)."""
    T, PBT = df["Turnover"], df["Profit/Loss Before Tax"]
    A = df["Non-Current Assets"].clip(lower=0) + df["Current Assets"].clip(lower=0)
    out = df.copy()
    out["size_band"] = size_band(T)
    out["cit_rate"] = out.size_band.map({"small": 0.0, "medium": 0.20, "large": 0.30})
    out["gm"], out["oer"], out["ctr"] = df["Gross Profit"] / T, df["Operating Expenses"] / T, df["CIT"] / T
    out["tpm"], out["par"], out["oir"] = df["Total Profit"] / T, df["Profit Adjustments"] / T, df["Other Income"] / T
    out["atr"] = np.where(A > 0, T / A, np.nan)
    out["apr"] = np.where(PBT.abs() > 1e5, df["Assessable Profit"] / PBT, np.nan)
    out["log_turnover"], out["loss"] = np.log(T), (PBT < 0).astype(int)
    return out


def prior_table(hist):
    """Raw prior-year values by (company_id, year + 1), for consecutive-year changes."""
    h = raw_ratios(hist)[["company_id", "year", "Profit/Loss Before Tax", "tpm", "log_turnover"]].copy()
    h.columns = ["company_id", "next_year", "prev_pbt", "prev_tpm", "prev_log_t"]
    h["next_year"] = h["next_year"] + 1
    return h.set_index(["company_id", "next_year"])


def add_changes(df, prior):
    """Year-on-year changes, defined only when the company filed in the preceding year."""
    key = pd.MultiIndex.from_arrays([df.company_id, df.year])
    pv = prior.reindex(key)
    has = pv.prev_pbt.notna().to_numpy()
    PBT = df["Profit/Loss Before Tax"].to_numpy()
    df = df.copy()
    df["d_log_turnover"] = np.where(has, df.log_turnover.to_numpy() - pv.prev_log_t.to_numpy(), np.nan)
    df["d_pbt"] = np.where(has, (PBT - pv.prev_pbt.to_numpy()) / np.maximum(np.abs(pv.prev_pbt.to_numpy()), 1e6), np.nan)
    df["d_tpm"] = np.where(has, df.tpm.to_numpy() - pv.prev_tpm.to_numpy(), np.nan)
    df["persistent_loss"] = np.where(has, ((PBT < 0) & (pv.prev_pbt.to_numpy() < 0)).astype(float), np.nan)
    df["has_prior"] = has.astype(int)
    df["prev_pbt"] = pv.prev_pbt.to_numpy()
    return df


def winsor_limits(train_df, q=(0.01, 0.99)):
    if q is None:
        return {}
    return {c: tuple(float(x) for x in train_df[c].quantile(list(q))) for c in RATIOS}


def build(raw, prior, limits, min_peer=30, margin_q=0.5):
    """Raw returns -> features, peer deviations and tax at stake. Peer groups use only the rows passed in."""
    df = add_changes(raw_ratios(raw), prior)
    for c, (lo, hi) in limits.items():
        df[c] = df[c].clip(lo, hi)
    df = peer_deviations(df, min_peer=min_peer, margin_q=margin_q)
    df["R"], df["gap"] = tax_at_stake(df), peer_gap(df)
    df.loc[df.size_band == "small", ["R", "gap"]] = 0.0
    df["c"] = df.size_band.map({**COST_DAYS, "small": 5}).astype(int)
    return df


def fit_forest(X, seed=SEED, n_trees=N_TREES, psi=PSI):
    return IsolationForest(n_estimators=n_trees, max_samples=min(psi, len(X)), random_state=seed, n_jobs=-1).fit(X)


def score(model, X):
    return -model.score_samples(X)


# ---------------- frozen peer statistics ----------------
def peer_reference(df, min_peer=30):
    """Peer levels, medians, MADs and benchmark margin from an unplanted data set."""
    lev = peer_deviations(df, min_peer=min_peer)[["peer_level"]]
    tabs = {}
    raw_tpm = declared_margin(df)
    for k, keys in enumerate(PEER_LEVELS):
        g = df.assign(_tpm_raw=raw_tpm).groupby(keys)
        t = pd.DataFrame({f + "_med": g[f].median() for f in PEER_FEATS})
        for f in PEER_FEATS:
            t[f + "_mad"] = df.assign(_d=(df[f] - df.groupby(keys)[f].transform("median")).abs()).groupby(keys)["_d"].median()
        t["tpm_bench"] = g["_tpm_raw"].median()
        tabs[k] = t
    return lev.peer_level.to_numpy(), tabs


def peer_deviations_frozen(df, ref):
    """Peer deviations against statistics fixed before planting (ref from peer_reference on the unplanted rows)."""
    levels, tabs = ref
    out = df.copy()
    out["peer_level"] = levels
    for f in PEER_FEATS:
        out[f + "_z"] = np.nan; out[f + "_med"] = np.nan
    out["tpm_bench"] = np.nan
    for k, keys in enumerate(PEER_LEVELS):
        m = (out.peer_level == k).to_numpy()
        if not m.any():
            continue
        t = tabs[k].reindex(pd.MultiIndex.from_frame(out.loc[m, keys]) if len(keys) > 1 else out.loc[m, keys[0]])
        for f in PEER_FEATS:
            med, mad = t[f + "_med"].to_numpy(), t[f + "_mad"].to_numpy()
            z = (out.loc[m, f].to_numpy() - med) / np.where(mad > 0, 1.4826 * mad, np.nan)
            out.loc[m, f + "_z"] = np.clip(z, -10, 10)
            out.loc[m, f + "_med"] = med
        out.loc[m, "tpm_bench"] = t["tpm_bench"].to_numpy()
    return out


def build_frozen(raw, prior, limits, ref):
    df = add_changes(raw_ratios(raw), prior)
    for c, (lo, hi) in limits.items():
        df[c] = df[c].clip(lo, hi)
    df = peer_deviations_frozen(df, ref)
    df["R"], df["gap"] = tax_at_stake(df), peer_gap(df)
    df.loc[df.size_band == "small", ["R", "gap"]] = 0.0
    df["c"] = df.size_band.map({**COST_DAYS, "small": 5}).astype(int)
    return df


# ---------------- planting ----------------
KINDS_ORIGINAL = ["expense inflation", "turnover suppression", "allowance overclaim"]
KINDS_NEW = ["loss relief without history", "CIT computation understatement"]


def plant_raw(raw, kind, rng, prior):
    """Alter 1% of returns with positive taxable profit. Returns altered raw rows, planted positions, and the
    declared-CIT override for the planted rows (None = recompute at the statutory rate)."""
    df = raw.copy().reset_index(drop=True)
    n = len(df)
    TP = df["Total Profit"].to_numpy()
    eligible = TP > 0
    if kind == "loss relief without history":
        # relief claimed by a company whose preceding return shows no loss (or that has no preceding return)
        key = pd.MultiIndex.from_arrays([df.company_id, df.year])
        prev_pbt = prior.reindex(key).prev_pbt.to_numpy()
        eligible &= ~(prev_pbt < 0)
    pool = np.where(eligible)[0]
    planted = rng.choice(pool, size=min(int(0.01 * n), len(pool)), replace=False)
    cit_override = None
    draw = lambda: rng.uniform(0.4, 0.9, len(planted))      # same draw order as notebook 05
    if kind == "expense inflation":
        h = draw() * TP[planted]
        df.loc[planted, "Operating Expenses"] += h
        cols = ["Profit/Loss Before Tax", "Assessable Profit", "Total Profit"]
    elif kind == "turnover suppression":
        h = rng.uniform(0.3, 0.5, len(planted)) * df.loc[planted, "Turnover"].to_numpy()
        df.loc[planted, "Turnover"] -= h
        df.loc[planted, "Gross Profit"] -= h
        cols = ["Profit/Loss Before Tax", "Assessable Profit", "Total Profit"]
    elif kind == "allowance overclaim":
        h = draw() * TP[planted]
        df.loc[planted, "Capital Allowance Relieved"] += h
        cols = ["Total Profit"]
    elif kind == "loss relief without history":
        h = draw() * TP[planted]
        df.loc[planted, "Loss Relieved"] += h
        cols = ["Total Profit"]
    elif kind == "CIT computation understatement":
        # every reported figure unchanged; declared CIT set below the statutory rate on declared total profit
        h = None; cols = []
        rate = np.where(size_band(df.loc[planted, "Turnover"]) == "large", 0.30, 0.20)
        cit_override = (1 - draw()) * rate * TP[planted]
    else:
        raise ValueError(kind)
    for col in cols:
        df.loc[planted, col] -= h
    return df, planted, cit_override


def finish_planting(df, planted, cit0, cit_override):
    """Declared CIT for planted rows: recomputed at the statutory rate, or the override; returns hidden tax."""
    if cit_override is None:
        df.loc[planted, "CIT"] = df.loc[planted, "cit_rate"].to_numpy() * df.loc[planted, "Total Profit"].clip(lower=0).to_numpy()
    else:
        df.loc[planted, "CIT"] = cit_override
    df["ctr"] = df.CIT / df.Turnover
    df["R"], df["gap"] = tax_at_stake(df), peer_gap(df)
    df.loc[df.size_band == "small", ["R", "gap"]] = 0.0
    return np.maximum(cit0[planted] - df.loc[planted, "CIT"].to_numpy(), 0)


# ---------------- selection rules ----------------
MAIN, COMP = "Knapsack, cost-sensitive (P1)", "Knapsack, score x R (no assumed costs)"


def threshold_flags(df, cut):
    q = df[["Division"]].join(cut, on="Division")
    return ((df["loss"] == 1).astype(int) + (df.tpm < q.tpm_p10).astype(int) + (df.oer > q.oer_p90).astype(int)
            + (df.d_log_turnover < np.log(0.7)).astype(int)).to_numpy()


def core_selections(df, s, B, cut, rng, params=None):
    p = {**BASE, **(params or {})}
    R, c = df.R.to_numpy(), df.c.to_numpy()
    flags = threshold_flags(df, cut); tv = df.Turnover.to_numpy(); order = np.lexsort((-tv, -flags))
    out = {MAIN: select_knapsack(cost_sensitive_value(s, R, c, **p), c, B),
           COMP: select_knapsack(s * R, c, B),
           "Exposure only": fill_in_order(np.argsort(-R, kind="stable"), c, B),
           "Turnover first": fill_in_order(np.argsort(-tv, kind="stable"), c, B),
           "Score only": fill_in_order(np.argsort(-s, kind="stable"), c, B),
           "Threshold rules": fill_in_order(order[flags[order] > 0], c, B)}
    out["Random (mean of 10)"] = [fill_in_order(rng.permutation(len(df)), c, B) for _ in range(10)]
    return out


def hidden_found(sel, planted, hidden):
    hid = pd.Series(hidden, index=planted)
    hit = np.intersect1d(sel, planted)
    return hid.loc[hit].sum() / hid.sum() if hid.sum() > 0 else np.nan, len(hit) / len(planted)


def jaccard(a, b):
    a, b = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    return len(a & b) / max(len(a | b), 1)


def top_jaccard(a, b, q=0.01):
    k = max(1, int(round(q * len(a))))
    return jaccard(np.argsort(-a)[:k], np.argsort(-b)[:k])


def paired_ci(d, rng, reps=5000):
    d = np.asarray(d, float)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
