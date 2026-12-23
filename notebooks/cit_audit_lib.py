"""Shared functions for the CIT audit prioritisation notebooks 03-05 (blueprint v2).

Main model (cost-sensitive): value d_i = alpha w_i R_i - (1 - w_i) theta lam c_i - lam c_i, where
s_i is the directional Isolation Forest anomaly score, w_i = sigmoid(b0 + beta1 * standardised s_i) a risk weight
(an assumed monotone transform of s_i with mean pi; not a calibrated probability), and R_i the peer-benchmarked
exposure measured as tax at stake. Comparison model (assumption-free): v_i = s_i * R_i.
"""
import numpy as np
import pandas as pd
import highspy
from scipy.optimize import brentq

COST_DAYS = {"medium": 5, "large": 15}            # auditor-days by statutory size band (assumption)
PEER_LEVELS = [["Division", "TaxOffice", "year"], ["Division", "year"], ["Division"]]
PEER_FEATS = ["gm", "oer", "tpm", "par", "atr"]
DIRECTIONAL = ["lower_margin_than_peers", "lower_gross_margin", "higher_expenses_than_peers",
               "lower_add_backs", "margin_drop", "turnover_drop", "loss", "persistent_loss"]
TWO_SIDED = ["gm", "oer", "tpm", "par", "oir", "atr", "apr", "log_turnover", "loss",
             "d_log_turnover", "d_pbt", "d_tpm", "persistent_loss",
             "gm_z", "oer_z", "tpm_z", "par_z", "atr_z"]


# ---------------- peer groups and exposure ----------------
def peer_deviations(df, min_peer=30, margin_q=0.5):
    """Robust peer z-scores (median/MAD) with fallback sector x office x year -> sector x year -> sector.
    Also stores tpm_bench, the peer benchmark margin at quantile margin_q (0.5 = median)."""
    out = df.copy()
    out["peer_level"] = -1
    for k, keys in enumerate(PEER_LEVELS):
        size = out.groupby(keys)["Turnover"].transform("size")
        out.loc[(out.peer_level == -1) & (size >= min_peer), "peer_level"] = k
    out.loc[out.peer_level == -1, "peer_level"] = 2
    for f in PEER_FEATS:
        out[f + "_z"] = np.nan; out[f + "_med"] = np.nan
    out["tpm_bench"] = np.nan
    out["_tpm_raw"] = declared_margin(out)        # benchmark uses the unclipped margin (winsorising is for features only)
    for k, keys in enumerate(PEER_LEVELS):
        m = out.peer_level == k
        g = [out[c] for c in keys]
        for f in PEER_FEATS:
            med = out.groupby(keys)[f].transform("median")
            mad = (out[f] - med).abs().groupby(g).transform("median")
            z = (out[f] - med) / (1.4826 * mad).where(mad > 0)
            out.loc[m, f + "_z"] = z[m].clip(-10, 10)
            out.loc[m, f + "_med"] = med[m]
        bench = out.groupby(keys)["_tpm_raw"].transform(lambda s: s.quantile(margin_q)) if margin_q != 0.5 else out.groupby(keys)["_tpm_raw"].transform("median")
        out.loc[m, "tpm_bench"] = bench[m]
    return out.drop(columns="_tpm_raw")


def declared_margin(df):
    """Declared taxable margin TP/T from the raw fields, not the winsorised feature column."""
    return df["Total Profit"] / df["Turnover"]


def tax_at_stake(df):
    """R_i = rate x turnover x max(declared taxable margin, peer benchmark margin), floored at zero."""
    bench = df["tpm_bench"] if "tpm_bench" in df else df["tpm_med"]
    m = np.maximum(bench.clip(lower=0), declared_margin(df).clip(lower=0))   # unclipped: a 60% margin is valued at 60%, not at the 30% winsor limit
    return df["cit_rate"] * df["Turnover"] * m


def peer_gap(df):
    """Ablation: max(0, rate x turnover x peer benchmark margin - declared CIT)."""
    bench = df["tpm_bench"] if "tpm_bench" in df else df["tpm_med"]
    return (df["cit_rate"] * df["Turnover"] * bench.clip(lower=0) - df["CIT"]).clip(lower=0)


# ---------------- feature matrices ----------------
def directional_matrix(df):
    """Only deviations in the direction of understated taxable profit; missing means no evidence (0)."""
    X = pd.DataFrame({
        "lower_margin_than_peers":    (-df["tpm_z"]).clip(lower=0),
        "lower_gross_margin":         (-df["gm_z"]).clip(lower=0),
        "higher_expenses_than_peers":  df["oer_z"].clip(lower=0),
        "lower_add_backs":            (-df["par_z"]).clip(lower=0),
        "margin_drop":                (-df["d_tpm"]).clip(lower=0),
        "turnover_drop":              (-df["d_log_turnover"]).clip(lower=0),
        "loss":                        df["loss"],
        "persistent_loss":             df["persistent_loss"],
    }, index=df.index)
    return X.fillna(0)


def two_sided_matrix(df, train_median=None):
    X = df[TWO_SIDED].copy()
    for c in ["apr", "atr", "d_log_turnover", "gm_z"]:
        X[c + "_missing"] = X[c].isna().astype(int)
    if train_median is None:
        train_median = X.median()
    return X.fillna(train_median), train_median


# ---------------- selection algorithms ----------------
def tier_enumeration(v, c, B):
    """Exact 0-1 knapsack when integer costs take at most three distinct values (Proposition 2).
    Items must have v > 0. Two tiers: O(n log n + B/c_max). Three tiers: O(n log n + (B/c_1)(B/c_2))."""
    v = np.asarray(v, float); c = np.asarray(c).astype(int)
    tiers = sorted(np.unique(c), reverse=True)
    if len(tiers) > 3:
        raise ValueError("tier_enumeration handles at most three cost values")
    idx, pref = [], []
    for t in tiers:
        ii = np.where(c == t)[0]; ii = ii[np.argsort(-v[ii], kind="stable")]
        idx.append(ii); pref.append(np.concatenate([[0.0], np.cumsum(v[ii])]))
    if len(tiers) == 1:
        k = min(len(idx[0]), B // tiers[0]); return np.sort(idx[0][:k]), pref[0][k]
    if len(tiers) == 2:
        n1 = np.arange(min(len(idx[0]), B // tiers[0]) + 1)
        n2 = np.minimum(len(idx[1]), (B - tiers[0] * n1) // tiers[1])
        vals = pref[0][n1] + pref[1][n2]; j = int(np.argmax(vals))
        return np.sort(np.concatenate([idx[0][:n1[j]], idx[1][:n2[j]]])), vals[j]
    best_val, best = -1.0, (0, 0, 0)
    for a in range(min(len(idx[0]), B // tiers[0]) + 1):
        r = B - tiers[0] * a
        b = np.arange(min(len(idx[1]), r // tiers[1]) + 1)
        d = np.minimum(len(idx[2]), (r - tiers[1] * b) // tiers[2])
        vals = pref[0][a] + pref[1][b] + pref[2][d]; j = int(np.argmax(vals))
        if vals[j] > best_val: best_val, best = vals[j], (a, int(b[j]), int(d[j]))
    return np.sort(np.concatenate([idx[k][:best[k]] for k in range(3)])), best_val


def select_knapsack(v, c, B):
    """Exact P1 selection: keep items with v > 0 and c <= B, solve by tier enumeration. Returns positions."""
    v = np.asarray(v, float); c = np.asarray(c).astype(int)
    cand = np.where((v > 0) & (c <= B))[0]
    if len(cand) == 0:
        return cand
    S, _ = tier_enumeration(v[cand], c[cand], B)
    return cand[S]


def fill_in_order(order, c, B):
    """Take items in the given order while they fit; skip ones that do not and keep going."""
    take, used, cmin = [], 0, int(np.min(c))
    for i in order:
        if used + c[i] <= B:
            take.append(i); used += c[i]
            if B - used < cmin:
                break
    return np.array(take, dtype=int)


def modified_greedy(v, c, B):
    """Better of the ratio-ordered greedy fill and the best single item (Proposition 3)."""
    v = np.asarray(v, float); c = np.asarray(c).astype(int)
    S = fill_in_order(np.argsort(-v / c, kind="stable"), c, B)
    fits = np.where(c <= B)[0]; single = fits[np.argmax(v[fits])]
    return (S, v[S].sum()) if v[S].sum() >= v[single] else (np.array([single]), v[single])


def milp_knapsack(v, c, B, extra_rows=None, time_limit=60):
    """0-1 knapsack MILP solved by HiGHS. extra_rows: list of (index_array, upper_bound) for sum x_i <= ub.
    Returns (selection, value, status); selection is None if no feasible solution within the time limit."""
    n = len(v)
    h = highspy.Highs(); h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit)); h.setOptionValue("mip_rel_gap", 1e-9)
    inf = highspy.kHighsInf
    h.addVars(n, np.zeros(n), np.ones(n))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), -np.asarray(v, float))
    h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.array([highspy.HighsVarType.kInteger] * n))
    h.addRow(-inf, float(B), n, np.arange(n, dtype=np.int32), np.asarray(c, float))
    for ii, ub in (extra_rows or []):
        ii = np.asarray(ii, dtype=np.int32); h.addRow(-inf, float(ub), len(ii), ii, np.ones(len(ii)))
    h.run()
    status = h.modelStatusToString(h.getModelStatus())
    if h.getInfo().primal_solution_status != 2:
        return None, np.nan, status
    x = np.array(h.getSolution().col_value) > 0.5
    return np.where(x)[0], np.asarray(v)[x].sum(), status


# ---------------- cost-sensitive model (main) ----------------
sig = lambda z: 1 / (1 + np.exp(-z))
BASE = dict(pi=0.10, beta1=1.0, alpha=0.5, lam=100_000, theta=1.0)   # all assumptions; see Table 4


def risk_weight(s, pi=0.10, beta1=1.0):
    """w_i = sigmoid(b0 + beta1 * standardised s_i), b0 chosen so that mean(w) = pi. Keeps the ranking of s."""
    s = np.asarray(s, float)
    z = (s - s.mean()) / s.std(ddof=1)
    b0 = brentq(lambda b: sig(b + beta1 * z).mean() - pi, -30, 30)
    return sig(b0 + beta1 * z)


def cost_sensitive_value(s, R, c, pi=0.10, beta1=1.0, alpha=0.5, lam=100_000, theta=1.0):
    """Net audit value under assumed costs: alpha w R - (1 - w) theta lam c - lam c (naira)."""
    w = risk_weight(s, pi, beta1)
    c = np.asarray(c, float)
    return alpha * w * np.asarray(R, float) - (1 - w) * theta * lam * c - lam * c
