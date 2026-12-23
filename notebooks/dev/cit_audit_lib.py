"""Shared functions for the CIT audit prioritisation notebooks (Stages 3-4)."""
import numpy as np
import pandas as pd
import highspy
from scipy.optimize import brentq

COST_DAYS = {"medium": 5, "large": 15, "very_large": 40}
PEER_LEVELS = [["Division", "TaxOffice", "year"], ["Division", "year"], ["Division"]]
PEER_FEATS = ["gm", "oer", "tpm", "par", "atr"]

sig = lambda z: 1 / (1 + np.exp(-z))


def calibrate(s, pi, beta1):
    """Monotone link from anomaly score to risk: p = sigmoid(b0 + beta1 * standardised s), mean(p) = pi."""
    z = (s - np.mean(s)) / np.std(s, ddof=1)
    b0 = brentq(lambda b: sig(b + beta1 * z).mean() - pi, -30, 30)
    return sig(b0 + beta1 * z), b0


def net_benefit(p, R, tier, alpha, lam, theta, cost_days=COST_DAYS):
    """Expected net benefit of an audit: alpha p R - (1 - p) kappa - lam c, with kappa = theta lam c."""
    c = pd.Series(tier).map(cost_days).to_numpy()
    kappa = theta * lam * c
    return alpha * p * R - (1 - p) * kappa - lam * c, c, kappa


def tier_enumeration(v, c, B):
    """Exact 0-1 knapsack when costs take at most three integer values. Items must have v > 0."""
    u = np.unique(c)
    tiers = sorted(u, reverse=True) + [None] * (3 - len(u))
    idx, pref = [], []
    for t in tiers:
        ii = np.where(c == t)[0] if t is not None else np.array([], dtype=int)
        ii = ii[np.argsort(-v[ii])]
        idx.append(ii); pref.append(np.concatenate([[0.0], np.cumsum(v[ii])]))
    cost = [int(t) if t is not None else 10**12 for t in tiers]
    best_val, best = -1.0, (0, 0, 0)
    for n1 in range(min(len(idx[0]), B // cost[0]) + 1):
        r1 = B - cost[0] * n1
        n2 = np.arange(min(len(idx[1]), r1 // cost[1]) + 1)
        n3 = np.minimum(len(idx[2]), (r1 - cost[1] * n2) // cost[2])
        vals = pref[0][n1] + pref[1][n2] + pref[2][n3]
        j = int(np.argmax(vals))
        if vals[j] > best_val:
            best_val, best = vals[j], (n1, int(n2[j]), int(n3[j]))
    return np.sort(np.concatenate([idx[k][:best[k]] for k in range(3)])), best_val


def select_knapsack(delta, c, B):
    """Cost-sensitive selection: drop returns with delta <= 0, then solve exactly. Returns row positions."""
    cand = np.where(delta > 0)[0]
    if len(cand) == 0:
        return cand
    S, _ = tier_enumeration(delta[cand], c[cand].astype(int), B)
    return cand[S]


def fill_in_order(order, c, B):
    """Take items in the given order while they fit; skip ones that do not and keep going."""
    take, used, cmin = [], 0, c.min()
    for i in order:
        if used + c[i] <= B:
            take.append(i); used += c[i]
            if B - used < cmin:
                break
    return np.array(take, dtype=int)


def milp_knapsack(v, c, B, extra_rows=None, time_limit=60):
    """0-1 knapsack MILP solved by HiGHS. extra_rows: list of (index_array, upper_bound) rows sum x_i <= ub."""
    n = len(v)
    h = highspy.Highs(); h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit)); h.setOptionValue("mip_rel_gap", 1e-9)
    inf = highspy.kHighsInf
    h.addVars(n, np.zeros(n), np.ones(n))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), -np.asarray(v, float))
    h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.array([highspy.HighsVarType.kInteger] * n))
    h.addRow(-inf, float(B), n, np.arange(n, dtype=np.int32), np.asarray(c, float))
    for ii, ub in (extra_rows or []):
        ii = np.asarray(ii, dtype=np.int32)
        h.addRow(-inf, float(ub), len(ii), ii, np.ones(len(ii)))
    h.run()
    status = h.modelStatusToString(h.getModelStatus())
    if h.getInfo().primal_solution_status != 2:
        return None, np.nan, status
    x = np.array(h.getSolution().col_value) > 0.5
    return np.where(x)[0], np.asarray(v)[x].sum(), status


def peer_deviations(df, min_peer=30):
    """Robust peer z-scores and medians with fallback sector x office x year -> sector x year -> sector."""
    out = df.copy()
    out["peer_level"] = -1
    for k, keys in enumerate(PEER_LEVELS):
        size = out.groupby(keys)["Turnover"].transform("size")
        out.loc[(out.peer_level == -1) & (size >= min_peer), "peer_level"] = k
    out.loc[out.peer_level == -1, "peer_level"] = 2
    for f in PEER_FEATS:
        out[f + "_z"] = np.nan; out[f + "_med"] = np.nan
    for k, keys in enumerate(PEER_LEVELS):
        m = out.peer_level == k
        for f in PEER_FEATS:
            med = out.groupby(keys)[f].transform("median")
            mad = (out[f] - med).abs().groupby([out[k_] for k_ in keys]).transform("median")
            z = (out[f] - med) / (1.4826 * mad).where(mad > 0)
            out.loc[m, f + "_z"] = z[m].clip(-10, 10)
            out.loc[m, f + "_med"] = med[m]
    return out


def exposure(df):
    implied = df["cit_rate"] * df["Turnover"] * df["tpm_med"].clip(lower=0)
    return (implied - df["CIT"]).clip(lower=0)


TWO_SIDED = ["gm", "oer", "tpm", "par", "oir", "atr", "apr", "log_turnover", "loss",
             "d_log_turnover", "d_pbt", "d_tpm", "persistent_loss",
             "gm_z", "oer_z", "tpm_z", "par_z", "atr_z"]


def two_sided_matrix(df, train_median=None):
    X = df[TWO_SIDED].copy()
    for c in ["apr", "atr", "d_log_turnover", "gm_z"]:
        X[c + "_missing"] = X[c].isna().astype(int)
    if train_median is None:
        train_median = X.median()
    return X.fillna(train_median), train_median


def directional_matrix(df):
    """Only deviations in the direction of understated taxable profit; missing means no evidence (0)."""
    X = pd.DataFrame({
        "lower_margin_than_peers":   (-df["tpm_z"]).clip(lower=0),
        "lower_gross_margin":        (-df["gm_z"]).clip(lower=0),
        "higher_expenses_than_peers": df["oer_z"].clip(lower=0),
        "lower_add_backs":           (-df["par_z"]).clip(lower=0),
        "margin_drop":               (-df["d_tpm"]).clip(lower=0),
        "turnover_drop":             (-df["d_log_turnover"]).clip(lower=0),
        "loss":                      df["loss"],
        "persistent_loss":           df["persistent_loss"],
    })
    return X.fillna(0)


def tax_at_stake(df):
    """Expected CIT at stake if the return is understated: statutory rate x turnover x the larger of the
    declared taxable margin and the peer median margin. Unlike the peer gap, it does not vanish for a
    company whose margin stays above its peers' after understatement."""
    m = np.maximum(df["tpm_med"].clip(lower=0), df["tpm"].clip(lower=0))
    return df["cit_rate"] * df["Turnover"] * m
