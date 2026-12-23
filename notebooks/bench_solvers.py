"""Time and peak memory of one solution method on a random subset of returns.
Usage: python bench_solvers.py <method: tier|greedy|highs|ortools> <n> <seed> [time_limit]
Prints one JSON line. On Linux the peak resident set size is reset after the data are loaded, so\nmethod_memory_mb = peak during the method minus resident size before it. Elsewhere the peak covers the whole process."""
import sys, json, time, os
import numpy as np, pandas as pd
from cit_audit_lib import tier_enumeration, modified_greedy, milp_knapsack

def reset_peak():
    """Linux: reset the peak resident set size so it measures the method only."""
    try:
        with open("/proc/self/clear_refs", "w") as f: f.write("5")
        return True
    except OSError:
        return False

def rss_mb():
    try:
        import psutil; return psutil.Process().memory_info().rss / 1024 ** 2
    except ImportError:
        return float("nan")

def peak_mb():
    try:                                                  # Linux: VmHWM after reset_peak()
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"): return int(line.split()[1]) / 1024
    except OSError:
        pass
    try:
        import resource                                   # Linux / macOS
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 if sys.platform != "darwin" else r / 1024 ** 2
    except ImportError:                                   # Windows
        import psutil
        return psutil.Process().memory_info().peak_wset / 1024 ** 2

method, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tl = float(sys.argv[4]) if len(sys.argv) > 4 else 60
here = os.path.dirname(os.path.abspath(__file__))
df = pd.read_parquet(os.path.join(here, "..", "data", "scores_all.parquet"))
df["v"] = df.s * df.R
df = df[df.v > 0]
sub = df.sample(n=min(n, len(df)), random_state=seed)
v, c = sub.v.to_numpy(), sub.c.to_numpy().astype(int)
B = int(0.01 * len(sub) * c.mean())
n_sub = len(sub)
del df, sub
import gc; gc.collect()
reset_ok = reset_peak()
rss_before = rss_mb()
t0 = time.perf_counter()
status, value = "n/a", np.nan
if method == "tier":
    _, value = tier_enumeration(v, c, B); status = "Optimal"
elif method == "greedy":
    _, value = modified_greedy(v, c, B); status = "Heuristic"
elif method == "highs":
    _, value, status = milp_knapsack(v, c, B, time_limit=tl)
elif method == "ortools":                      # dedicated knapsack branch and bound; integer values (naira)
    from ortools.algorithms.python import knapsack_solver as ks
    solver = ks.KnapsackSolver(ks.SolverType.KNAPSACK_MULTIDIMENSION_BRANCH_AND_BOUND_SOLVER, "bb")
    solver.set_time_limit(tl)
    vi = np.round(v).astype(np.int64)
    solver.init(vi.tolist(), [c.tolist()], [B])
    value = float(solver.solve())
    status = "Optimal" if solver.is_solution_optimal() else "Time limit reached"
secs = time.perf_counter() - t0
print(json.dumps(dict(method=method, n=n_sub, budget_days=B, seconds=secs, value=float(value),
                      status=status, rss_before_mb=rss_before, peak_rss_mb=peak_mb(),
                      method_memory_mb=peak_mb() - rss_before, peak_reset=reset_ok)))
