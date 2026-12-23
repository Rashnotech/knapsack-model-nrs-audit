# CIT audit prioritisation: analysis notebooks (blueprint v3)

Run in order from the `notebooks/` folder (total about 45 minutes on two CPU cores):

1. `01_clean.ipynb`: anonymise, parse, size bands, data-quality checks (Table 1)
2. `02_features.ipynb`: deduplicate, audit population, bunching test, features, peer groups, winsorising limits
3. `03_scoring.ipynb`: directional Isolation Forest, stability grid and year-to-year stability, SHAP attribution,
   per-sector ablation, tax at stake and peer-rule variants (Tables 3, 4, 5; Figure 2)
4. `04_selection.ipynb`: cost-sensitive knapsack (main) and score x tax-at-stake knapsack (comparison);
   tier enumeration vs HiGHS vs greedy; baselines and ablations at four budgets; bootstrap; scalability with memory;
   office capacity (P2); sensitivity to every assumption (Tables 6, 7; Figures 3, 4, 5). The scalability step takes
   about 12 minutes because HiGHS runs to its time limit on large instances.
5. `05_synthetic_validation.ipynb`: expense inflation and turnover suppression, 50 runs each; paired intervals
   (Table 9; Figure 6). Three kinds of planting: expense inflation, turnover suppression, allowance overclaim

`cit_audit_lib.py` holds the shared functions; `bench_solvers.py` times one method in its own process (called by 04).
`dev/` holds the development notebooks that led to the directional score, the tax-at-stake measure and the
cost-sensitive main model. They are kept for the record; the paper's results come from 01-05.

Set `RAW_CSV` and `DATA_DIR` in the first code cell of notebook 01. Install with `pip install -r requirements.txt`.

`data/` in this package holds summary tables only. Running the notebooks also creates parquet files, fitted models in
`data/models/` and `SALT_DO_NOT_SHARE.txt`. Never share or commit those: they contain or derive from taxpayer-level records.


## Version 4 (22 Dec 2026): correction and reviewer checks

**Correction.** Tax at stake R_i, and the peer benchmark margin, were computed from the winsorised taxable margin, which is capped at the 99th training percentile (30.1%). For the 488 hold-out returns declaring a higher margin, R_i was understated. `cit_audit_lib.py` now computes both from the raw declared margin (`declared_margin`); winsorising applies to the anomaly features only. Notebooks 03-05 were re-run. Total hold-out tax at stake rises from N1,481.5bn to N1,724.7bn; anomaly scores are unchanged. Notebook 05 now uses the raw prior-year margin for year-on-year changes, as in 02_features.

**Notebook 06_reviewer_checks.ipynb** (uses `reviewer_lib.py`; outputs in `data/reviewer/`): joint parameter grid and rank stability; office-capacity scenarios; peer-group sizes, winsorising limits and missing-data treatment; synthetic validation with frozen peer statistics and two new mechanisms; rolling temporal evaluation; year-to-year stability diagnostics. Pre-correction outputs are kept in `data/pre_rawmargin/` for comparison.
