# Pooled HGB, environments 60–71 and sensitivity experiments

The pooled HGB search uses the app-visible features, 15 configurations, three-fold cross-validation grouped by environment and path, and the shared seed-0 sample of up to 150,000 training orders. The final fit uses all pooled training paths and reports an MSE for each environment. Each Track B environment has its own grouped search and a separate parameter file. The app-visible and full-state fits share those selected parameters. Paths 0–19 train the models, 20–24 supply validation data, and 25–29 supply the final test data.

The overfit tables report both absolute MSEs and their validation-to-training ratio. Distance-weighted kNN can reproduce the training label at zero distance, giving it a very small denominator. The coverage check extracts each environment and method above the group's suggested ratio of 3. [Flagged validation ratios](validation_flags.csv) · [Full validation records](../../../results_full/validation)

The solver warning log identifies fits that reached the shared iteration limit before satisfying their convergence criterion. The submitted MSEs use the original selected parameters and iteration limits. [Solver warnings](solver_warnings.csv)

## Sensitivity designs

- **Seed replicates.** At app share 0.50, cross the three standard traffic loads with FCFS, app-thresh5 and dine-protect3. Repeat each setting on three independent blocks of 30 paths and run the full per-environment Ridge and HGB protocol for each replicate. For baseline environment `e`, replicate `r` (1–3) and local path `j` (0–29), the simulation seed is `10000*e + 30*r + j`. The results include the three test MSEs, their mean and their sample standard deviation for each method and feature scope. [Seed summary](../../../results_full_robustness/seed_summary.csv)
- **Threshold sweep.** In all nine load and app-share regimes, simulate `b = 3, 5, 8` for app admission and `k = 2, 3, 5` for dine-in protection, plus FCFS. The nominal thresholds are 5 and 3. All seven policies share the same initial random seed for a given regime and path, `10000*e_fcfs + 120 + j`. The output records counts, service-rate estimates and sojourn statistics by path. [Sweep path statistics](../../../results_full_sweep/path_stats.csv)

The full simulator reports FCFS conservation by traffic load. The replicate-level check also shows the spread of path means within each fixed seed block. The first high-load replicate crosses the 15% tolerance and contains a long upper tail of path means. All three replicates contribute to the sensitivity summary. The short baseline smoke simulation also crossed the tolerance on its four FCFS paths. The formal baseline passes at every load. [Conservation by replicate](../../../results_full_robustness/fcfs_by_seed.csv)

## Reproduction

Run from the repository root with Python 3.12. The submitted run used Windows x64, Python 3.12.3, the core lockfile and the versions of XGBoost, LightGBM and Interpret recorded in the existing runtime constraints.

```powershell
uv sync --frozen --python 3.12.3
$py = '.\.venv\Scripts\python.exe'
uv pip install --python $py --constraint docs/contributions/Abu28582/requirements.runtime.txt xgboost interpret lightgbm --index-url https://pypi.org/simple
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:LOKY_MAX_CPU_COUNT = '6'
$env:PROCESSOR_ARCHITECTURE = 'AMD64'
$cv = @'
from joblib import parallel_config
with parallel_config(backend='threading'):
    import validate
    validate.SEARCH_N_JOBS = 6
    validate.main()
'@
$fit = @'
from joblib import parallel_config
with parallel_config(backend='threading'):
    import analyze_full
    analyze_full.main()
'@

& $py run_full.py --scale smoke --workers 4
& $py -c $cv results_smoke --pooled-only --methods HGB --n-train 2 --n-val 1 --tag check_a
& $py -c $fit results_smoke --pooled-only --methods HGB --n-train 2 --n-val 1 --tag check_a --params results_smoke/validation/best_params_pooled.check_a.json
& $py -c $cv results_smoke --envs 0 --n-train 2 --n-val 1 --tag check_b
& $py -c $fit results_smoke --envs 0 --n-train 2 --n-val 1 --tag check_b --params results_smoke/validation/best_params_env.check_b.json

& $py run_full.py --scale full --workers 8
& $py -c $cv --pooled-only --methods HGB --tag kongyi_hgb
& $py -c $fit --pooled-only --methods HGB --tag kongyi_hgb --params results_full/validation/best_params_pooled.kongyi_hgb.json
foreach ($e in 60..71) {
    $tag = "kongyi_e$e"
    & $py -c $cv --envs $e --tag $tag
    if ($LASTEXITCODE) { throw "Validation failed for environment $e" }
    & $py -c $fit --envs $e --tag $tag --params "results_full/validation/best_params_env.$tag.json"
    if ($LASTEXITCODE) { throw "Evaluation failed for environment $e" }
}

foreach ($design in 'robustness','sweep') {
    & $py run_full.py --scale smoke --design $design --workers 4
    & $py run_full.py --scale full --design $design --workers 6
}
& $py -c $cv results_full_robustness --envs 0-26 --methods Ridge,HGB --tag kongyi_seeds
& $py -c $fit results_full_robustness --envs 0-26 --methods Ridge,HGB --tag kongyi_seeds --params results_full_robustness/validation/best_params_env.kongyi_seeds.json
& $py docs/contributions/kongyi-Kub/summarize_seeds.py
& $py docs/contributions/kongyi-Kub/check_results.py
```

Six joblib threads allowed the searches to run under the Unicode workspace path. For environments 64–71, independent CV jobs read the original rows for paths 0–24 from their target environment. Each final fit used all 30 paths of its target environment, the full path statistics and its saved parameters. Some fits read a smaller Parquet view that also retained path 0 of every other environment for the evaluator's environment index. The target rows in these views were checked for Arrow table equality against the original input. The all-method smoke check reproduced the full-input test table within `1e-12`. The commands above read the entire canonical grid and use the same environment and path masks.

The timing table records the elapsed seconds printed by each simulation, CV run and final fit, together with its input scope. Independent jobs overlapped in time. [Checkpoint times](run_times.csv)

Codex assisted with execution, the sensitivity-grid implementation and checks of the generated records.
