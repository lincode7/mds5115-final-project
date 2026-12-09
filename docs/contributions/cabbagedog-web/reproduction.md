# Reproduction notes: cabbagedog-web

Schema: `v2-2026-11-30-les-fix`. Python: 3.12.16. Regenerate the full simulation locally; keep `paths.parquet` untracked. The committed `path_stats.csv` is the derived input required by the later stage-3 merge.

Install the optional model packages used by this fragment with the project's standard `uv run --with` workflow. Recorded versions from the experiment run: XGBoost 3.4.1, LightGBM 4.7.0, InterpretML 0.7.8.

From the repository root, the stage-2 commands for this contribution are:

```powershell
uv run python run_full.py
uv run --with xgboost --with interpret --with lightgbm python validate.py --pooled-only --methods XGBoost,LightGBM --tag cabbagedog-web
uv run --with xgboost --with interpret --with lightgbm python analyze_full.py --pooled-only --methods XGBoost,LightGBM --tag cabbagedog-web --params results_full/validation/best_params_pooled.cabbagedog-web.json
uv run --with xgboost --with interpret --with lightgbm python validate.py --envs 24-35 --tag cabbagedog-web
uv run --with xgboost --with interpret --with lightgbm python analyze_full.py --envs 24-35 --tag cabbagedog-web --params results_full/validation/best_params_env.cabbagedog-web.json
```

Parameter selection used grouped CV on train/validation paths. The held-out test evaluation was run once after freezing the selected parameters. Do not use test losses to tune or select a rerun. Stage 3 (`merge_fragments.py`) is intentionally left to run once the complete group matrix is available.

Coverage in this fragment: 2 pooled methods × 72 environments, and environments 24–35 × 15 methods (180 environment records). Pooled CV selected XGBoost `{subsample: 1.0, n_estimators: 200, max_depth: 4, learning_rate: 0.05}` and LightGBM `{num_leaves: 15, n_estimators: 400, min_child_samples: 40, learning_rate: 0.05}`. Mean pooled CV MSE was 265.013 for XGBoost and 278.629 for LightGBM.

Diagnostics are retained as generated. Thirteen of 120 env-model train/validation ratios exceed the suggested threshold of 3: ten kNN, two LightGBM, and one RandomForest records. The largest ratios are driven by near-zero kNN training MSE. The pooled models' ratios are below 3. The run also emitted LASSO convergence and ANN maximum-iteration warnings; no manual parameter changes or favorable reruns were made.
