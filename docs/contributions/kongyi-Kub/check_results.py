"""Check the submitted experiment records without reading trajectories or refitting."""
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from analyze_full import FITTED_ALL, HEURISTICS, require_env_params, require_pooled_params
from run_full import fcfs_path_means
from sim import SCHEMA

RESULTS = ROOT / "results_full"
VAL = RESULTS / "validation"


def check_cells(frame, envs, methods):
    observed = set(zip(frame.env, frame.method))
    expected = set(product(envs, methods))
    if len(frame) != len(expected) or observed != expected:
        raise ValueError(f"Unexpected coverage, missing {expected-observed}, extra {observed-expected}")


def check_losses(frame, fitted):
    full = frame.method.isin([*fitted, "QLEN"])
    for values in (frame.L_app, frame.loc[full, "L_full"]):
        if not (np.isfinite(values) & (values >= 0)).all():
            raise ValueError("Invalid test MSE")
    if frame.loc[~full, "L_full"].notna().any():
        raise ValueError("Unexpected full-state heuristic MSE")


def main():
    pooled = pd.read_csv(RESULTS / "pooled_losses.kongyi_hgb.csv")
    check_cells(pooled, range(72), ["HGB"])
    assert (np.isfinite(pooled.L_pooled) & (pooled.L_pooled >= 0)).all()
    require_pooled_params(["HGB"], json.loads((VAL / "best_params_pooled.kongyi_hgb.json").read_text()))
    assert len(pd.read_csv(VAL / "cv_table_pooled.kongyi_hgb.csv")) == 15
    assert len(pd.read_csv(VAL / "learning_curves.kongyi_hgb.csv")) == 5

    diagnostics = []
    for env in range(60, 72):
        tag = f"kongyi_e{env}"
        frame = pd.read_csv(RESULTS / f"gaps_full.{tag}.csv")
        check_cells(frame, [env], [*FITTED_ALL, *HEURISTICS])
        check_losses(frame, FITTED_ALL)
        params = json.loads((VAL / f"best_params_env.{tag}.json").read_text())
        require_env_params([env], FITTED_ALL, params)
        cv = pd.read_csv(VAL / f"cv_table_env.{tag}.csv")
        assert set(cv.method) == set(FITTED_ALL) - {"OLS", "Ridge", "LASSO"}
        assert (cv.groupby("method").size() == 6).all()
        assert np.isfinite(cv[[f"split{i}_test_score" for i in range(3)]]).all().all()
        reg = pd.read_csv(VAL / f"reg_paths_env.{tag}.csv")
        assert reg.groupby("family").size().to_dict() == {"LASSO": 9, "Ridge": 9}
        diagnostics.append(pd.read_csv(VAL / f"overfit_env.{tag}.csv"))
    diag = pd.concat(diagnostics, ignore_index=True)
    check_cells(diag, range(60, 72), FITTED_ALL)
    assert np.isfinite(diag[["train_mse", "val_mse"]]).all().all()
    positive = diag.train_mse > 0
    assert np.isfinite(diag.loc[positive, "ratio"]).all()
    assert diag.loc[~positive, "ratio"].isna().all()

    robust = ROOT / "results_full_robustness"
    baseline = pd.read_csv(RESULTS / "path_stats.csv")
    seeds = pd.read_csv(robust / "path_stats.csv")
    sweep = pd.read_csv(ROOT / "results_full_sweep" / "path_stats.csv")
    for stats, count in ((baseline, 72), (seeds, 27), (sweep, 63)):
        assert set(stats.schema) == {SCHEMA}
        assert len(stats) == 30 * count
        assert set(zip(stats.env, stats.path)) == set(product(range(count), range(30)))
        by_load = fcfs_path_means(stats).groupby("rho")
        error = by_load.overall_mean.mean() / by_load.theory_mean.first() - 1
        assert set(error.index) == {0.5, 0.9, 0.95} and (error.abs() < 0.15).all()
    for stats in (seeds, sweep):
        assert (stats.seed == 10_000 * stats.seed_env + stats.seed_path).all()
    assert seeds.seed.is_unique and set(seeds.replicate) == {1, 2, 3}
    assert set(seeds.p_app) == {0.5} and set(seeds.policy) == {"FCFS", "app-thresh5", "dine-protect3"}
    assert (seeds.groupby(["rho", "policy"]).replicate.nunique() == 3).all()
    assert (seeds.seed_path == 30 * seeds.replicate + seeds.path).all()
    assert (sweep.seed_path == 120 + sweep.path).all()
    paired = sweep.groupby(["rho", "p_app", "path"])
    assert set(sweep.policy) == {"FCFS", "app-thresh3", "app-thresh5", "app-thresh8",
                                 "dine-protect2", "dine-protect3", "dine-protect5"}
    assert len(paired) == 9 * 30 and (paired.seed.nunique() == 1).all()
    assert (paired.policy.nunique() == 7).all()
    robust_losses = pd.read_csv(robust / "gaps_full.kongyi_seeds.csv")
    check_cells(robust_losses, range(27), ["Ridge", "HGB", *HEURISTICS])
    check_losses(robust_losses, ["Ridge", "HGB"])
    params = json.loads((robust / "validation/best_params_env.kongyi_seeds.json").read_text())
    require_env_params(range(27), ["Ridge", "HGB"], params)

    n_scenario = 12 * (len(FITTED_ALL) + len(HEURISTICS))
    print(f"Verified {len(pooled)} pooled HGB losses and {n_scenario} Track B records.")
    print(f"Verified {len(seeds)} robustness paths and {len(sweep)} paired threshold-sweep paths.")
    flags = diag.loc[diag.ratio > 3, ["env", "method", "train_mse", "val_mse", "ratio"]]
    flags.to_csv(Path(__file__).with_name("validation_flags.csv"), index=False)
    print(f"Track B validation/train MSE ratio above 3: {len(flags)}/{len(diag)}")
    if len(flags):
        print(flags.to_string(index=False))
    if not positive.all():
        print("Zero training MSE, ratio undefined:")
        print(diag.loc[~positive, ["env", "method", "val_mse"]].to_string(index=False))


if __name__ == "__main__":
    main()
