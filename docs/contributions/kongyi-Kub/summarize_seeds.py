"""Summarize Ridge/HGB test MSE and the FCFS conservation check by replicate."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from run_full import fcfs_path_means


def main():
    results = ROOT / "results_full_robustness"
    stats = pd.read_csv(results / "path_stats.csv")
    seeds = stats[["env", "seed_env", "replicate"]].drop_duplicates()
    losses = pd.read_csv(results / "gaps_full.kongyi_seeds.csv")
    losses = losses[losses.method.isin(["Ridge", "HGB"])].merge(
        seeds, on="env", how="left", validate="many_to_one")
    keys = ["seed_env", "rho", "p_app", "policy", "method"]
    wide = losses.pivot(index=keys, columns="replicate", values=["L_app", "L_full"])
    expected = pd.MultiIndex.from_product([["L_app", "L_full"], [1, 2, 3]])
    wide = wide.reindex(columns=expected)
    if len(wide) != 9 * 2 or not np.isfinite(wide.to_numpy()).all():
        raise ValueError("Expected finite test MSEs for 9 settings × 2 methods × 3 seeds")
    summary = pd.DataFrame(index=wide.index)
    for scope in ("L_app", "L_full"):
        for rep in (1, 2, 3):
            summary[f"{scope}_seed{rep}"] = wide[scope, rep]
        summary[f"{scope}_mean"] = wide[scope].mean(axis=1)
        summary[f"{scope}_sd"] = wide[scope].std(axis=1, ddof=1)
    summary.to_csv(results / "seed_summary.csv")

    fcfs = fcfs_path_means(stats).groupby(["rho", "replicate"])
    checks = fcfs.agg(n_paths=("path", "count"), overall_mean=("overall_mean", "mean"),
                      theory_mean=("theory_mean", "first"), path_median=("overall_mean", "median"),
                      path_max=("overall_mean", "max"), path_mean_se=("overall_mean", "sem"))
    checks["relative_error"] = checks.overall_mean / checks.theory_mean - 1
    checks["within_15pct"] = checks.relative_error.abs() < 0.15
    checks.to_csv(results / "fcfs_by_seed.csv")


if __name__ == "__main__":
    main()
