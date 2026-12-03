"""Validation, two tracks: GroupKFold hyperparameter search -> best_params
files consumed by analyze_full --params (the closed cv -> params -> fit ->
loss loop, per docs/WORK_SPLIT.md).

Track A (--pooled-only): ONE search per method on the pooled app-visible
  train rows (deterministic seed-0 permutation, capped per method — identical
  rows for every method, so results are comparable and reproducible)
  -> best_params_pooled.<tag>.json {method: params}, plus reg_paths_pooled
  (Ridge/LASSO alpha path with fold-MSE selection), overfit_pooled (train
  resubstitution vs val) and learning curves.
Track B (--envs "0-11"): PER-ENVIRONMENT CV — every experiment env gets its
  own search on its own 20 train paths (grouped by path, so a path never
  straddles folds) -> best_params_env.<tag>.json {"<env>": {method: params}},
  plus cv_table_env / reg_paths_env / overfit_env (all with an env column).
Default (neither flag): both tracks, canonical untagged files.

Protocol (AGENTS.md §二): the 20/5/5 split is untouched; selection uses TRAIN
paths only; test paths are never touched here. Ridge/LASSO's alpha IS their
hyperparameter: chosen from the alpha path by fold MSE on train rows and
written into best_params (analyze_full then fits directly at that alpha —
no val-side re-selection). Val rows are diagnostics only (overfit table,
curves), plus XGBoost's val-side early stopping at fit time. Val metrics use
a deterministic seed-0 subsample spread over ALL environments (a plain first-
50k slice would see only the rho=0.50 block and make every "overfit" ratio
meaningless). XGBoost's SEARCH estimator drops early stopping (no eval_set
exists inside cross-validation — it would crash); its n_estimators grid
carries the length choice instead, and the factory's val-side early stopping
still applies at fit time.

Usage:
  python validate.py [results_dir] [--pooled-only | --envs "0-11"]
      [--n-train N] [--n-val N] [--max-rows 150000] [--n-iter 15]
      [--n-iter-env 6] [--cv 3] [--methods HGB,ANN,...] [--tag name]
--methods restricts the run to one runner's method group (FIT is filtered by
the shared argv parsing in analyze_full, which this module imports); --tag
suffices to keep per-runner outputs apart. Outputs
<results_dir>/validation/{best_params_pooled,best_params_env,cv_table_*,
reg_paths_*,overfit_*,learning_curves}[.<tag>].{json,csv} + figs/ — merged
into canonical files by merge_fragments.py.
"""
import json, os, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GroupKFold, ParameterGrid, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from sim import VIS_FEATURES
from analyze_full import (FIT, POOLED_ONLY, POOLED_SKIP, TAG, ENV_SPEC,
                          N_TRAIN, N_VAL, RES, fit_method, parse_envs, schema_guard)

HERE = Path(__file__).parent


def _arg(flag, default, cast=int):
    return cast(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


MAX_ROWS = _arg("--max-rows", 150_000)
N_ITER = _arg("--n-iter", 15)               # Track A budget (per method)
N_ITER_ENV = _arg("--n-iter-env", 6)        # Track B budget (per env, per method)
N_CV = _arg("--cv", 3)

OUT = RES / "validation"
FIGS = OUT / (f"figs.{TAG}" if TAG else "figs")
OUT.mkdir(parents=True, exist_ok=True)

SEARCH_N_JOBS = max(1, min(8, (os.cpu_count() or 4) - 1))
TRAIN_CAP = {"kNN": 20_000}                 # pairwise-distance methods
VAL_EVAL_ROWS = 50_000                      # cap pooled val predictions for speed
FRACTIONS = (0.05, 0.10, 0.25, 0.50, 1.0)

RIDGE_GRID = np.logspace(-3, 3, 25)         # Track A (pooled) alpha grids
LASSO_GRID = np.logspace(-4, 1, 25)
RIDGE_GRID_ENV = np.logspace(-2, 2, 9)      # Track B (per-env, 20k rows): coarser
LASSO_GRID_ENV = np.logspace(-3, 1, 9)

SEARCH_GRIDS = {
    "HGB": {"learning_rate": [0.03, 0.1, 0.2], "max_leaf_nodes": [15, 31, 63],
            "min_samples_leaf": [10, 20, 40], "l2_regularization": [0.0, 0.1, 1.0]},
    "RandomForest": {"max_depth": [None, 12, 20], "min_samples_leaf": [1, 5, 20],
                     "max_features": [0.5, 0.8, 1.0], "n_estimators": [200]},
    "XGBoost": {"max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1],
                "subsample": [0.8, 0.9, 1.0], "n_estimators": [200, 400]},
    "LightGBM": {"num_leaves": [15, 31, 63], "learning_rate": [0.05, 0.1],
                 "min_child_samples": [10, 20, 40], "n_estimators": [200, 400]},
    "EBM": {"learning_rate": [0.05, 0.1], "max_bins": [128, 256], "outer_bags": [4, 8]},
    # Pipeline estimators need the <step>__<param> prefix
    "ANN": {"mlpregressor__hidden_layer_sizes": [(64, 32), (128, 64), (32, 16)],
            "mlpregressor__alpha": [1e-5, 1e-4, 1e-3],
            "mlpregressor__learning_rate_init": [1e-3, 3e-3]},
    "kNN": {"kneighborsregressor__n_neighbors": [10, 25, 50],
            "kneighborsregressor__weights": ["distance", "uniform"]},
}
LINEAR = ("Ridge", "LASSO")
ENV_LINEAR_GRIDS = {"Ridge": RIDGE_GRID_ENV, "LASSO": LASSO_GRID_ENV}
# Ridge/LASSO have no search grid: their alpha path IS the
# regularization/hyperparameter selection; OLS has nothing to select.


def vout(stem, ext):
    return OUT / (f"{stem}.{TAG}.{ext}" if TAG else f"{stem}.{ext}")


def _tame(est, n_jobs=1):
    """Pin inner parallelism to 1 inside CV folds so it neither multiplies
    with SEARCH_N_JOBS nor introduces multi-threaded floating-point tie flips."""
    targets = (list(est.named_steps.values()) if hasattr(est, "named_steps")
               else [est])
    for st in targets:
        if "n_jobs" in st.get_params():
            st.set_params(n_jobs=n_jobs)
    return est


def search_estimator(name):
    """Estimator for CV folds. XGBoost without early stopping (no eval_set
    exists inside cross-validation); grid keys stay factory-compatible so
    analyze_full can set_params them at fit time."""
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(tree_method="hist", random_state=0, n_jobs=1)
    return _tame(FIT[name]())


def run_search(name, grid, Xs, ys, gs, n_iter, n_splits):
    gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(gs))))
    n_iter = min(n_iter, len(ParameterGrid(grid)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search = RandomizedSearchCV(search_estimator(name), grid, n_iter=n_iter,
                                    cv=gkf, scoring="neg_mean_squared_error",
                                    random_state=0, n_jobs=SEARCH_N_JOBS,
                                    refit=False)
        search.fit(Xs, ys, groups=gs)
    return search


def alpha_path(family, grid, Xs, ys, gs, Xva, yva, n_splits):
    """Ridge/LASSO alpha path: fold MSE on TRAIN rows selects the alpha
    (GroupKFold by path); train/val resubstitution columns are diagnostics
    for the reg_paths figure."""
    make = (lambda a: make_pipeline(StandardScaler(), Ridge(alpha=a))) \
        if family == "Ridge" \
        else (lambda a: make_pipeline(StandardScaler(),
                                      Lasso(alpha=a, max_iter=5000, tol=1e-3)))
    gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(gs))))
    folds = list(gkf.split(Xs, ys, gs))
    rows = []
    for a in grid:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fold = []
            for tr_i, va_i in folds:
                m = make(float(a)).fit(Xs[tr_i], ys[tr_i])
                fold.append(float(np.mean((m.predict(Xs[va_i]) - ys[va_i]) ** 2)))
            full = make(float(a)).fit(Xs, ys)
        rows.append(dict(family=family, alpha=float(a), cv_mse=float(np.mean(fold)),
                         train_mse=float(np.mean((full.predict(Xs) - ys) ** 2)),
                         val_mse=float(np.mean((full.predict(Xva) - yva) ** 2))))
    reg = pd.DataFrame(rows)
    best_alpha = float(reg.loc[reg.cv_mse.idxmin(), "alpha"])
    return reg, best_alpha


def overfit_rows(methods, Xs_for, Xva, yva, params_for):
    """Train resubstitution vs val for each method, fitted with its CV-selected
    params (this is the deliverable's over/underfit check)."""
    rows = []
    for name in methods:
        Xs, ys, _ = Xs_for(name)
        m = fit_method(name, Xs, ys, Xva, yva, params=params_for())
        tr_mse = float(np.mean((m.predict(Xs) - ys) ** 2))
        va_mse = float(np.mean((m.predict(Xva) - yva) ** 2))
        rows.append(dict(method=name, train_mse=tr_mse, val_mse=va_mse,
                         gap=va_mse - tr_mse,
                         ratio=va_mse / tr_mse if tr_mse > 0 else np.nan))
        print(f"  overfit {name} ({time.perf_counter()-t0:.0f}s)", flush=True)
    return pd.DataFrame(rows).sort_values("val_mse")


def main():
    global t0
    t0 = time.perf_counter()
    df = pd.read_parquet(RES / "paths.parquet")
    ps = pd.read_csv(RES / "path_stats.csv")
    schema_guard(ps, RES)
    X_all = df[VIS_FEATURES].to_numpy()          # app-visible features only
    y_all = df["T"].to_numpy()
    env_of = df["env"].to_numpy()
    path_of = df["path"].to_numpy()
    n_envs = int(df["env"].max()) + 1
    LINEAR_SEL = [f for f in LINEAR if f in FIT]
    SEARCHABLE = [n for n in SEARCH_GRIDS if n in FIT]

    # one deterministic seed-0 permutation of the pooled train rows; every
    # method sees the same capped leading slice -> comparable, seed-free
    rng = np.random.default_rng(0)
    tr_all = path_of < N_TRAIN
    va_all = (path_of >= N_TRAIN) & (path_of < N_TRAIN + N_VAL)
    perm = rng.permutation(int(tr_all.sum()))
    groups_p = (env_of * 1000 + path_of)[tr_all]
    Xtr_p, ytr_p = X_all[tr_all], y_all[tr_all]

    # val diagnostics on a seed-0 subsample spread over ALL envs (the old
    # first-50k slice covered only the rho=0.50 block)
    Xva, yva = X_all[va_all], y_all[va_all]
    k_va = min(VAL_EVAL_ROWS, len(yva))
    idx_va = np.sort(rng.permutation(len(yva))[:k_va])
    Xva_e, yva_e = Xva[idx_va], yva[idx_va]

    def rows_for(name, X, y, groups):
        cap = min(TRAIN_CAP.get(name, MAX_ROWS), len(y))
        idx = perm[:cap]
        return X[idx], y[idx], groups[idx]

    print(f"validate: {n_envs} envs, pooled train rows {len(ytr_p):,} "
          f"(cap {MAX_ROWS:,}), val eval {k_va:,}, n_iter {N_ITER} / "
          f"n_iter_env {N_ITER_ENV}, cv {N_CV}, search n_jobs {SEARCH_N_JOBS}",
          flush=True)

    # ================= Track A: pooled CV =================
    best_pooled = {}
    if POOLED_ONLY or not ENV_SPEC:
        POOLED_FIT = [m for m in FIT if m not in POOLED_SKIP]
        if POOLED_ONLY and not POOLED_FIT:
            raise SystemExit("--pooled-only with no pooled-capable method "
                             "(kNN is scenario-only) — nothing to validate")
        cv_tabs, reg_tabs = [], []
        for family, Grid in (("Ridge", RIDGE_GRID), ("LASSO", LASSO_GRID)):
            if family not in LINEAR_SEL:
                continue
            Xs, ys, gs = rows_for(family, Xtr_p, ytr_p, groups_p)
            reg, a = alpha_path(family, Grid, Xs, ys, gs, Xva_e, yva_e, N_CV)
            reg_tabs.append(reg)
            best_pooled[family] = {"alpha": a}
            print(f"pooled {family} alpha* = {a:.4g} (cv mse "
                  f"{reg.cv_mse.min():.2f}, {time.perf_counter()-t0:.0f}s)",
                  flush=True)
        for name in SEARCHABLE:
            if name in POOLED_SKIP:
                continue
            Xs, ys, gs = rows_for(name, Xtr_p, ytr_p, groups_p)
            search = run_search(name, SEARCH_GRIDS[name], Xs, ys, gs, N_ITER, N_CV)
            cv = pd.DataFrame(search.cv_results_)
            cv.insert(0, "method", name)
            cv_tabs.append(cv)
            best_pooled[name] = {k: (v if not isinstance(v, np.generic) else v.item())
                                 for k, v in search.best_params_.items()}
            print(f"pooled search {name}: cv MSE {-search.best_score_:.2f} "
                  f"({time.perf_counter()-t0:.0f}s)", flush=True)
        if cv_tabs:
            pd.concat(cv_tabs, ignore_index=True).to_csv(
                vout("cv_table_pooled", "csv"), index=False)
        if reg_tabs:
            pd.concat(reg_tabs, ignore_index=True).to_csv(
                vout("reg_paths_pooled", "csv"), index=False)
        vout("best_params_pooled", "json").write_text(
            json.dumps(best_pooled, indent=2))
        if best_pooled:
            print(f"best_params_pooled: {json.dumps(best_pooled)}", flush=True)

        # overfit table + learning curves, fitted with the CV-selected params
        over = overfit_rows(POOLED_FIT, lambda n: rows_for(n, Xtr_p, ytr_p, groups_p),
                            Xva_e, yva_e, lambda: best_pooled)
        over.to_csv(vout("overfit_pooled", "csv"), index=False)
        lc_rows = []
        for name in POOLED_FIT:
            Xs, ys, _ = rows_for(name, Xtr_p, ytr_p, groups_p)
            for frac in FRACTIONS:
                k = max(200, int(len(ys) * frac))
                m = fit_method(name, Xs[:k], ys[:k], Xva_e, yva_e,
                               params=best_pooled)
                lc_rows.append(dict(method=name, frac=frac, n_train=k,
                                    train_mse=float(np.mean((m.predict(Xs[:k]) - ys[:k]) ** 2)),
                                    val_mse=float(np.mean((m.predict(Xva_e) - yva_e) ** 2))))
            print(f"learning curve {name} ({time.perf_counter()-t0:.0f}s)", flush=True)
        lc = pd.DataFrame(lc_rows)
        lc.to_csv(vout("learning_curves", "csv"), index=False)

        # figures: alpha path panels only for families actually computed
        FIGS.mkdir(exist_ok=True)
        reg_df = pd.concat(reg_tabs, ignore_index=True) if reg_tabs else pd.DataFrame()
        if len(reg_df):
            fams = [f for f in LINEAR if (reg_df.family == f).any()]
            fig, ax = plt.subplots(1, len(fams), figsize=(4.6 * len(fams), 3.8),
                                   squeeze=False)
            for ax_i, fam in zip(ax[0], fams):
                gg = reg_df[reg_df.family == fam]
                ax_i.semilogx(gg.alpha, gg.train_mse, label="train")
                ax_i.semilogx(gg.alpha, gg.val_mse, label="val (diag)")
                ax_i.semilogx(gg.alpha, gg.cv_mse, label="cv (selection)")
                ax_i.axvline(best_pooled[fam]["alpha"], ls="--", c="grey", lw=0.8)
                ax_i.set_title(f"{fam} alpha path (pooled)")
                ax_i.set_xlabel("alpha"); ax_i.set_ylabel("MSE"); ax_i.legend()
            fig.tight_layout()
            fig.savefig(FIGS / (f"figV1_reg_paths.{TAG}.png" if TAG
                                else "figV1_reg_paths.png"), dpi=150)
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for name, gg in lc.groupby("method"):
            ax.plot(gg.frac * 100, gg.val_mse, marker="o", ms=3, label=name)
        ax.set_xlabel("train fraction (%)"); ax.set_ylabel("val MSE")
        ax.set_title("learning curves (pooled, app features)")
        ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(FIGS / (f"figV2_learning_curves.{TAG}.png" if TAG
                            else "figV2_learning_curves.png"), dpi=150)

    # ================= Track B: per-environment CV =================
    if ENV_SPEC or not POOLED_ONLY:
        ENVS = parse_envs(ENV_SPEC, n_envs) if ENV_SPEC else list(range(n_envs))
        cv_env, reg_env, over_env, params_env = [], [], [], {}
        print(f"Track B: per-env CV for {len(ENVS)} envs {ENVS[0]}..{ENVS[-1]} "
              f"(budget {N_ITER_ENV} iters x {N_CV} folds per method)", flush=True)
        for e in ENVS:
            m = env_of == e
            tr = m & (path_of < N_TRAIN)
            va = m & (path_of >= N_TRAIN) & (path_of < N_TRAIN + N_VAL)
            Xtr, ytr = X_all[tr], y_all[tr]
            gtr = path_of[tr]                        # GroupKFold by path
            Xv, yv = X_all[va], y_all[va]
            best = {}
            for family in LINEAR_SEL:
                reg, a = alpha_path(family, ENV_LINEAR_GRIDS[family],
                                    Xtr, ytr, gtr, Xv, yv, N_CV)
                reg.insert(0, "env", e)
                reg_env.append(reg)
                best[family] = {"alpha": a}
            for name in SEARCHABLE:
                search = run_search(name, SEARCH_GRIDS[name], Xtr, ytr, gtr,
                                    N_ITER_ENV, N_CV)
                cv = pd.DataFrame(search.cv_results_)
                cv.insert(0, "method", name)
                cv.insert(0, "env", e)
                cv_env.append(cv)
                best[name] = {k: (v if not isinstance(v, np.generic) else v.item())
                              for k, v in search.best_params_.items()}
            params_env[str(e)] = best
            for name in FIT:
                mm = fit_method(name, Xtr, ytr, Xv, yv, params=best)
                tr_mse = float(np.mean((mm.predict(Xtr) - ytr) ** 2))
                va_mse = float(np.mean((mm.predict(Xv) - yv) ** 2))
                over_env.append(dict(env=e, method=name, train_mse=tr_mse,
                                     val_mse=va_mse, gap=va_mse - tr_mse,
                                     ratio=va_mse / tr_mse if tr_mse > 0 else np.nan))
            print(f"  env {e}: cv done ({time.perf_counter()-t0:.0f}s)", flush=True)
        if reg_env:
            pd.concat(reg_env, ignore_index=True).to_csv(
                vout("reg_paths_env", "csv"), index=False)
        if cv_env:
            pd.concat(cv_env, ignore_index=True).to_csv(
                vout("cv_table_env", "csv"), index=False)
        if over_env:
            pd.DataFrame(over_env).to_csv(vout("overfit_env", "csv"), index=False)
        vout("best_params_env", "json").write_text(json.dumps(params_env, indent=2))
        sel = {fam: sorted({params_env[str(e)][fam]["alpha"] for e in ENVS
                            if fam in params_env[str(e)]})
               for fam in LINEAR_SEL}
        print(f"best_params_env written for {len(params_env)} envs; "
              f"alpha* range: {json.dumps(sel)}", flush=True)

    print(f"done in {time.perf_counter()-t0:.0f}s -> {OUT}"
          + (f", {FIGS}" if FIGS.exists() else ""))


if __name__ == "__main__":
    main()
