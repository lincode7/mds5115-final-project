"""Validation module: regularization paths, GroupKFold hyperparameter search,
over/underfitting diagnostics.

Protocol (see AGENTS.md §二):
  - Split stays 20/5/5 by path; hyperparameter search uses TRAIN paths only,
    grouped by (env, path) with GroupKFold so a path never straddles folds.
  - Test paths are NOT touched here — the overfit table is train
    (resubstitution) vs val; test-side numbers come from analyze_full.py only.
  - Search/curve fits run on a deterministic seed-0 permutation of the pooled
    training rows, capped per method (kNN is quadratic in rows): identical
    rows for every method, so results are comparable and reproducible.

Usage:
  python validate.py [results_dir] [--n-train N] [--n-val N]
      [--max-rows 150000] [--n-iter 15] [--cv 3]
      [--methods HGB,ANN,...] [--tag name]
--methods restricts the run to one runner's method group (FIT is filtered by
the shared argv parsing in analyze_full, which this module imports); --tag
suffices to keep per-runner outputs apart. Ridge/LASSO always get their alpha
paths when selected; feeds analyze_full via --params best_params[.<tag>].json.
Outputs <results_dir>/validation/{reg_paths,cv_table,overfit,learning_curves
[.<tag>].csv, best_params[.<tag>].json} + figs/.
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from sim import SCHEMA, VIS_FEATURES
from analyze_full import FIT, fit_method

HERE = Path(__file__).parent
_ARGS = sys.argv[1:]
RES = Path(_ARGS[0]) if _ARGS and not _ARGS[0].startswith("--") else HERE / "results_full"


def _arg(flag, default, cast=int):
    return cast(_ARGS[_ARGS.index(flag) + 1]) if flag in _ARGS else default


N_TRAIN = _arg("--n-train", 20)
N_VAL = _arg("--n-val", 5)
MAX_ROWS = _arg("--max-rows", 150_000)
N_ITER = _arg("--n-iter", 15)
N_CV = _arg("--cv", 3)


def _arg_str(flag, default=None):
    return _ARGS[_ARGS.index(flag) + 1] if flag in _ARGS else default


TAG = _arg_str("--tag")


def vout(stem, ext):
    return OUT / (f"{stem}.{TAG}.{ext}" if TAG else f"{stem}.{ext}")


TRAIN_CAP = {"kNN": 20_000}                 # pairwise-distance methods
VAL_EVAL_ROWS = 50_000                      # cap val predictions for speed

OUT = RES / "validation"
FIGS = OUT / "figs" if not TAG else OUT / f"figs.{TAG}"
OUT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(exist_ok=True)

RIDGE_GRID = np.logspace(-3, 3, 25)
LASSO_GRID = np.logspace(-4, 1, 25)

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
# Ridge/LASSO have no search grid: their alpha paths (below) ARE the
# regularization/hyperparameter selection; OLS has nothing to select.
FRACTIONS = (0.05, 0.10, 0.25, 0.50, 1.0)


def main():
    t0 = time.perf_counter()
    df = pd.read_parquet(RES / "paths.parquet")
    ps = pd.read_csv(RES / "path_stats.csv")
    _found = set(ps["schema"].unique()) if "schema" in ps.columns else set()
    if _found != {SCHEMA}:
        raise SystemExit(f"{RES} predates schema {SCHEMA!r} (found "
                         f"{sorted(_found) or 'no marker'}) — regenerate with run_full.py")
    X_all = df[VIS_FEATURES].to_numpy()          # app-visible features only
    y_all = df["T"].to_numpy()
    env_of = df["env"].to_numpy()
    path_of = df["path"].to_numpy()
    n_envs = int(df["env"].max()) + 1
    tr_all = path_of < N_TRAIN
    va_all = (path_of >= N_TRAIN) & (path_of < N_TRAIN + N_VAL)
    Xva, yva = X_all[va_all], y_all[va_all]
    k_va = min(VAL_EVAL_ROWS, len(yva))
    Xva_e, yva_e = Xva[:k_va], yva[:k_va]        # capped val for fast prediction

    # one deterministic seed-0 permutation of the pooled train rows; every
    # method sees the same capped leading slice -> comparable, seed-free
    rng = np.random.default_rng(0)
    perm = rng.permutation((env_of * 1000 + path_of)[tr_all].shape[0])
    Xtr_p, ytr_p = X_all[tr_all], y_all[tr_all]
    groups_p = (env_of * 1000 + path_of)[tr_all]

    def rows_for(name):
        cap = min(TRAIN_CAP.get(name, MAX_ROWS), len(ytr_p))
        idx = perm[:cap]
        return Xtr_p[idx], ytr_p[idx], groups_p[idx]

    Xs, ys, gs = rows_for("HGB")                 # the default-cap slice
    print(f"validate: {n_envs} envs, train rows {len(ytr_p):,} "
          f"(cap {MAX_ROWS:,}), val eval {k_va:,}, n_iter {N_ITER}, cv {N_CV}",
          flush=True)

    # ---------- 1. regularization paths (pooled, Ridge/LASSO; only if selected) ----------
    LINEAR_SEL = [f for f in ("Ridge", "LASSO") if f in FIT]
    reg_rows = []
    for family, Grid, make in (
            ("Ridge", RIDGE_GRID,
             lambda a: make_pipeline(StandardScaler(), Ridge(alpha=a))),
            ("LASSO", LASSO_GRID,
             lambda a: make_pipeline(StandardScaler(),
                                     Lasso(alpha=a, max_iter=5000, tol=1e-3)))):
        if family not in LINEAR_SEL:
            continue
        for a in Grid:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                m = make(a).fit(Xs, ys)
            reg_rows.append(dict(family=family, alpha=a,
                                 train_mse=float(np.mean((m.predict(Xs) - ys) ** 2)),
                                 val_mse=float(np.mean((m.predict(Xva_e) - yva_e) ** 2))))
    reg = pd.DataFrame(reg_rows)
    best_a = {fam: float(g.loc[g.val_mse.idxmin(), "alpha"])
              for fam, g in reg.groupby("family")} if len(reg) else {}
    if len(reg):
        reg.to_csv(vout("reg_paths", "csv"), index=False)
    print(f"reg paths done ({time.perf_counter()-t0:.0f}s) best alpha: {best_a}",
          flush=True)

    # ---------- 2. GroupKFold hyperparameter search ----------
    cv_rows, best_params = [], {}
    gkf = GroupKFold(n_splits=N_CV)
    for name, grid in SEARCH_GRIDS.items():
        if name not in FIT:
            continue                     # not in this runner's method group
        Xs2, ys2, gs2 = rows_for(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search = RandomizedSearchCV(FIT[name](), grid, n_iter=N_ITER, cv=gkf,
                                        scoring="neg_mean_squared_error",
                                        random_state=0, n_jobs=8, refit=False)
            search.fit(Xs2, ys2, groups=gs2)
        cv = pd.DataFrame(search.cv_results_)
        cv.insert(0, "method", name)
        cv_rows.append(cv)
        best_params[name] = {k: (v if not isinstance(v, np.generic) else v.item())
                             for k, v in search.best_params_.items()}
        print(f"search {name}: cv MSE {-search.best_score_:.2f} "
              f"({time.perf_counter()-t0:.0f}s)", flush=True)
    pd.concat(cv_rows, ignore_index=True).to_csv(vout("cv_table", "csv"), index=False)
    vout("best_params", "json").write_text(json.dumps(best_params, indent=2))

    # ---------- 3. over/underfitting table (train resubstitution vs val) ----------
    over_rows = []
    for name in FIT:
        Xs2, ys2, _ = rows_for(name)
        if name == "Ridge":
            m = make_pipeline(StandardScaler(),
                              Ridge(alpha=best_a["Ridge"])).fit(Xs2, ys2)
        elif name == "LASSO":
            m = make_pipeline(StandardScaler(),
                              Lasso(alpha=best_a["LASSO"], random_state=0,
                                    max_iter=5000, tol=1e-3)).fit(Xs2, ys2)
        else:
            m = fit_method(name, Xs2, ys2, Xva_e, yva_e)
        tr_mse = float(np.mean((m.predict(Xs2) - ys2) ** 2))
        va_mse = float(np.mean((m.predict(Xva_e) - yva_e) ** 2))
        over_rows.append(dict(method=name, train_mse=tr_mse, val_mse=va_mse,
                              gap=va_mse - tr_mse,
                              ratio=va_mse / tr_mse if tr_mse > 0 else np.nan))
    over = pd.DataFrame(over_rows).sort_values("val_mse")
    over.to_csv(vout("overfit", "csv"), index=False)
    print(f"overfit table done ({time.perf_counter()-t0:.0f}s)", flush=True)

    # ---------- 4. learning curves (pooled, app features) ----------
    lc_rows = []
    for name in FIT:
        Xs2, ys2, _ = rows_for(name)
        for frac in FRACTIONS:
            k = max(200, int(len(ys2) * frac))
            m = fit_method(name, Xs2[:k], ys2[:k], Xva_e, yva_e)
            lc_rows.append(dict(method=name, frac=frac, n_train=k,
                                train_mse=float(np.mean((m.predict(Xs2[:k]) - ys2[:k]) ** 2)),
                                val_mse=float(np.mean((m.predict(Xva_e) - yva_e) ** 2))))
        print(f"learning curve {name} ({time.perf_counter()-t0:.0f}s)", flush=True)
    lc = pd.DataFrame(lc_rows)
    lc.to_csv(vout("learning_curves", "csv"), index=False)

    # ---------- figures ----------
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax_i, fam in zip(ax, ("Ridge", "LASSO")):
        g = reg[reg.family == fam]
        ax_i.semilogx(g.alpha, g.train_mse, label="train")
        ax_i.semilogx(g.alpha, g.val_mse, label="val")
        ax_i.axvline(best_a[fam], ls="--", c="grey", lw=0.8)
        ax_i.set_title(f"{fam} alpha path (pooled)")
        ax_i.set_xlabel("alpha"); ax_i.set_ylabel("MSE"); ax_i.legend()
    fig.tight_layout()
    fig.savefig(FIGS / (f"figV1_reg_paths.{TAG}.png" if TAG else "figV1_reg_paths.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for name, g in lc.groupby("method"):
        ax.plot(g.frac * 100, g.val_mse, marker="o", ms=3, label=name)
    ax.set_xlabel("train fraction (%)"); ax.set_ylabel("val MSE")
    ax.set_title("learning curves (pooled, app features)")
    ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(FIGS / (f"figV2_learning_curves.{TAG}.png" if TAG else "figV2_learning_curves.png"), dpi=150)
    print(f"done in {time.perf_counter()-t0:.0f}s -> {OUT}, {FIGS}")


if __name__ == "__main__":
    main()
