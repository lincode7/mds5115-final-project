"""Full-design analysis: methods x (scenario-specific + pooled) x 3 gaps.

Methods: History Mean, QLEN, LES, HOL, RCS (closed-form, app-visible inputs)
and fitted OLS / Ridge / LASSO / EBM / XGBoost / RandomForest / ANN / HGB / kNN
(+ LightGBM when installed: `uv run --with lightgbm`) on the ALL dictionary.
Scopes: scenario-specific (fit on the environment's 20 train paths, tune on
its 5 val paths, test on its 5 test paths) and pooled (fit on all
environments' train paths, blind to e).  mu_hat is estimated from visible app
service durations (C-B) of training paths - the true mu never leaks.
kNN is scenario-only (pooling makes pairwise distances infeasible).

Gaps per environment e (slide-4 conventions; the 4th gap, policy dL vs FCFS,
is analyze_policy.py's job and runs on the merged gaps_full.csv):
  visibility(e,m) = L_app(m|e) - L_full(m|e)          fitted classes only
  model(e,m)      = L_app(m|e) - L_histmean(e)        negative = beats baseline
  env(e,m)        = L_pooled(m|e) - L_app(m|e)        positive = pooling costs

Fragment mode for the compute-split runs (WORK_SPLIT.md): --methods picks the
fitted classes this runner owns (heuristics always included, cheap), --tag
names the runner -> writes gaps_full.<tag>.csv / method_ranking.<tag>.csv /
summary_full.<tag>.json; merge_fragments.py assembles the canonical files.
Usage:
  python analyze_full.py [results_dir] [--n-train N] [--n-val N]
                         [--methods OLS,ANN,...] [--tag name]
Outputs <results_dir>/gaps_full.csv, method_ranking.csv, summary_full.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from sim import FEATURES, SCHEMA, VIS_FEATURES

HERE = Path(__file__).parent
_ARGS = sys.argv[1:]
RES = Path(_ARGS[0]) if _ARGS and not _ARGS[0].startswith("--") else HERE / "results_full"


def _arg(flag, default):
    return int(_ARGS[_ARGS.index(flag) + 1]) if flag in _ARGS else default


def _arg_str(flag, default=None):
    return _ARGS[_ARGS.index(flag) + 1] if flag in _ARGS else default


N_TRAIN = _arg("--n-train", 20)             # paths 0..19 train, then val, then test
N_VAL = _arg("--n-val", 5)
TAG = _arg_str("--tag")                     # fragment name (runner id)
_METHODS = _arg_str("--methods")
SELECTED = set(_METHODS.split(",")) if _METHODS else None
RIDGE_ALPHAS = (0.03, 1.0, 30.0)
LASSO_ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
IVIS = list(range(len(VIS_FEATURES)))
IFULL = list(range(len(FEATURES)))
HEURISTICS = ("HistoryMean", "QLEN", "LES", "HOL", "RCS")


def ols():
    return make_pipeline(StandardScaler(), LinearRegression())


def ridge(a):
    return make_pipeline(StandardScaler(), Ridge(alpha=a))


def lasso(a):
    return make_pipeline(StandardScaler(), Lasso(alpha=a, max_iter=3000, tol=1e-3))


def xgb():
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=400, learning_rate=0.1, max_depth=6,
                        subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                        early_stopping_rounds=50, random_state=0, n_jobs=8)


def ebm():
    from interpret.glassbox import ExplainableBoostingRegressor
    return ExplainableBoostingRegressor(interactions=0, outer_bags=8,
                                        max_bins=256, random_state=0)


def rf():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                 max_features=0.8, n_jobs=8, random_state=0)


def ann():
    # StandardScaler inside the pipeline; early_stopping holds out 10% of train
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 32), learning_rate_init=1e-3,
                     alpha=1e-4, batch_size=2048, max_iter=400,
                     early_stopping=True, n_iter_no_change=15, random_state=0))


def hgb():
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.1, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=0.0, early_stopping=True,
        validation_fraction=0.15, random_state=0)


def knn():
    return make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=25, weights="distance", n_jobs=8))


def lgbm():
    try:
        from lightgbm import LGBMRegressor
    except ImportError as e:
        raise SystemExit("LightGBM not installed — rerun with: "
                         "uv run --with lightgbm python analyze_full.py") from e
    return LGBMRegressor(n_estimators=400, learning_rate=0.1, num_leaves=31,
                         subsample=0.9, colsample_bytree=0.9, random_state=0,
                         n_jobs=8, verbose=-1)


FIT = {"OLS": ols, "Ridge": ridge, "LASSO": lasso, "XGBoost": xgb, "EBM": ebm,
       "RandomForest": rf, "ANN": ann, "HGB": hgb, "kNN": knn, "LightGBM": lgbm}
try:
    import lightgbm  # noqa: F401
except ImportError:
    FIT.pop("LightGBM", None)
    print("note: lightgbm not installed — skipping LightGBM "
          "(rerun with --with lightgbm to include it)")
if SELECTED is not None:
    if not TAG:
        raise SystemExit("--methods fragment mode requires --tag "
                         "(canonical gaps_full.csv stays merge-only)")
    unknown = SELECTED - set(FIT)
    if unknown:
        print(f"note: ignoring unknown --methods entries: {sorted(unknown)}")
    FIT = {k: v for k, v in FIT.items() if k in SELECTED}
FITTED = list(FIT)
POOLED_SKIP = {"kNN"}                       # scenario-only (pairwise distances)


def fit_linear(make, Xtr, ytr, Xva, yva):
    best, best_m = None, np.inf
    for a in RIDGE_ALPHAS if make is ridge else LASSO_ALPHAS:
        m = make(a).fit(Xtr, ytr)
        mm = float(np.mean((m.predict(Xva) - yva) ** 2))
        if mm < best_m:
            best, best_m = m, mm
    return best


def fit_method(name, X, ytr, Xva, yva):
    """Single computation path for fitting any method on given columns X."""
    if name == "OLS":
        return ols().fit(X, ytr)
    if name in ("Ridge", "LASSO"):
        return fit_linear(FIT[name], X, ytr, Xva, yva)
    if name == "XGBoost":
        return xgb().fit(X, ytr, eval_set=[(Xva, yva)], verbose=False)
    return FIT[name]().fit(X, ytr)


def mse(model, X, y):
    return float(np.mean((model.predict(X) - y) ** 2))


def _schema_guard(ps, res):
    found = set(ps["schema"].unique()) if "schema" in ps.columns else set()
    if found != {SCHEMA}:
        raise SystemExit(f"{res} predates schema {SCHEMA!r} (found "
                         f"{sorted(found) or 'no marker'}) — regenerate "
                         "with run_full.py / run_pilot.py")


def main():
    t0 = time.perf_counter()
    df = pd.read_parquet(RES / "paths.parquet")
    ps = pd.read_csv(RES / "path_stats.csv")
    _schema_guard(ps, RES)
    X_all = df[FEATURES].to_numpy()
    y_all = df["T"].to_numpy()
    env_of = df["env"].to_numpy()
    path_of = df["path"].to_numpy()
    n_envs = int(df["env"].max()) + 1

    def env_masks(ei):
        m = env_of == ei
        return (m & (path_of < N_TRAIN),
                m & (path_of >= N_TRAIN) & (path_of < N_TRAIN + N_VAL),
                m & (path_of >= N_TRAIN + N_VAL))

    # mu_hat per environment / pooled, from TRAIN paths only (svc_n-weighted)
    tr_ps = ps[ps.path < N_TRAIN]
    mu_e = {e: float((tr_ps[tr_ps.env == e].mu_hat * tr_ps[tr_ps.env == e].svc_n).sum()
                     / tr_ps[tr_ps.env == e].svc_n.sum()) for e in range(n_envs)}
    mu_pool = float((tr_ps.mu_hat * tr_ps.svc_n).sum() / tr_ps.svc_n.sum())

    # ---------- closed-form heuristic predictions ----------
    pred = {}
    hist_scen = np.zeros(len(df)); hist_pool = np.zeros(len(df))
    for e in range(n_envs):
        tr, _, _ = env_masks(e)
        hist_scen[env_of == e] = y_all[tr].mean()
    hist_pool[:] = y_all[path_of < N_TRAIN].mean()
    pred["HistoryMean"] = hist_scen
    pred["QLEN"] = (df.n_open_app.to_numpy() + 1.0) / np.array([mu_e[e] for e in env_of])
    pred["LES"] = df.les.to_numpy() + (1.0 / np.array([mu_e[e] for e in env_of]) - 1.0)
    pred["HOL"] = df.hol.to_numpy() + (1.0 / np.array([mu_e[e] for e in env_of]) - 1.0)
    pred["RCS"] = df.rcs.to_numpy()
    pool_cols = {"HistoryMean": hist_pool, "QLEN": (df.n_open_app.to_numpy() + 1.0) / mu_pool,
                 "LES": df.les.to_numpy() + (1.0 / mu_pool - 1.0),
                 "HOL": df.hol.to_numpy() + (1.0 / mu_pool - 1.0), "RCS": df.rcs.to_numpy()}
    print(f"heuristics done ({time.perf_counter()-t0:.0f}s)", flush=True)

    # ---------- pooled fitted models (app features) ----------
    Xa = X_all[:, IVIS]
    tr_all, va_all = path_of < N_TRAIN, (path_of >= N_TRAIN) & (path_of < N_TRAIN + N_VAL)
    Xtr_p, ytr_p = Xa[tr_all], y_all[tr_all]
    Xva_p, yva_p = Xa[va_all], y_all[va_all]
    pooled = {}
    for name in FITTED:
        if name in POOLED_SKIP:
            continue
        print(f"pooled {name} ({time.perf_counter()-t0:.0f}s)", flush=True)
        pooled[name] = fit_method(name, Xtr_p, ytr_p, Xva_p, yva_p)
    for name in pooled:
        df[f"pred_pooled_{name}"] = pooled[name].predict(Xa)

    # ---------- scenario-specific fits + gather ----------
    rows = []
    histmean_env = {}
    for e in range(n_envs):
        tr, va, te = env_masks(e)
        ytr, yva, yte = y_all[tr], y_all[va], y_all[te]
        histmean_env[e] = float(ytr.mean())
        rec = dict(env=e, rho=df["rho"][te].iloc[0], p_app=df["p_app"][te].iloc[0],
                   policy=df["policy"][te].iloc[0], n_test=int(te.sum()))
        for name in HEURISTICS:
            rec[f"L_app_{name}"] = float(np.mean((pred[name][te] - yte) ** 2))
        for name in FITTED:
            Xc = X_all[:, IVIS]
            m_app = fit_method(name, Xc[tr], ytr, Xc[va], yva)
            rec[f"L_app_{name}"] = mse(m_app, Xc[te], yte)
            Xf = X_all[:, IFULL]
            m_full = fit_method(name, Xf[tr], ytr, Xf[va], yva)
            rec[f"L_full_{name}"] = mse(m_full, Xf[te], yte)
            pc = f"pred_pooled_{name}"
            rec[f"L_pooled_{name}"] = (float(np.mean((df[pc][te] - yte) ** 2))
                                       if pc in df.columns else np.nan)
        rows.append(rec)
        if (e + 1) % 5 == 0:
            print(f"  env {e+1}/{n_envs} ({time.perf_counter()-t0:.0f}s)", flush=True)

    g = pd.DataFrame(rows)
    hm = g["L_app_HistoryMean"].to_numpy()
    fitted_rows = []
    for _, r in g.iterrows():
        for name in FITTED:
            fitted_rows.append(dict(
                env=int(r.env), rho=r.rho, p_app=r.p_app, policy=r.policy, method=name,
                L_app=r[f"L_app_{name}"], L_full=r[f"L_full_{name}"],
                L_pooled=r[f"L_pooled_{name}"], L_histmean=r["L_app_HistoryMean"],
                visibility=r[f"L_app_{name}"] - r[f"L_full_{name}"],
                model=r[f"L_app_{name}"] - r["L_app_HistoryMean"],
                envgap=r[f"L_pooled_{name}"] - r[f"L_app_{name}"]))
    for name in HEURISTICS:
        for _, r in g.iterrows():
            fitted_rows.append(dict(
                env=int(r.env), rho=r.rho, p_app=r.p_app, policy=r.policy, method=name,
                L_app=r[f"L_app_{name}"], L_full=np.nan, L_pooled=np.nan,
                L_histmean=r["L_app_HistoryMean"],
                visibility=np.nan, model=r[f"L_app_{name}"] - r["L_app_HistoryMean"],
                envgap=np.nan))
    long = pd.DataFrame(fitted_rows)
    out = lambda stem, ext: RES / (f"{stem}.{TAG}.{ext}" if TAG else f"{stem}.{ext}")
    long.to_csv(out("gaps_full", "csv"), index=False)
    # wide per-env method ranking
    rank = long.pivot_table(index=["env", "rho", "p_app", "policy"],
                            columns="method", values="L_app")
    rank.to_csv(out("method_ranking", "csv"))

    # ---------- summary ----------
    def med(col):
        return float(long[col].median())
    summary = dict(
        scale=dict(environments=n_envs, paths_per_env=int(df["path"].max()) + 1,
                   train_val_test="20/5/5",
                   methods=list(HEURISTICS) + FITTED),
        mu_hat_pooled=mu_pool,
        visibility_median_by_method={m: med("visibility") for m in FITTED},
        model_median_by_method={m: float(long[long.method == m]["model"].median())
                                for m in FITTED + list(HEURISTICS)},
        model_neg_count={m: int((long[long.method == m]["model"] < 0).sum())
                         for m in FITTED + ["HistoryMean"]},
        env_mean_by_method={m: (None if m in POOLED_SKIP
                                else float(long[long.method == m]["envgap"].mean()))
                            for m in FITTED},
        env_median_by_method={m: (None if m in POOLED_SKIP
                                  else float(long[long.method == m]["envgap"].median()))
                              for m in FITTED},
        env_pos_count={m: (None if m in POOLED_SKIP
                           else int((long[long.method == m]["envgap"] > 0).sum()))
                       for m in FITTED},
        L_app_median_by_method={m: float(long[long.method == m]["L_app"].median())
                                for m in long.method.unique()},
    )
    out("summary_full", "json").write_text(json.dumps(summary, indent=2))

    print("\n--- sanity ---")
    print(f"mu_hat pooled: {mu_pool:.3f} (true 1.0)")
    best = long[long.method.isin(FITTED)].groupby("method")["L_app"].median()
    print("median test MSE by fitted class:\n", best.round(2).to_string())
    print("median model gap by method:\n", summary["model_median_by_method"])
    print("env gap mean/median/pos by method:")
    for m in FITTED:
        if m in POOLED_SKIP:
            print(f"  {m:12s} pooled scope skipped (scenario-only)")
            continue
        pos = summary['env_pos_count'][m]
        tot = int(long[long.method == m]["envgap"].notna().sum())
        print(f"  {m:12s} mean {summary['env_mean_by_method'][m]:8.1f}  "
              f"median {summary['env_median_by_method'][m]:7.1f}  "
              f"pos {pos}/{tot}")
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
