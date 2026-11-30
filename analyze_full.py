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

Fragment mode for the compute-split runs (WORK_SPLIT.md) — the matrix is
balanced by DATA (per-env cost is uniform), with the pooled stage split by
method because it cannot decompose by env:
  --pooled-only            fit pooled models only, write pooled_losses.csv
                           (env, method, L_pooled) — per-runner: --tag
  --envs "0-11,36-47"      scenario fits for those envs only (all methods);
                           L_pooled joined from the merged pooled_losses.csv
  full mode (no flags)     pooled + all envs, canonical outputs; also writes
                           pooled_losses.csv as a byproduct
Usage:
  python analyze_full.py [results_dir] [--n-train N] [--n-val N]
                         [--methods OLS,ANN,...] [--tag name]
                         [--pooled-only] [--envs "0-11"]
                         [--params best_params.<tag>.json]
Outputs <results_dir>/gaps_full.csv, method_ranking.csv, summary_full.json,
pooled_losses.csv (fragments carry the tag before the extension).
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
POOLED_ONLY = "--pooled-only" in _ARGS
ENV_SPEC = _arg_str("--envs")               # e.g. "0-11,36-47"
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
if ENV_SPEC and not TAG:
    raise SystemExit("--envs fragment mode requires --tag "
                     "(canonical gaps_full.csv stays merge-only)")


def _parse_envs(spec, n_envs):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    bad = sorted({e for e in out if not 0 <= e < n_envs})
    if bad:
        raise SystemExit(f"--envs out of range {bad} (valid 0..{n_envs - 1})")
    return sorted(set(out))


def _out(stem, ext):
    return RES / (f"{stem}.{TAG}.{ext}" if TAG else f"{stem}.{ext}")


_PARAMS_FILE = _arg_str("--params")
if _PARAMS_FILE:
    if not Path(_PARAMS_FILE).exists():
        raise SystemExit(f"--params file not found: {_PARAMS_FILE} — "
                         "run validate.py first and merge_fragments.py to assemble it")
    PARAMS = json.loads(Path(_PARAMS_FILE).read_text())
else:
    PARAMS = None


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


def fit_method(name, X, ytr, Xva, yva, params=None):
    """Single computation path for fitting any method on given columns X.
    params (from validate.py best_params.json, optional) override factory
    hyperparams via set_params — keys already carry pipeline prefixes where
    applicable. Ridge/LASSO ignore it: their alpha selection in fit_linear
    IS the regularization/CV step."""
    if params and name in params and name not in ("Ridge", "LASSO", "OLS"):
        est = FIT[name]()
        est.set_params(**params[name])
    else:
        est = FIT[name]() if name not in ("Ridge", "LASSO") else None
    if name == "OLS":
        return ols().fit(X, ytr)
    if name in ("Ridge", "LASSO"):
        return fit_linear(FIT[name], X, ytr, Xva, yva)
    if name == "XGBoost":
        return est.fit(X, ytr, eval_set=[(Xva, yva)], verbose=False)
    return est.fit(X, ytr)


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

    # ---------- pooled stage (method-split; cannot decompose by env) ----------
    Xa = X_all[:, IVIS]
    tr_all, va_all = path_of < N_TRAIN, (path_of >= N_TRAIN) & (path_of < N_TRAIN + N_VAL)
    Xtr_p, ytr_p = Xa[tr_all], y_all[tr_all]
    Xva_p, yva_p = Xa[va_all], y_all[va_all]

    if ENV_SPEC:
        pl_path = RES / "pooled_losses.csv"
        if not pl_path.exists():
            raise SystemExit(f"{pl_path} missing — run the pooled stage first "
                             "(--pooled-only fragments + merge_fragments.py, or a full run)")
        pooled_losses = pd.read_csv(pl_path)
        ENVS = _parse_envs(ENV_SPEC, n_envs)
        print(f"scenario fragment: {len(ENVS)} envs {ENVS[0]}..{ENVS[-1]} "
              f"of {n_envs}", flush=True)
    else:
        pooled = {}
        for name in FITTED:
            if name in POOLED_SKIP:
                continue
            print(f"pooled {name} ({time.perf_counter()-t0:.0f}s)", flush=True)
            pooled[name] = fit_method(name, Xtr_p, ytr_p, Xva_p, yva_p, params=PARAMS)
        rows_pl = [dict(env=e, method=name, L_pooled=mse(m, Xa[te_m], y_all[te_m]))
                   for e in range(n_envs)
                   for name, m in pooled.items()
                   for te_m in (env_masks(e)[2],)]
        pooled_losses = pd.DataFrame(rows_pl)
        pooled_losses.to_csv(_out("pooled_losses", "csv"), index=False)
        if POOLED_ONLY:
            print(f"pooled stage done ({time.perf_counter()-t0:.0f}s) -> "
                  f"{_out('pooled_losses', 'csv')}")
            return
        ENVS = list(range(n_envs))
    pl_map = {(int(r.env), str(r.method)): float(r.L_pooled)
              for r in pooled_losses.itertuples()}

    # ---------- scenario-specific fits + gather ----------
    rows = []
    for i, e in enumerate(ENVS):
        tr, va, te = env_masks(e)
        ytr, yva, yte = y_all[tr], y_all[va], y_all[te]
        rec = dict(env=e, rho=df["rho"][te].iloc[0], p_app=df["p_app"][te].iloc[0],
                   policy=df["policy"][te].iloc[0], n_test=int(te.sum()))
        for name in HEURISTICS:
            rec[f"L_app_{name}"] = float(np.mean((pred[name][te] - yte) ** 2))
            lp = float(np.mean((pool_cols[name][te] - yte) ** 2))
            rec[f"L_pooled_{name}"] = lp                 # closed-form pooled scope
            rec[f"envgap_{name}"] = lp - rec[f"L_app_{name}"]
        for name in FITTED:
            Xc = X_all[:, IVIS]
            m_app = fit_method(name, Xc[tr], ytr, Xc[va], yva, params=PARAMS)
            rec[f"L_app_{name}"] = mse(m_app, Xc[te], yte)
            Xf = X_all[:, IFULL]
            m_full = fit_method(name, Xf[tr], ytr, Xf[va], yva, params=PARAMS)
            rec[f"L_full_{name}"] = mse(m_full, Xf[te], yte)
            rec[f"L_pooled_{name}"] = pl_map.get((e, name), np.nan)
        rows.append(rec)
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(ENVS)} envs ({time.perf_counter()-t0:.0f}s)", flush=True)

    g = pd.DataFrame(rows)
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
                L_app=r[f"L_app_{name}"], L_full=np.nan,
                L_pooled=r[f"L_pooled_{name}"],
                L_histmean=r["L_app_HistoryMean"],
                visibility=np.nan, model=r[f"L_app_{name}"] - r["L_app_HistoryMean"],
                envgap=r[f"envgap_{name}"]))
    long = pd.DataFrame(fitted_rows)
    long.to_csv(_out("gaps_full", "csv"), index=False)
    # wide per-env method ranking
    rank = long.pivot_table(index=["env", "rho", "p_app", "policy"],
                            columns="method", values="L_app")
    rank.to_csv(_out("method_ranking", "csv"))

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
                            for m in FITTED + list(HEURISTICS)},
        env_median_by_method={m: (None if m in POOLED_SKIP
                                  else float(long[long.method == m]["envgap"].median()))
                              for m in FITTED + list(HEURISTICS)},
        env_pos_count={m: (None if m in POOLED_SKIP
                           else int((long[long.method == m]["envgap"] > 0).sum()))
                       for m in FITTED + list(HEURISTICS)},
        L_app_median_by_method={m: float(long[long.method == m]["L_app"].median())
                                for m in long.method.unique()},
    )
    _out("summary_full", "json").write_text(json.dumps(summary, indent=2))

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
