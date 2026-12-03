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

Two INDEPENDENT compute tracks (docs/WORK_SPLIT.md) — no intermediate sync
point; merge_fragments.py joins them and owns every cross-track quantity:
  Track A  --pooled-only --methods M --tag T
           pooled fits for method group M (the pooled stage cannot decompose
           by env, hence it is split by method across runners), consuming the
           POOLED best_params file -> pooled_losses.T.csv (env, method,
           L_pooled). Touches nothing else.
  Track B  --envs "0-11" --tag T [--params ...]
           scenario fits for those envs, ALL methods x app/full scopes,
           consuming the PER-ENV best_params file -> gaps_full.T.csv.
           Heuristic rows carry their closed-form pooled scope inline;
           fitted rows carry L_pooled = NaN by design — merge_fragments.py
           joins pooled_losses and computes envgap. Track B never reads
           Track A outputs, so the tracks run in any order, in parallel,
           and each runner finishes independently.
  full mode (no flags)
           pooled + all envs on one machine: canonical outputs with envgap
           computed inline; also writes pooled_losses.csv as a byproduct.

Hyperparameters come from validate.py's GroupKFold search via --params
(comma-separated files; auto-detected as pooled-flat {"method": params} or
per-env nested {"<env>": {method: params}}). Ridge/LASSO consume the CV-
selected alpha directly; without --params they fall back to val-side alpha
selection (smoke mode). XGBoost keeps val-side early stopping at fit time.

summary_full.json has ONE computation path: build_summary() below, called by
the full mode here AND by merge_fragments.py on the merged table — never
re-derive summary metrics anywhere else.

Usage:
  python analyze_full.py [results_dir] [--n-train N] [--n-val N]
                         [--methods OLS,ANN,...] [--tag name]
                         [--pooled-only] [--envs "0-11"]
                         [--params f1.json,f2.json]
Outputs <results_dir>/gaps_full.csv, method_ranking.csv, summary_full.json,
pooled_losses.csv (fragments carry the tag before the extension; fragment
runs write gaps only — method ranking and summary are merge-side
recomputations from the assembled table).
"""
import json, sys, time
from collections import defaultdict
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
RIDGE_ALPHAS = (0.03, 1.0, 30.0)            # fallback val-side selection (no --params)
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
          "(rerun with --with lightgbm; a fragment missing the method is "
          "rejected by merge_fragments.py's coverage gate)")
if SELECTED is not None:
    unknown = SELECTED - set(FIT)
    if unknown:
        print(f"note: ignoring unknown --methods entries: {sorted(unknown)}")
    FIT = {k: v for k, v in FIT.items() if k in SELECTED}

FITTED = list(FIT)
FITTED_ALL = ("OLS", "Ridge", "LASSO", "XGBoost", "EBM", "RandomForest",
              "ANN", "HGB", "kNN", "LightGBM")   # design roster, env-independent
POOLED_SKIP = {"kNN"}                       # scenario-only (pairwise distances)


def load_params(spec):
    """Parse the comma-separated --params list into (flat, nested).

    A file whose top-level keys are all digit strings is a PER-ENV table
    {"<env>": {method: params}} (validate.py Track B); anything else is a
    POOLED table {method: params} (validate.py Track A). Missing files abort
    with the fix instead of a traceback."""
    flat, nested = {}, {}
    for path in spec.split(","):
        path = path.strip()
        if not path:
            continue
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"--params file not found: {p} — run validate.py "
                             "(and merge_fragments.py for the canonical files)")
        data = json.loads(p.read_text())
        if data and all(str(k).isdigit() for k in data):
            for e, mp in data.items():
                nested.setdefault(str(e), {}).update(mp)
        else:
            flat.update(data)
    return (flat or None), (nested or None)


_PARAMS_SPEC = _arg_str("--params")
PARAMS_FLAT, PARAMS_NESTED = load_params(_PARAMS_SPEC) if _PARAMS_SPEC else (None, None)


def parse_envs(spec, n_envs):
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


def fit_linear(make, Xtr, ytr, Xva, yva):
    """Fallback Ridge/LASSO alpha selection on val (used only when no
    --params file carries the CV-selected alpha — e.g. smoke runs)."""
    best, best_m = None, np.inf
    for a in RIDGE_ALPHAS if make is ridge else LASSO_ALPHAS:
        m = make(a).fit(Xtr, ytr)
        mm = float(np.mean((m.predict(Xva) - yva) ** 2))
        if mm < best_m:
            best, best_m = m, mm
    return best


def fit_method(name, X, ytr, Xva, yva, params=None):
    """Single computation path for fitting any method on given columns X.
    params = {method: {param: value}} resolved by the caller (pooled flat or
    per-env nested entry); keys already carry pipeline prefixes where
    applicable. Methods absent from params use factory defaults (Ridge/LASSO:
    val-side alpha fallback). XGBoost early-stops on the val slice."""
    p = (params or {}).get(name)
    if name == "OLS":
        return ols().fit(X, ytr)
    if name in ("Ridge", "LASSO"):
        if p and "alpha" in p:
            return FIT[name](float(p["alpha"])).fit(X, ytr)
        return fit_linear(FIT[name], X, ytr, Xva, yva)
    est = FIT[name]()
    if p:
        est.set_params(**p)
    if name == "XGBoost":
        return est.fit(X, ytr, eval_set=[(Xva, yva)], verbose=False)
    return est.fit(X, ytr)


def mse(model, X, y):
    return float(np.mean((model.predict(X) - y) ** 2))


def schema_guard(ps, res):
    found = set(ps["schema"].unique()) if "schema" in ps.columns else set()
    if found != {SCHEMA}:
        raise SystemExit(f"{res} predates schema {SCHEMA!r} (found "
                         f"{sorted(found) or 'no marker'}) — regenerate "
                         "with run_full.py / run_pilot.py")


def build_summary(long, mu_pool, n_envs, n_paths, n_train, n_val):
    """The ONE computation path for summary_full.json — full mode and
    merge_fragments.py both call this on their (identical) long tables. The
    method roster is derived from the TABLE against the FITTED_ALL design
    roster (never this process's installed packages), so summaries are
    identical no matter which machine merges."""
    methods = [m for m in FITTED_ALL if (long.method == m).any()]

    def msk(col, m):
        return float(long.loc[long.method == m, col].median())

    summary = dict(
        scale=dict(environments=int(n_envs), paths_per_env=int(n_paths),
                   train_val_test=f"{n_train}/{n_val}/{n_paths - n_train - n_val}",
                   methods=list(HEURISTICS) + methods),
        mu_hat_pooled=float(mu_pool),
        visibility_median_by_method={m: msk("visibility", m) for m in methods},
        model_median_by_method={m: msk("model", m) for m in methods + list(HEURISTICS)},
        model_neg_count={m: int((long.loc[long.method == m, "model"] < 0).sum())
                         for m in methods + ["HistoryMean"]},
        env_mean_by_method={m: (None if m in POOLED_SKIP
                                else float(long.loc[long.method == m, "envgap"].mean()))
                            for m in methods + list(HEURISTICS)},
        env_median_by_method={m: (None if m in POOLED_SKIP else msk("envgap", m))
                              for m in methods + list(HEURISTICS)},
        env_pos_count={m: (None if m in POOLED_SKIP
                           else int((long.loc[long.method == m, "envgap"] > 0).sum()))
                       for m in methods + list(HEURISTICS)},
        L_app_median_by_method={m: float(long.loc[long.method == m, "L_app"].median())
                                for m in long.method.unique()},
    )
    return summary


def main():
    t0 = time.perf_counter()
    if SELECTED is not None and not TAG:
        raise SystemExit("--methods fragment mode requires --tag "
                         "(canonical pooled_losses.csv would become a subset)")
    if ENV_SPEC and not TAG:
        raise SystemExit("--envs fragment mode requires --tag "
                         "(canonical gaps_full.csv stays merge-only)")
    if POOLED_ONLY and ENV_SPEC:
        raise SystemExit("--pooled-only and --envs are the two tracks; "
                         "run them as separate commands")
    df = pd.read_parquet(RES / "paths.parquet")
    ps = pd.read_csv(RES / "path_stats.csv")
    schema_guard(ps, RES)
    X_all = df[FEATURES].to_numpy()
    y_all = df["T"].to_numpy()
    env_of = df["env"].to_numpy()
    path_of = df["path"].to_numpy()
    n_envs = int(df["env"].max()) + 1
    n_paths = int(df["path"].max()) + 1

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

    # ---------- Track A: pooled stage (method-split; cannot decompose by env) ----------
    Xa = X_all[:, IVIS]
    tr_all, va_all = path_of < N_TRAIN, (path_of >= N_TRAIN) & (path_of < N_TRAIN + N_VAL)
    Xtr_p, ytr_p = Xa[tr_all], y_all[tr_all]
    Xva_p, yva_p = Xa[va_all], y_all[va_all]

    pl_map = {}                             # empty on Track B (joined at merge)
    if not ENV_SPEC:
        if POOLED_ONLY and all(name in POOLED_SKIP for name in FITTED):
            raise SystemExit("--pooled-only with no pooled-capable method "
                             "(kNN is scenario-only) — nothing to fit")
        src = defaultdict(set)
        for name in FITTED:
            if name in POOLED_SKIP:
                continue
            if PARAMS_FLAT and name in PARAMS_FLAT:
                src["pooled CV best_params"].add(name)
            elif PARAMS_FLAT is not None or PARAMS_NESTED is not None:
                src["factory defaults (absent in --params)"].add(name)
        if src:
            for s, ms in sorted(src.items()):
                print(f"pooled params [{s}]: {', '.join(sorted(ms))}", flush=True)
        pooled = {}
        for name in FITTED:
            if name in POOLED_SKIP:
                continue
            print(f"pooled {name} ({time.perf_counter()-t0:.0f}s)", flush=True)
            pooled[name] = fit_method(name, Xtr_p, ytr_p, Xva_p, yva_p,
                                      params=PARAMS_FLAT)
        rows_pl = [dict(env=e, method=name, L_pooled=mse(m, Xa[te_m], y_all[te_m]))
                   for e in range(n_envs)
                   for name, m in pooled.items()
                   for te_m in (env_masks(e)[2],)]
        pooled_losses = pd.DataFrame(rows_pl)
        pooled_losses.to_csv(_out("pooled_losses", "csv"), index=False)
        pl_map = {(int(r.env), str(r.method)): float(r.L_pooled)
                  for r in pooled_losses.itertuples()}
        if POOLED_ONLY:
            print(f"pooled stage done ({time.perf_counter()-t0:.0f}s) -> "
                  f"{_out('pooled_losses', 'csv')}")
            return

    # ---------- closed-form heuristic predictions (needed by the env stage) ----------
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

    # ---------- Track B: scenario-specific fits + gather ----------
    if ENV_SPEC:
        ENVS = parse_envs(ENV_SPEC, n_envs)
        print(f"Track B fragment: {len(ENVS)} envs {ENVS[0]}..{ENVS[-1]} of {n_envs}; "
              f"fitted rows carry L_pooled=NaN — merge_fragments.py joins Track A",
              flush=True)
        if SELECTED is not None:
            print("note: --methods restricts this fragment — the merge coverage "
                  "gate expects ALL methods per env", flush=True)
    else:
        ENVS = list(range(n_envs))

    src_b = defaultdict(set)

    def env_params(e):
        """best_params for env e: per-env CV entry first, pooled flat table as
        a noted fallback, factory defaults last (all sources reported)."""
        p = {}
        if PARAMS_NESTED:
            for m, v in PARAMS_NESTED.get(str(e), {}).items():
                p[m] = v
                src_b["per-env CV best_params"].add(m)
        if PARAMS_FLAT:
            for m, v in PARAMS_FLAT.items():
                if m not in p:
                    p[m] = v
                    src_b["pooled params (fallback)"].add(m)
        if PARAMS_FLAT is not None or PARAMS_NESTED is not None:
            for name in FITTED:
                if name not in p:
                    src_b["factory defaults (absent in --params)"].add(name)
        return p

    rows = []
    for i, e in enumerate(ENVS):
        tr, va, te = env_masks(e)
        ytr, yva, yte = y_all[tr], y_all[va], y_all[te]
        rec = dict(env=e, rho=df["rho"][te].iloc[0], p_app=df["p_app"][te].iloc[0],
                   policy=df["policy"][te].iloc[0], n_test=int(te.sum()))
        P = env_params(e)
        for name in HEURISTICS:
            rec[f"L_app_{name}"] = float(np.mean((pred[name][te] - yte) ** 2))
            lp = float(np.mean((pool_cols[name][te] - yte) ** 2))
            rec[f"L_pooled_{name}"] = lp                 # closed-form pooled scope
            rec[f"envgap_{name}"] = lp - rec[f"L_app_{name}"]
        for name in FITTED:
            Xc = X_all[:, IVIS]
            m_app = fit_method(name, Xc[tr], ytr, Xc[va], yva, params=P)
            rec[f"L_app_{name}"] = mse(m_app, Xc[te], yte)
            Xf = X_all[:, IFULL]
            m_full = fit_method(name, Xf[tr], ytr, Xf[va], yva, params=P)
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

    if TAG:
        for s, ms in sorted(src_b.items()):
            print(f"env params [{s}]: {', '.join(sorted(ms))}")
        print(f"fragment done ({time.perf_counter()-t0:.0f}s): {len(long)} rows, "
              f"{len(ENVS)} envs -> {_out('gaps_full', 'csv')} "
              "(method_ranking/summary are computed by merge_fragments.py)")
        return

    # ---------- canonical-only outputs (full mode) ----------
    rank = long.pivot_table(index=["env", "rho", "p_app", "policy"],
                            columns="method", values="L_app")
    rank.to_csv(_out("method_ranking", "csv"))
    summary = build_summary(long, mu_pool, n_envs, n_paths, N_TRAIN, N_VAL)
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
