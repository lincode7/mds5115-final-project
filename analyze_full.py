"""Stage 2 (跑实验) of the pipeline: fit every experiment, write its loss records.

Pipeline (docs/WORK_SPLIT.md): run_full.py (stage 1, 实验环境准备)
-> validate.py cv -> best_params + THIS SCRIPT fit -> loss (stage 2, 跑实验,
two tracks) -> merge_fragments.py (stage 3, gap 计算: every gap, once).

Experiment = (env, method); the app/full feature scopes are its two arms.
The record written per experiment carries ONLY its own losses, L_app and
L_full - no gaps, no other experiment's numbers. QLEN's full-state arm
(N_all + 1) / mu_e is computed here natively, so the QLEN record carries
L_full too; other heuristics have no full-state counterpart (L_full = NaN).

Methods: History Mean, QLEN, LES, HOL, RCS (closed-form, app-visible inputs)
and fitted OLS / Ridge / LASSO / EBM / XGBoost / RandomForest / ANN / HGB / kNN
(+ LightGBM when installed: `uv run --with lightgbm`) on the ALL dictionary.
Scopes: scenario-specific (fit on the environment's 20 train paths, tune on
its 5 val paths, test on its 5 test paths) and pooled (fit on all
environments' train paths, blind to e).  mu_hat is estimated from visible app
service durations (C-B) of training paths - the true mu never leaks.
kNN is scenario-only (pooling makes pairwise distances infeasible).

Two INDEPENDENT compute tracks - no intermediate sync point:
  Track A  --pooled-only --methods M --tag T
           pooled fits for method group M (the pooled stage cannot decompose
           by env, hence it is split by method across runners), consuming the
           POOLED best_params file -> pooled_losses.T.csv (env, method,
           L_pooled). Touches nothing else.
  Track B  --envs "0-11" --tag T [--params ...]
           scenario fits for those envs, ALL methods x both arms, consuming
           the PER-ENV best_params file -> gaps_full.T.csv records
           (env, rho, p_app, policy, method, L_app, L_full). Track B never
           reads Track A outputs, so the tracks run in any order, in
           parallel, and each runner finishes independently.
  full mode (no flags)
           pooled + all envs on one machine: same records, one machine.

Hyperparameters come from validate.py's GroupKFold search via --params —
REQUIRED, comma-separated files auto-detected as pooled-flat {"method": params}
and/or per-env nested {"<env>": {method: params}}. A pre-flight coverage gate
aborts before ANY training unless every tunable method (everything except OLS)
has a valid CV entry: Track A requires pooled params, Track B requires
per-env params (no borrowing from pooled, no fallback to factory defaults).
Ridge/LASSO consume the CV-selected alpha directly; XGBoost keeps val-side
early stopping at fit time.

Usage:
  python analyze_full.py [results_dir] [--n-train N] [--n-val N]
                         [--methods OLS,ANN,...] [--tag name]
                         [--pooled-only] [--envs "0-11"]
                         [--params f1.json,f2.json]
Outputs loss records only - gaps_full[.T].csv (env x method records:
L_app / L_full) and pooled_losses[.T].csv (Track A). Every gap (visibility /
model / envgap / policy), method_ranking.csv and summary_full.json are
stage-3 products of merge_fragments.py and are never written here.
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
UNTUNED = {"OLS"}                           # zero tunable hyperparameters
TUNABLE_ALL = tuple(m for m in FITTED_ALL if m not in UNTUNED)
POOLED_SKIP = {"kNN"}                       # scenario-only (pairwise distances)


def has_cv_params(name, table):
    """True iff `name` either needs no tuning (OLS) or has a non-empty CV
    param dict in `table` (with non-null alpha for Ridge/LASSO)."""
    if name in UNTUNED:
        return True
    p = (table or {}).get(name)
    if not isinstance(p, dict) or not p:
        return False
    if name in ("Ridge", "LASSO"):
        return p.get("alpha") is not None
    return True


def require_pooled_params(methods, params_flat):
    """Fail fast if any pooled-capable tunable method lacks pooled CV params."""
    missing = [m for m in methods
               if m not in POOLED_SKIP and not has_cv_params(m, params_flat)]
    if missing:
        raise SystemExit(
            f"missing pooled CV best_params for tunable methods {missing} — "
            "run validate.py --pooled-only and pass --params "
            "best_params_pooled[.<tag>].json (silent fallback to defaults is forbidden)")


def require_env_params(envs, methods, params_nested):
    """Fail fast if any (env, tunable method) cell lacks per-env CV params."""
    missing = [(int(e), m) for e in envs for m in methods
               if not has_cv_params(m, (params_nested or {}).get(str(e)))]
    if missing:
        raise SystemExit(
            f"missing per-env CV best_params for {len(missing)} (env, method) "
            f"cells, e.g. {missing[:10]} — run validate.py --envs ... and pass "
            "--params best_params_env[.<tag>].json (silent fallback to pooled "
            "or factory defaults is forbidden)")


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


def fit_method(name, X, ytr, Xva, yva, params=None):
    """Single computation path for fitting any method on given columns X.
    params = {method: {param: value}} resolved by the caller (pooled flat or
    per-env nested entry); keys already carry pipeline prefixes where
    applicable. Every tunable method (everything except OLS) MUST supply valid
    CV params — missing entries abort immediately instead of falling back to
    defaults. XGBoost early-stops on the val slice."""
    if name == "OLS":
        return ols().fit(X, ytr)
    if not has_cv_params(name, params):
        raise SystemExit(
            f"missing CV best_params for tunable method {name!r} — "
            "run validate.py and pass --params (silent fallback is forbidden)")
    p = params[name]
    if name in ("Ridge", "LASSO"):
        return FIT[name](float(p["alpha"])).fit(X, ytr)
    est = FIT[name]()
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
                         "with run_full.py")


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
    if _PARAMS_SPEC is None:
        raise SystemExit(
            "--params is required: stage 2 fits only with CV-selected params "
            "(validate.py -> best_params_{pooled,env}[.<tag>].json, comma-"
            "separated for both tracks). Training without them is exactly the "
            "closed-loop violation the params coverage gate exists for.")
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

    def env_masks(ei):
        m = env_of == ei
        return (m & (path_of < N_TRAIN),
                m & (path_of >= N_TRAIN) & (path_of < N_TRAIN + N_VAL),
                m & (path_of >= N_TRAIN + N_VAL))

    # mu_hat per environment, from TRAIN paths only (svc_n-weighted)
    tr_ps = ps[ps.path < N_TRAIN]
    mu_e = {e: float((tr_ps[tr_ps.env == e].mu_hat * tr_ps[tr_ps.env == e].svc_n).sum()
                     / tr_ps[tr_ps.env == e].svc_n.sum()) for e in range(n_envs)}

    # ---------- pre-flight CV params coverage gate (BEFORE any training) ----------
    if not ENV_SPEC:
        if POOLED_ONLY and all(name in POOLED_SKIP for name in FITTED):
            raise SystemExit("--pooled-only with no pooled-capable method "
                             "(kNN is scenario-only) — nothing to fit")
        require_pooled_params(FITTED, PARAMS_FLAT)
    ENVS = parse_envs(ENV_SPEC, n_envs) if ENV_SPEC else list(range(n_envs))
    if not POOLED_ONLY:
        require_env_params(ENVS, FITTED, PARAMS_NESTED)

    # ---------- Track A: pooled stage (method-split; cannot decompose by env) ----------
    Xa = X_all[:, IVIS]
    tr_all, va_all = path_of < N_TRAIN, (path_of >= N_TRAIN) & (path_of < N_TRAIN + N_VAL)
    Xtr_p, ytr_p = Xa[tr_all], y_all[tr_all]
    Xva_p, yva_p = Xa[va_all], y_all[va_all]

    if not ENV_SPEC:
        pooled_tunable = [m for m in FITTED if m not in POOLED_SKIP and m not in UNTUNED]
        if pooled_tunable:
            print(f"pooled params [CV verified]: {', '.join(pooled_tunable)}", flush=True)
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
        if POOLED_ONLY:
            print(f"pooled stage done ({time.perf_counter()-t0:.0f}s) -> "
                  f"{_out('pooled_losses', 'csv')}")
            return

    # ---------- closed-form heuristic predictions (app-visible scope) ----------
    pred = {}
    hist_scen = np.zeros(len(df))
    for e in range(n_envs):
        tr, _, _ = env_masks(e)
        hist_scen[env_of == e] = y_all[tr].mean()
    pred["HistoryMean"] = hist_scen
    mu_e_arr = np.array([mu_e[e] for e in env_of])
    pred["QLEN"] = (df.n_open_app.to_numpy() + 1.0) / mu_e_arr
    pred["LES"] = df.les.to_numpy() + (1.0 / mu_e_arr - 1.0)
    pred["HOL"] = df.hol.to_numpy() + (1.0 / mu_e_arr - 1.0)
    pred["RCS"] = df.rcs.to_numpy()
    # QLEN's full-state arm (the paper's queueing benchmark): the same formula
    # on n_open_all - computed natively so the experiment record carries
    # L_full for QLEN; other heuristics have no full-state counterpart
    qlen_full = (df.n_open_all.to_numpy() + 1.0) / mu_e_arr
    print(f"heuristics done ({time.perf_counter()-t0:.0f}s)", flush=True)

    # ---------- Track B: scenario-specific fits + gather ----------
    if ENV_SPEC:
        print(f"Track B fragment: {len(ENVS)} envs {ENVS[0]}..{ENVS[-1]} of {n_envs}; "
              "records carry L_app/L_full only — merge_fragments.py (stage 3) "
              "computes every gap", flush=True)
        if SELECTED is not None:
            print("note: --methods restricts this fragment — the merge coverage "
                  "gate expects ALL methods per env", flush=True)

    rows = []
    for i, e in enumerate(ENVS):
        tr, va, te = env_masks(e)
        ytr, yva, yte = y_all[tr], y_all[va], y_all[te]
        rec = dict(env=e, rho=df["rho"][te].iloc[0], p_app=df["p_app"][te].iloc[0],
                   policy=df["policy"][te].iloc[0], n_test=int(te.sum()))
        P = (PARAMS_NESTED or {}).get(str(e), {})
        for name in HEURISTICS:
            rec[f"L_app_{name}"] = float(np.mean((pred[name][te] - yte) ** 2))
            rec[f"L_full_{name}"] = (float(np.mean((qlen_full[te] - yte) ** 2))
                                     if name == "QLEN" else np.nan)
        for name in FITTED:
            Xc = X_all[:, IVIS]
            m_app = fit_method(name, Xc[tr], ytr, Xc[va], yva, params=P)
            rec[f"L_app_{name}"] = mse(m_app, Xc[te], yte)
            Xf = X_all[:, IFULL]
            m_full = fit_method(name, Xf[tr], ytr, Xf[va], yva, params=P)
            rec[f"L_full_{name}"] = mse(m_full, Xf[te], yte)
        rows.append(rec)
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(ENVS)} envs ({time.perf_counter()-t0:.0f}s)", flush=True)

    g = pd.DataFrame(rows)
    fitted_rows = []
    for methods in (FITTED, HEURISTICS):
        for name in methods:
            for _, r in g.iterrows():
                fitted_rows.append(dict(
                    env=int(r.env), rho=r.rho, p_app=r.p_app, policy=r.policy,
                    method=name,
                    L_app=r[f"L_app_{name}"], L_full=r[f"L_full_{name}"]))
    long = pd.DataFrame(fitted_rows)
    long.to_csv(_out("gaps_full", "csv"), index=False)

    if TAG:
        env_tunable = [m for m in FITTED if m not in UNTUNED]
        if env_tunable:
            print(f"env params [per-env CV verified]: {', '.join(env_tunable)}")
        print(f"fragment done ({time.perf_counter()-t0:.0f}s): {len(long)} records, "
              f"{len(ENVS)} envs -> {_out('gaps_full', 'csv')} (experiment records: "
              "stage-3 merge_fragments.py computes every gap)")
        return

    print(f"records done ({time.perf_counter()-t0:.0f}s) -> "
          f"{_out('gaps_full', 'csv')}, {_out('pooled_losses', 'csv')}; "
          "run merge_fragments.py (stage 3) for every gap, method_ranking.csv "
          "and summary_full.json")


if __name__ == "__main__":
    main()
