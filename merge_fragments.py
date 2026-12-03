"""Stage 3 (gap 计算): assemble experiment records, compute every gap once.

Pipeline (docs/WORK_SPLIT.md): run_full.py (stage 1, 实验环境准备)
-> validate.py cv->best_params + analyze_full.py fit->loss (stage 2, 跑实验,
two tracks) -> THIS SCRIPT (stage 3).

Inputs — experiment records only:
  pooled_losses.<tag>.csv   Track A records: (env, method, L_pooled)
  gaps_full.<tag>.csv       Track B records: (env, rho, p_app, policy, method,
                            L_app, L_full)
  validation/<fam>.<tag>.csv, validation/best_params_{pooled,env}.<tag>.json
A canonical gaps_full.csv / pooled_losses.csv from a full-mode run acts as the
lowest-precedence base only when no runner fragments exist, so re-merges stay
correct while a stale canonical file can never mask a missing fragment.

Computed HERE, each exactly once — records never carry another experiment's
numbers, so every cross-experiment quantity has this single computation site:
  L_pooled    fitted methods: joined from Track A records; heuristics:
              closed-form pooled-scope losses computed from paths.parquet
              (no training, so no Track A process exists for them)
  visibility  = L_app - L_full                    within-experiment
  model       = L_app - L_app of the (env, HistoryMean) record
  envgap      = L_pooled - L_app
  policy dL   = L(scope, policy) - L(scope, FCFS) per regime/scope/method,
                with the n-weighted operational pairing from path_stats.csv
                (dT_app / dT_dine vs the FCFS cell, app rejection rate —
                thresh shrinks the served sample, so a raw T_overall
                comparison would be unfair to it) -> policy_eval/
                (deltas_long, policy_ranking, ops_deltas, best_policy + figs).
                "Best policy" = lowest median-across-methods dL_app per
                regime; the final criterion weighting (prediction only vs
                prediction+operations) is a kickoff decision — WORK_SPLIT.md.

Hard gates — the single place cross-track consistency is enforced:
  1. gaps coverage: every (env x method) cell must exist across all records,
     else abort with a non-zero exit (a runner missing a method — e.g. a
     forgotten --with lightgbm — can no longer poison the canonical file).
  2. pooled coverage: every env x pooled-capable method must have L_pooled.
  3. summary_full.json is recomputed from the merged table via
     analyze_full.build_summary — never assembled from per-fragment stats.
  4. best_params files are deep-merged per method (pooled) / per env+method
     (env); conflicting values for the same cell abort the merge.
  5. CV params coverage: canonical best_params_pooled.json and
     best_params_env.json must exist and cover every tunable method (all
     fitted methods except OLS) across every env — missing entries abort.

Usage: python merge_fragments.py [results_dir] [--n-train N] [--n-val N]
Outputs <results>/gaps_full.csv (records + every gap), pooled_losses.csv,
method_ranking.csv, summary_full.json, policy_eval/ + validation/ canonical
files.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).parent))
from analyze_full import (FITTED_ALL, HEURISTICS, N_TRAIN, N_VAL, POOLED_SKIP, RES,
                          build_summary, require_env_params, require_pooled_params,
                          schema_guard)

# every method with a pooled-scope loss: all heuristics (closed form) + fitted
# except scenario-only kNN
POOLED_NEEDS = [m for m in list(HEURISTICS) + list(FITTED_ALL)
                if m not in POOLED_SKIP]
SCOPES = ("L_app", "L_full", "L_pooled")
GAPS_COLS = ["env", "rho", "p_app", "policy", "method", "L_app", "L_full"]
POOLED_COLS = ["env", "method", "L_pooled"]


def _concat(base_name, pattern, keys, expected_cols):
    """Assemble from tagged fragments; the canonical base enters only when no
    fragment exists. The exact record-column set is enforced so fragments from
    an older protocol cannot leak legacy columns into the canonical file.
    Returns (frame or None, fragment paths used)."""
    frags = sorted(RES.glob(pattern))
    frames = []
    base = RES / base_name
    if base.exists() and not frags:
        frames.append(pd.read_csv(base))
    frames += [pd.read_csv(f) for f in frags]
    if not frames:
        return None, []
    out = pd.concat(frames, ignore_index=True)
    if list(out.columns) != expected_cols:
        raise SystemExit(
            f"{base_name} records have columns {list(out.columns)}, expected "
            f"{expected_cols} — stale fragments from an older protocol? delete "
            "them and re-run the stage-2 commands")
    before = len(out)
    out = out.drop_duplicates(subset=keys, keep="last")
    if len(out) < before:
        print(f"dropped {before - len(out)} duplicate rows on {list(keys)}")
    return out, frags


def _deep_merge_flat(pattern):
    """best_params_pooled fragments: {method: {key: value}}. Conflicting
    values for the same [method][key] cell abort the merge."""
    frags = sorted(RES.glob(pattern))
    merged = {}
    for f in frags:
        for m, params in json.loads(f.read_text()).items():
            slot = merged.setdefault(m, {})
            for k, v in params.items():
                if k in slot and slot[k] != v:
                    raise SystemExit(
                        f"conflicting best_params_pooled for [{m}][{k}]: "
                        f"{slot[k]!r} vs {v!r} ({f.name} vs an earlier "
                        "fragment) — unify the search budgets or drop the "
                        "stale fragment/canonical file")
                slot[k] = v
    return merged, frags


def _deep_merge_env(pattern):
    """best_params_env fragments: {"<env>": {method: {key: value}}}. Conflicting
    values for the same [env][method][key] cell abort the merge (two runners
    owning the same env is an assignment bug)."""
    frags = sorted(RES.glob(pattern))
    merged = {}
    for f in frags:
        for env, methods in json.loads(f.read_text()).items():
            for m, params in methods.items():
                slot = merged.setdefault(env, {}).setdefault(m, {})
                for k, v in params.items():
                    if k in slot and slot[k] != v:
                        raise SystemExit(
                            f"conflicting best_params_env for [{env}][{m}][{k}]: "
                            f"{slot[k]!r} vs {v!r} ({f.name} vs an earlier "
                            "fragment) — env blocks must not overlap; unify "
                            "budgets or drop the stale fragment/canonical file")
                    slot[k] = v
    return merged, frags


def _heuristic_pooled_losses(df, mu_pool, n_train, n_val):
    """Closed-form pooled-scope heuristic losses, computed from the parquet —
    heuristics need no training, so no Track A process exists for them; stage
    3 is their single computation site."""
    y = df["T"].to_numpy()
    env_of = df["env"].to_numpy()
    path_of = df["path"].to_numpy()
    te_all = path_of >= n_train + n_val
    n_open_app = df.n_open_app.to_numpy()
    inv_mu = 1.0 / mu_pool
    preds = {
        "HistoryMean": np.full(len(y), y[path_of < n_train].mean()),
        "QLEN": (n_open_app + 1.0) * inv_mu,
        "LES": df.les.to_numpy() + (inv_mu - 1.0),
        "HOL": df.hol.to_numpy() + (inv_mu - 1.0),
        "RCS": df.rcs.to_numpy(),
    }
    rows = []
    for e in range(int(df["env"].max()) + 1):
        te = te_all & (env_of == e)
        for name, p in preds.items():
            rows.append(dict(env=e, method=name,
                             L_pooled=float(np.mean((p[te] - y[te]) ** 2))))
    return rows


def _wmean(g, col, wcol):
    return float(np.average(g[col], weights=g[wcol])) if len(g) else np.nan


def _heat(fig, ax, table, title, fmt="{:+.1f}"):
    """Heatmap of a policy x columns table centered at 0; NaN-safe."""
    t = table.dropna(axis=1, how="all")
    if t.empty:
        ax.set_visible(False)
        return
    vmax = np.nanmax(np.abs(t.to_numpy(dtype=float)))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    im = ax.imshow(t.to_numpy(dtype=float), cmap="RdBu_r", norm=norm, aspect="auto")
    ax.set_xticks(range(t.shape[1]), t.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(t.shape[0]), t.index, fontsize=7)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iloc[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6)
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)


def _policy_eval(long, ps, mu_pool):
    """The 4th gap: dL(scope, policy, regime) = L(scope, policy) - L(scope,
    FCFS), plus the operational pairing from path_stats.csv and the per-regime
    best policy. Runs on the fully merged table (the FCFS baseline cell of a
    regime may live in any runner's env block)."""
    out = RES / "policy_eval"
    figs = out / "figs"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(exist_ok=True)

    # dL per scope vs the FCFS cell of the same regime
    deltas = []
    for scope in SCOPES:
        base = (long[long.policy == "FCFS"]
                .set_index(["rho", "p_app", "method"])[scope].rename("L_fcfs"))
        sl = long[long.policy != "FCFS"].merge(
            base, on=["rho", "p_app", "method"], how="left")
        deltas.append(pd.DataFrame(dict(
            scope=scope, rho=sl.rho, p_app=sl.p_app, policy=sl.policy,
            method=sl.method, L=sl[scope], L_fcfs=sl.L_fcfs, dL=sl[scope] - sl.L_fcfs)))
    deltas = pd.concat(deltas, ignore_index=True)
    deltas.to_csv(out / "deltas_long.csv", index=False)

    rank = (deltas[deltas.scope == "L_app"]
            .groupby(["policy", "method"])["dL"].median().unstack("method"))
    rank.to_csv(out / "policy_ranking.csv")

    ops_rows = []
    for (rho, p_app), g in ps.groupby(["rho", "p_app"]):
        base = g[g.policy == "FCFS"]
        if base.empty:
            continue
        b_app = _wmean(base, "meanT_app", "n_app")
        b_dine = _wmean(base, "meanT_dine", "n_dine")
        for pol, gp in g.groupby("policy"):
            n_app, n_dine, n_rej = (float(gp.n_app.sum()), float(gp.n_dine.sum()),
                                    float(gp.n_rejected_app.sum()))
            t_app, t_dine = _wmean(gp, "meanT_app", "n_app"), _wmean(gp, "meanT_dine", "n_dine")
            t_all = ((gp.meanT_app * gp.n_app).sum() + (gp.meanT_dine * gp.n_dine).sum()) \
                    / max(n_app + n_dine, 1)
            ops_rows.append(dict(
                rho=rho, p_app=p_app, policy=pol, T_app=t_app, T_dine=t_dine,
                T_overall=t_all, dT_app=t_app - b_app, dT_dine=t_dine - b_dine,
                reject_rate=n_rej / max(n_app + n_rej, 1)))
    ops = pd.DataFrame(ops_rows)
    ops.to_csv(out / "ops_deltas.csv", index=False)

    med = (deltas[deltas.scope == "L_app"]
           .groupby(["rho", "p_app", "policy"])["dL"].median().reset_index())
    best = (med.sort_values("dL").groupby(["rho", "p_app"]).head(1)
            .rename(columns={"dL": "median_dL_app"}))
    best = best.merge(ops[["rho", "p_app", "policy", "T_app", "T_dine",
                           "dT_app", "dT_dine", "reject_rate"]],
                      on=["rho", "p_app", "policy"], how="left")
    best.to_csv(out / "best_policy.csv", index=False)

    r = rank.dropna(axis=1, how="all")
    if not r.empty:
        fig, ax = plt.subplots(figsize=(0.55 * r.shape[1] + 2.6, 0.35 * r.shape[0] + 1.6))
        _heat(fig, ax, r, "median ΔL_app by policy × method (vs FCFS)")
        fig.tight_layout(); fig.savefig(figs / "figP1_dL_ranking.png", dpi=150)

    for metric, name in (("dT_app", "figP2_dT_app.png"),
                         ("dT_dine", "figP3_dT_dine.png")):
        piv = ops.pivot_table(index="policy", columns=["rho", "p_app"], values=metric)
        if piv.empty or piv.dropna(how="all").empty:
            continue
        fig, ax = plt.subplots(figsize=(0.8 * piv.shape[1] + 2.4, 0.35 * piv.shape[0] + 1.4))
        _heat(fig, ax, piv, f"{metric} vs FCFS  (min, mean sojourn)")
        fig.tight_layout(); fig.savefig(figs / name, dpi=150)

    print("policy dL vs FCFS: median dL_app across regimes")
    print(rank.median(axis=1).round(2).to_string())
    print("best policy per regime (lowest median dL_app):")
    print(best.to_string(index=False))
    return out, figs


def main():
    did = []

    ps = pd.read_csv(RES / "path_stats.csv")
    schema_guard(ps, RES)
    n_envs = int(ps.env.max()) + 1
    n_paths = int(ps.path.max()) + 1
    tr_ps = ps[ps.path < N_TRAIN]
    mu_pool = float((tr_ps.mu_hat * tr_ps.svc_n).sum() / tr_ps.svc_n.sum())

    # ---------- validation tables + best_params deep-merge ----------
    for fam in ("cv_table_pooled", "cv_table_env", "reg_paths_pooled",
                "reg_paths_env", "overfit_pooled", "overfit_env",
                "learning_curves"):
        vfs = sorted((RES / "validation").glob(f"{fam}.*.csv"))
        if vfs:
            v = pd.concat((pd.read_csv(f) for f in vfs), ignore_index=True).drop_duplicates()
            v.to_csv(RES / "validation" / f"{fam}.csv", index=False)
            did.append(f"validation/{fam}.csv: {len(v)} rows from {len(vfs)} fragments")

    bp_pooled, jfrags_p = _deep_merge_flat("validation/best_params_pooled.*.json")
    bp_pooled_path = RES / "validation" / "best_params_pooled.json"
    if jfrags_p:
        bp_pooled_path.write_text(json.dumps(bp_pooled, indent=2))
        did.append(f"validation/best_params_pooled.json: {len(bp_pooled)} methods "
                   f"from {len(jfrags_p)} fragments")
    elif bp_pooled_path.exists():
        bp_pooled = json.loads(bp_pooled_path.read_text())

    bp_env, jfrags_e = _deep_merge_env("validation/best_params_env.*.json")
    bp_env_path = RES / "validation" / "best_params_env.json"
    if jfrags_e:
        bp_env_path.write_text(json.dumps(bp_env, indent=2))
        did.append(f"validation/best_params_env.json: {len(bp_env)} envs "
                   f"from {len(jfrags_e)} fragments")
    elif bp_env_path.exists():
        bp_env = json.loads(bp_env_path.read_text())

    # ---------- pooled records (Track A) ----------
    pl, pl_frags = _concat("pooled_losses.csv", "pooled_losses.*.csv",
                           ["env", "method"], POOLED_COLS)
    if pl is not None:
        # stage-3 computation site #1: closed-form pooled-scope heuristic
        # losses (no training, so no Track A process exists for heuristics)
        df = pd.read_parquet(RES / "paths.parquet",
                             columns=["T", "env", "path", "n_open_app",
                                      "les", "hol", "rcs"])
        pl_all = pd.concat([pl, pd.DataFrame(_heuristic_pooled_losses(
            df, mu_pool, N_TRAIN, N_VAL))], ignore_index=True) \
            .drop_duplicates(subset=["env", "method"], keep="last")
        pl_all.to_csv(RES / "pooled_losses.csv", index=False)
        did.append(f"pooled_losses.csv: {len(pl_all)} rows ({len(pl_frags)} "
                   "Track A fragments + closed-form heuristic rows)")

    # ---------- experiment records (Track B) ----------
    long, frags = _concat("gaps_full.csv", "gaps_full.*.csv", ["env", "method"],
                          GAPS_COLS)
    if long is not None:
        if pl is None:
            raise SystemExit("pooled_losses.csv missing (no canonical file and "
                             "no pooled_losses.*.csv fragments) — run Track A "
                             "(--pooled-only) so L_pooled/envgap can be computed")

        # stage-3 site #2: join L_pooled, then every gap, each exactly once
        pm = {(int(r.env), str(r.method)): float(r.L_pooled)
              for r in pl_all.itertuples()}
        long["L_pooled"] = [pm.get((int(r.env), str(r.method)), np.nan)
                            for r in long.itertuples()]
        long["visibility"] = long["L_app"] - long["L_full"]
        both = long["L_pooled"].notna() & long["L_app"].notna()
        long.loc[both, "envgap"] = long.loc[both, "L_pooled"] - long.loc[both, "L_app"]
        hist = long.loc[long.method == "HistoryMean"].set_index("env")["L_app"]
        long["model"] = long["L_app"] - long["env"].map(hist)

        # gate 1: full (env x method) coverage across records — against the
        # DESIGN roster, not this process's installed packages
        methods_expected = list(HEURISTICS) + list(FITTED_ALL)
        missing = [(e, m) for e in range(n_envs) for m in methods_expected
                   if not ((long.env == e) & (long.method == m)).any()]
        if missing:
            raise SystemExit(
                f"coverage gate FAILED: {len(missing)} (env, method) cells "
                f"missing, e.g. {missing[:10]} — the affected runner's fragment "
                "is incomplete (forgotten --with extra or wrong --envs block)")
        # gate 2: pooled coverage for every pooled-capable method
        pl_cells = {(int(r.env), str(r.method)) for r in pl_all.itertuples()}
        pl_missing = [(e, m) for e in range(n_envs) for m in POOLED_NEEDS
                      if (e, m) not in pl_cells]
        if pl_missing:
            raise SystemExit(
                f"pooled coverage gate FAILED: {len(pl_missing)} (env, method) "
                f"cells missing from pooled_losses, e.g. {pl_missing[:10]} — "
                "the owning runner's pooled fragment is missing or stale")
        # gate 5: CV best_params coverage for every tunable method (pooled + per-env)
        require_pooled_params(FITTED_ALL, bp_pooled or None)
        require_env_params(range(n_envs), FITTED_ALL, bp_env or None)

        long.to_csv(RES / "gaps_full.csv", index=False)
        rank = long.pivot_table(index=["env", "rho", "p_app", "policy"],
                                columns="method", values="L_app")
        rank.to_csv(RES / "method_ranking.csv")
        summary = build_summary(long, mu_pool, n_envs, n_paths, N_TRAIN, N_VAL)
        (RES / "summary_full.json").write_text(json.dumps(summary, indent=2))
        did.append(f"gaps_full.csv: {len(long)} records, {len(methods_expected)} "
                   f"methods, {long.env.nunique()} envs; visibility/model/envgap/"
                   f"policy dL computed (mu_hat_pooled {mu_pool:.3f})")

        print("\n--- sanity ---")
        print(f"mu_hat pooled: {mu_pool:.3f} (true 1.0)")
        best = long[long.method.isin(FITTED_ALL)].groupby("method")["L_app"].median()
        print("median test MSE by fitted class:\n", best.round(2).to_string())
        print("median model gap by method:\n", summary["model_median_by_method"])
        print("env gap mean/median/pos by method:")
        for m in FITTED_ALL:
            if m in POOLED_SKIP:
                print(f"  {m:12s} pooled scope skipped (scenario-only)")
                continue
            tot = int(long[long.method == m]["envgap"].notna().sum())
            print(f"  {m:12s} mean {summary['env_mean_by_method'][m]:8.1f}  "
                  f"median {summary['env_median_by_method'][m]:7.1f}  "
                  f"pos {summary['env_pos_count'][m]}/{tot}")

        # stage-3 site #3: the 4th gap + operational pairing + best policy
        pe_out, pe_figs = _policy_eval(long, ps, mu_pool)
        did.append(f"policy_eval/: deltas_long, policy_ranking, ops_deltas, "
                   f"best_policy + figs -> {pe_out}, {pe_figs}")

    if not did:
        raise SystemExit(f"no pooled_losses.*.csv or gaps_full.*.csv records "
                         f"in {RES}")
    for d in did:
        print(f"-> {RES}/{d}")


if __name__ == "__main__":
    main()
