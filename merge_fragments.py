"""Merge per-runner fragments into the canonical results files (two tracks).

Track fragments (docs/WORK_SPLIT.md):
  pooled_losses.<tag>.csv            Track A: pooled scope, split by method
  gaps_full.<tag>.csv                Track B: scenario scope, split by env block
  validation/<fam>.<tag>.csv         per-runner validation tables
  validation/best_params_{pooled,env}.<tag>.json
Canonical files already present (a full-run byproduct or the gaps_full.qlen.csv
chain from add_qlen_fullstate.py) act as the LOWEST-precedence base, so
re-merges and qlen overrides stay correct; fragments override on (env, method),
with the qlen fragment sorting last so its full-state QLEN rows win.

Hard gates — this tool is the single place cross-track consistency is enforced:
  1. gaps coverage: every (env x method) cell must exist across all fragments,
     else abort with a non-zero exit (a runner missing a method — e.g. a
     forgotten --with lightgbm — can no longer poison the canonical file).
  2. pooled coverage: pooled_losses must cover every env x pooled-capable
     fitted method; Track B's NaN L_pooled cells get filled and envgap is
     recomputed HERE (one computation path: L_pooled - L_app).
  3. summary_full.json is recomputed from the merged table via
     analyze_full.build_summary — never assembled from per-fragment stats.
  4. best_params files are deep-merged per method (pooled) / per env+method
     (env); conflicting values for the same cell abort the merge.

Usage: python merge_fragments.py [results_dir] [--n-train N] [--n-val N]
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze_full import (FITTED_ALL, HEURISTICS, N_TRAIN, N_VAL, POOLED_SKIP, RES,
                          build_summary, schema_guard)


def _concat(base_name, pattern, keys, keep_base_only_for_qlen=False):
    """Assemble from tagged fragments (qlen sorts last so full-state QLEN rows
    win). Canonical base is included ONLY when no non-qlen fragments exist
    (single-machine full run + standalone gaps_full.qlen.csv) — so a stale
    canonical file can never mask a missing runner fragment."""
    frags = sorted(RES.glob(pattern),
                   key=lambda f: (0 if "qlen" not in f.name else 1, f.name))
    has_runner_frags = any("qlen" not in f.name for f in frags) \
        if keep_base_only_for_qlen else bool(frags)
    frames = []
    base = RES / base_name
    if base.exists() and not has_runner_frags:
        frames.append(pd.read_csv(base))
    frames += [pd.read_csv(f) for f in frags]
    if not frames:
        return None, []
    out = pd.concat(frames, ignore_index=True)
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


def main():
    did = []

    # ---------- Track A: pooled fragments -> pooled_losses.csv ----------
    pl, pl_frags = _concat("pooled_losses.csv", "pooled_losses.*.csv",
                           ["env", "method"])
    if pl is not None:
        pl.to_csv(RES / "pooled_losses.csv", index=False)
        did.append(f"pooled_losses.csv: {len(pl)} rows from {len(pl_frags)} fragments")

    # ---------- Track B: gaps fragments -> join + envgap + canonical files ----------
    long, frags = _concat("gaps_full.csv", "gaps_full.*.csv", ["env", "method"],
                          keep_base_only_for_qlen=True)
    if long is not None:
        ps = pd.read_csv(RES / "path_stats.csv")
        schema_guard(ps, RES)
        n_envs = int(ps.env.max()) + 1
        n_paths = int(ps.path.max()) + 1
        tr_ps = ps[ps.path < N_TRAIN]
        mu_pool = float((tr_ps.mu_hat * tr_ps.svc_n).sum() / tr_ps.svc_n.sum())

        # join Track A into Track B's fitted rows, then recompute envgap —
        # the ONE place cross-track quantities are computed
        if pl is None:
            raise SystemExit("pooled_losses.csv missing (no canonical file and "
                             "no pooled_losses.*.csv fragments) — run Track A "
                             "(--pooled-only) so envgap can be computed")
        pm = {(int(r.env), str(r.method)): float(r.L_pooled)
              for r in pl.itertuples()}
        na = long["L_pooled"].isna()
        if na.any():
            long.loc[na, "L_pooled"] = [
                pm.get((int(r.env), str(r.method)), np.nan)
                for r in long.loc[na].itertuples()]
        both = long["L_pooled"].notna() & long["L_app"].notna()
        long.loc[both, "envgap"] = long.loc[both, "L_pooled"] - long.loc[both, "L_app"]

        # gate 1: full (env x method) coverage across fragments — against the
        # DESIGN roster, not this process's installed packages
        methods_expected = list(HEURISTICS) + list(FITTED_ALL)
        envs = sorted(long.env.unique())
        missing = [(e, m) for e in range(n_envs) for m in methods_expected
                   if not ((long.env == e) & (long.method == m)).any()]
        if missing:
            raise SystemExit(
                f"coverage gate FAILED: {len(missing)} (env, method) cells "
                f"missing, e.g. {missing[:10]} — the affected runner's fragment "
                "is incomplete (forgotten --with extra or wrong --envs block)")
        # gate 2: pooled coverage for every pooled-capable fitted method
        pl_cells = {(int(r.env), str(r.method)) for r in pl.itertuples()}
        pl_missing = [(e, m) for e in range(n_envs) for m in FITTED_ALL
                      if m not in POOLED_SKIP and (e, m) not in pl_cells]
        if pl_missing:
            raise SystemExit(
                f"pooled coverage gate FAILED: {len(pl_missing)} (env, method) "
                f"cells missing from pooled_losses, e.g. {pl_missing[:10]} — "
                "the owning runner's pooled fragment is missing or stale")

        long.to_csv(RES / "gaps_full.csv", index=False)
        rank = long.pivot_table(index=["env", "rho", "p_app", "policy"],
                                columns="method", values="L_app")
        rank.to_csv(RES / "method_ranking.csv")
        summary = build_summary(long, mu_pool, n_envs, n_paths, N_TRAIN, N_VAL)
        (RES / "summary_full.json").write_text(json.dumps(summary, indent=2))
        did.append(f"gaps_full.csv: {len(long)} rows, {len(methods_expected)} "
                   f"methods, {long.env.nunique()} envs; summary recomputed "
                   f"(mu_hat_pooled {mu_pool:.3f})")

    # ---------- validation tables + best_params deep-merge ----------
    for fam in ("cv_table_pooled", "cv_table_env", "reg_paths_pooled",
                "reg_paths_env", "overfit_pooled", "overfit_env",
                "learning_curves"):
        vfs = sorted((RES / "validation").glob(f"{fam}.*.csv"))
        if vfs:
            v = pd.concat((pd.read_csv(f) for f in vfs), ignore_index=True).drop_duplicates()
            v.to_csv(RES / "validation" / f"{fam}.csv", index=False)
            did.append(f"validation/{fam}.csv: {len(v)} rows from {len(vfs)} fragments")

    merged, jfrags = _deep_merge_flat("validation/best_params_pooled.*.json")
    if jfrags:
        (RES / "validation" / "best_params_pooled.json").write_text(
            json.dumps(merged, indent=2))
        did.append(f"validation/best_params_pooled.json: {len(merged)} methods "
                   f"from {len(jfrags)} fragments")
    merged, jfrags = _deep_merge_env("validation/best_params_env.*.json")
    if jfrags:
        (RES / "validation" / "best_params_env.json").write_text(
            json.dumps(merged, indent=2))
        did.append(f"validation/best_params_env.json: {len(merged)} envs "
                   f"from {len(jfrags)} fragments")

    if not did:
        raise SystemExit(f"no pooled_losses.*.csv or gaps_full.*.csv fragments "
                         f"in {RES}")
    for d in did:
        print(f"-> {RES}/{d}")


if __name__ == "__main__":
    main()
