"""Merge per-runner fragments into the canonical results files.

The compute-split runs (WORK_SPLIT.md) produce two fragment families:
  pooled_losses.<tag>.csv   pooled stage, split by method  (phase A)
  gaps_full.<tag>.csv       scenario stage, split by env   (phase B)
This tool merges each family into its canonical file (pooled_losses.csv;
gaps_full.csv + method_ranking.csv + summary_full.json) and can run after
either phase alone.  Heuristic-method rows appear in every gaps fragment by
design — duplicates are dropped on (env, method), last wins.

Usage: python merge_fragments.py [results_dir]   (default results_full)
"""
import json, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results_full"
PER_METHOD_KEYS = ("visibility_median_by_method", "model_median_by_method",
                   "model_neg_count", "env_mean_by_method",
                   "env_median_by_method", "env_pos_count",
                   "L_app_median_by_method")


def main():
    did = []

    pfrags = sorted(RES.glob("pooled_losses.*.csv"))
    if pfrags:
        pl = pd.concat((pd.read_csv(f) for f in pfrags), ignore_index=True)
        pl = pl.drop_duplicates(subset=["env", "method"], keep="last")
        pl.to_csv(RES / "pooled_losses.csv", index=False)
        did.append(f"pooled_losses.csv: {len(pl)} rows from {len(pfrags)} fragments")

    frags = sorted(RES.glob("gaps_full.*.csv"),
                   key=lambda f: (0 if "qlen" not in f.name else 1, f.name))
    if frags:
        # qlen fragments concat last so their QLEN rows win the keep="last" dedupe
        long = pd.concat((pd.read_csv(f) for f in frags), ignore_index=True)
        before = len(long)
        long = long.drop_duplicates(subset=["env", "method"], keep="last")
        if len(long) < before:
            print(f"dropped {before - len(long)} duplicate heuristic rows")
        long.to_csv(RES / "gaps_full.csv", index=False)
        rank = long.pivot_table(index=["env", "rho", "p_app", "policy"],
                                columns="method", values="L_app")
        rank.to_csv(RES / "method_ranking.csv")

        summaries = [json.loads(f.read_text())
                     for f in sorted(RES.glob("summary_full.*.json"))]
        merged = {}
        if summaries:
            merged = {k: v for k, v in summaries[0].items() if k not in PER_METHOD_KEYS}
            for key in PER_METHOD_KEYS:
                merged[key] = {}
                for s in summaries:
                    merged[key].update(s.get(key, {}))
        (RES / "summary_full.json").write_text(json.dumps(merged, indent=2))

        methods = sorted(long.method.unique())
        did.append(f"gaps_full.csv: {len(long)} rows, {len(methods)} methods, "
                   f"{long.env.nunique()} envs")
        missing = sorted({e for e in long.env.unique() for m in methods
                          if not ((long.env == e) & (long.method == m)).any()})
        if missing:
            print(f"WARNING: envs missing some methods (coverage gap): {missing}")
        # env/method coverage vs the pooled stage (skip scenario-only kNN)
        if (RES / "pooled_losses.csv").exists():
            pl = pd.read_csv(RES / "pooled_losses.csv")
            pl_envs, gap_envs = set(pl.env.unique()), set(long.env.unique())
            if gap_envs - pl_envs:
                print(f"WARNING: gap envs {sorted(gap_envs - pl_envs)} "
                      "have no pooled_losses rows (stale pooled file?)")

    # validation fragment families (per-runner method groups)
    for fam in ("reg_paths", "cv_table", "overfit", "learning_curves"):
        vfs = sorted(RES.glob(f"validation/{fam}.*.csv"))
        if vfs:
            v = pd.concat((pd.read_csv(f) for f in vfs), ignore_index=True)
            v = v.drop_duplicates()
            v.to_csv(RES / "validation" / f"{fam}.csv", index=False)
            did.append(f"validation/{fam}.csv: {len(v)} rows from {len(vfs)} fragments")
    jfrags = sorted(RES.glob("validation/best_params.*.json"))
    if jfrags:
        merged_bp = {}
        for f in jfrags:
            merged_bp.update(json.loads(f.read_text()))
        (RES / "validation" / "best_params.json").write_text(
            json.dumps(merged_bp, indent=2))
        did.append(f"validation/best_params.json: {len(merged_bp)} methods")

    if not did:
        raise SystemExit(f"no pooled_losses.*.csv or gaps_full.*.csv fragments in {RES}")
    for d in did:
        print(f"-> {RES}/{d}")


if __name__ == "__main__":
    main()
