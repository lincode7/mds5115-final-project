"""Merge per-runner gaps fragments into the canonical results files.

The compute-split runs (WORK_SPLIT.md) produce gaps_full.<tag>.csv /
method_ranking.<tag>.csv / summary_full.<tag>.json per method group.  This
tool assembles the canonical gaps_full.csv / method_ranking.csv /
summary_full.json that analyze_policy.py and the report pipeline consume.
Heuristic-method rows (HistoryMean/QLEN/LES/HOL/RCS) are present in every
fragment by design — duplicates are dropped on (env, method), last wins.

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
    frags = sorted(RES.glob("gaps_full.*.csv"))
    if not frags:
        raise SystemExit(f"no gaps_full.*.csv fragments in {RES}")
    print(f"merging {len(frags)} fragments: {[f.name for f in frags]}")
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
    n_env = long.env.nunique()
    print(f"-> {RES}/gaps_full.csv: {len(long)} rows, {len(methods)} methods, "
          f"{n_env} envs\n   methods: {methods}")
    missing = [e for e in long.env.unique()
               for m in methods
               if not ((long.env == e) & (long.method == m)).any()]
    if missing:
        print(f"WARNING: envs missing some methods (fragment coverage gap): "
              f"{sorted(set(missing))}")


if __name__ == "__main__":
    main()
