"""Stage 1 (实验环境准备): simulate the experiment grid, write loss-record inputs.

One entry point, three scale presets (--scale):
  full   (default) 72 env (8 policies x 9 regimes) x 30 paths, warm-up 10k,
                   1k app labels -> results_full/   (the report pipeline)
  pilot            same grid x 12 paths, same warm-up/labels -> results/
                   (reduced scale backing the shipped deck's initial-results
                   page; analyzed by analyze.py with its 8/2/2 split)
  smoke            1 regime x 8 policies x 4 paths, warm-up 2k, 200 labels
                   -> results_smoke/   (end-to-end pipeline check, seconds,
                   never a source of report numbers)

Writes <out>/paths.parquet (one row per labeled app order with its A_i feature
snapshot) and <out>/path_stats.csv (per-path sojourn checks + schema marker).
Seed convention: 10_000 * env_index + path_index — every scale/grid is
bit-identical across machines.
"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from sim import SCHEMA, simulate_path, policy_label, FEATURES

RHO = (0.50, 0.90, 0.95)
P_APP = (0.10, 0.50, 0.90)
POLICIES = [(None, 0), ("app", 7), ("app", 3), ("dine", 7), ("dine", 3),
            ("prop", 0), ("thresh", 5), ("dine_protect", 3)]

SCALES = {
    "full":  dict(n_paths=30, n_warmup=10_000, n_labels=1_000, out="results_full"),
    "pilot": dict(n_paths=12, n_warmup=10_000, n_labels=1_000, out="results"),
    "smoke": dict(rho=(0.90,), p_app=(0.50,), n_paths=4,
                  n_warmup=2_000, n_labels=200, out="results_smoke"),
}

_ARGS = sys.argv[1:]


def _arg_str(flag, default):
    return _ARGS[_ARGS.index(flag) + 1] if flag in _ARGS else default


SCALE = _arg_str("--scale", "full")
if SCALE not in SCALES:
    raise SystemExit(f"unknown --scale {SCALE!r} (choose from {sorted(SCALES)})")
PRESET = SCALES[SCALE]
RHO = PRESET.get("rho", RHO)
P_APP = PRESET.get("p_app", P_APP)
N_PATHS = PRESET["n_paths"]
N_WARMUP, N_LABELS = PRESET["n_warmup"], PRESET["n_labels"]
OUT = Path(__file__).parent / PRESET["out"]
OUT.mkdir(exist_ok=True)
N_ENVS = len(RHO) * len(P_APP) * len(POLICIES)


def env_specs():
    return [dict(rho=rho, p_app=p, c=c, s=s, policy=policy_label(c, s))
            for rho in RHO for p in P_APP for c, s in POLICIES]


def run_one(args):
    ei, spec, j = args
    seed = 10_000 * ei + j
    X, y, st = simulate_path(spec["rho"], spec["p_app"], spec["c"], spec["s"],
                             seed=seed, n_warmup=N_WARMUP, n_app_labels=N_LABELS)
    return ei, j, X, y, st


def main():
    specs = env_specs()
    jobs = [(ei, spec, j) for ei, spec in enumerate(specs) for j in range(N_PATHS)]
    t0 = time.perf_counter()
    feat_rows, path_stats = [], []
    workers = min(16, __import__("os").cpu_count() or 4)
    interval = max(1, len(jobs) // 4)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (ei, j, X, y, st) in enumerate(ex.map(run_one, jobs, chunksize=6)):
            spec = specs[ei]
            df = pd.DataFrame(X, columns=FEATURES)
            df.insert(0, "T", y)
            df.insert(0, "path", j)
            df.insert(0, "policy", spec["policy"])
            df.insert(0, "p_app", spec["p_app"])
            df.insert(0, "rho", spec["rho"])
            df.insert(0, "env", ei)
            feat_rows.append(df)
            ps_row = dict(schema=SCHEMA, env=ei, path=j,
                          **{k2: spec[k2] for k2 in ("rho", "p_app", "policy")},
                          theory_mean=st["theory_mean"],
                          mu_hat=st["mu_hat"], svc_n=st["svc_n"],
                          n_rejected_app=st["n_rejected_app"])
            for ch in ("app", "dine"):
                ps_row[f"n_{ch}"] = st[ch]["n"]
                ps_row[f"meanT_{ch}"] = st[ch]["mean"]
                ps_row[f"p95T_{ch}"] = st[ch]["p95"]
            path_stats.append(ps_row)
            if (k + 1) % interval == 0:
                print(f"  {k+1}/{len(jobs)} paths ({time.perf_counter()-t0:.0f}s)", flush=True)
    pd.concat(feat_rows, ignore_index=True).to_parquet(OUT / "paths.parquet", index=False)
    pd.DataFrame(path_stats).to_csv(OUT / "path_stats.csv", index=False)

    # ---- conservation check: pooled FCFS overall mean vs M/M/1 theory ----
    ps = pd.DataFrame(path_stats)
    for rho in RHO:
        f = ps[(ps.rho == rho) & (ps.policy == "FCFS")]
        tot = (f.n_app * f.meanT_app + f.n_dine * f.meanT_dine) / (f.n_app + f.n_dine)
        m, th = tot.mean(), f.theory_mean.iloc[0]
        flag = "OK" if abs(m - th) / th < 0.15 else "CHECK"
        print(f"FCFS rho={rho}: overall mean T = {m:.2f} vs theory {th:.2f}  [{flag}]")
    print(f"mu_hat mean over paths: {ps.mu_hat.mean():.3f} (true 1.0)")
    print(f"done in {time.perf_counter()-t0:.0f}s -> {OUT}/paths.parquet")


if __name__ == "__main__":
    main()
