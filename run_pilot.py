"""Run the pilot grid: 72 environments (8 policies x 9 regimes) x 12 paths,
reduced from the final design (30 paths).  Writes results/paths.parquet (one
row per labeled app order with its A_i feature snapshot) and
results/path_stats.csv (per-path sojourn checks).

Pilot scale: warm-up 10,000 orders, 1,000 app labels per path (final-design
label/warm-up scale), 12 paths per environment (final: 30).
--smoke: 1 regime x 8 policies x 4 paths, warm-up 2k, 200 labels -> results_smoke/
"""
import sys, time, csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from sim import SCHEMA, simulate_path, policy_label, FEATURES

RHO = (0.50, 0.90, 0.95)
P_APP = (0.10, 0.50, 0.90)
POLICIES = [(None, 0), ("app", 7), ("app", 3), ("dine", 7), ("dine", 3),
            ("prop", 0), ("thresh", 5), ("dine_protect", 3)]
N_PATHS = 12
N_WARMUP, N_LABELS = 10_000, 1_000

OUT = Path(__file__).parent / "results"
if "--smoke" in sys.argv:
    RHO, P_APP, N_PATHS = (0.90,), (0.50,), 4
    N_WARMUP, N_LABELS = 2_000, 200
    OUT = Path(__file__).parent / "results_smoke"
OUT.mkdir(exist_ok=True)


def env_specs():
    out = []
    for rho in RHO:
        for p in P_APP:
            for c, s in POLICIES:
                out.append(dict(rho=rho, p_app=p, c=c, s=s,
                                policy=policy_label(c, s)))
    return out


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
    n_workers = min(12, __import__("os").cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for k, (ei, j, X, y, st) in enumerate(ex.map(run_one, jobs, chunksize=4)):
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
            if (k + 1) % 60 == 0:
                print(f"  {k+1}/{len(jobs)} paths  ({time.perf_counter()-t0:.0f}s)", flush=True)
    pd.concat(feat_rows, ignore_index=True).to_parquet(OUT / "paths.parquet", index=False)
    pd.DataFrame(path_stats).to_csv(OUT / "path_stats.csv", index=False)

    # ---- conservation check: pooled FCFS overall mean vs M/M/1 theory ----
    ps = pd.DataFrame(path_stats)
    ok = True
    for rho in RHO:
        f = ps[(ps.rho == rho) & (ps.policy == "FCFS")]
        tot = (f.n_app * f.meanT_app + f.n_dine * f.meanT_dine) / (f.n_app + f.n_dine)
        m, th = tot.mean(), f.theory_mean.iloc[0]
        flag = "OK" if abs(m - th) / th < 0.15 else "CHECK"
        ok &= flag == "OK"
        print(f"FCFS rho={rho}: overall mean T = {m:.2f} vs theory {th:.2f}  [{flag}]")
    print(f"done in {time.perf_counter()-t0:.0f}s -> {OUT}/paths.parquet")
    return ok


if __name__ == "__main__":
    main()
