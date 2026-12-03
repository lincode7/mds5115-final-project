"""QLEN full-state counterpart fragment: T_hat = (N_all + 1) / mu_hat_e, N_all =
all-channel open orders at A_i (the paper's queueing-theory benchmark, uses the
full-state feature).  Writes gaps_full.qlen.csv — a fragment whose QLEN rows
carry L_app / L_full / visibility; merge_fragments.py lets the qlen fragment
override the scope-free QLEN rows emitted by analyze_full (its name sorts last).
The rows are complete (L_histmean from the env's train paths, and the
closed-form pooled scope L_pooled + envgap computed inline), so the merged
table keeps every column populated for QLEN.

Usage: python add_qlen_fullstate.py [results_dir] [--n-train N] [--n-val N]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from sim import SCHEMA

HERE = Path(__file__).parent
_ARGS = sys.argv[1:]
RES = Path(_ARGS[0]) if _ARGS and not _ARGS[0].startswith("--") else HERE / "results_full"


def _arg(flag, default):
    return int(_ARGS[_ARGS.index(flag) + 1]) if flag in _ARGS else default


N_TRAIN = _arg("--n-train", 20)
N_VAL = _arg("--n-val", 5)


def main():
    df = pd.read_parquet(RES / "paths.parquet",
                         columns=["T", "env", "path", "rho", "p_app", "policy",
                                  "n_open_all", "n_open_app"])
    ps = pd.read_csv(RES / "path_stats.csv")
    _found = set(ps["schema"].unique()) if "schema" in ps.columns else set()
    if _found != {SCHEMA}:
        raise SystemExit(f"{RES} predates schema {SCHEMA!r} (found "
                         f"{sorted(_found) or 'no marker'}) — regenerate with run_full.py")
    y = df["T"].to_numpy()
    env_of = df["env"].to_numpy()
    path_of = df["path"].to_numpy()
    tr_all = path_of < N_TRAIN
    te_all = path_of >= N_TRAIN + N_VAL
    n_envs = int(df["env"].max()) + 1

    mu_ps = ps[ps.path < N_TRAIN]
    mu_e = {e: float((mu_ps[mu_ps.env == e].mu_hat * mu_ps[mu_ps.env == e].svc_n).sum()
                     / mu_ps[mu_ps.env == e].svc_n.sum()) for e in range(n_envs)}
    mu_pool = float((mu_ps.mu_hat * mu_ps.svc_n).sum() / mu_ps.svc_n.sum())

    n_open_app = df.n_open_app.to_numpy()
    pred_app = (n_open_app + 1.0) / np.array([mu_e[e] for e in env_of])  # visible QLEN
    pred_full = (df.n_open_all.to_numpy() + 1.0) / np.array([mu_e[e] for e in env_of])
    pred_pool = (n_open_app + 1.0) / mu_pool                             # pooled scope

    rows = []
    for e in range(n_envs):
        te = te_all & (env_of == e)
        meta = df[te].iloc[0]
        tr = tr_all & (env_of == e)
        la = float(np.mean((pred_app[te] - y[te]) ** 2))
        lf = float(np.mean((pred_full[te] - y[te]) ** 2))
        lp = float(np.mean((pred_pool[te] - y[te]) ** 2))
        hist = float(np.mean((y[tr].mean() - y[te]) ** 2))
        rows.append(dict(env=e, rho=meta.rho, p_app=meta.p_app, policy=meta.policy,
                         method="QLEN", L_app=la, L_full=lf, L_pooled=lp,
                         L_histmean=hist, visibility=la - lf,
                         model=la - hist, envgap=lp - la))
    q = pd.DataFrame(rows)
    out = RES / ("gaps_full.qlen.csv" if "--tag" not in _ARGS
                 else f"gaps_full.{_ARGS[_ARGS.index('--tag') + 1]}.csv")
    q.to_csv(out, index=False)
    print("QLEN visibility gap: mean by rho =",
          q.groupby("rho").visibility.mean().round(1).to_dict())
    print("QLEN median L_app vs L_full:",
          round(q.L_app.median(), 1), "vs", round(q.L_full.median(), 1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
