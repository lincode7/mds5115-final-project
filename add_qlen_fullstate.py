"""QLEN full-state counterpart: T_hat = (N_all + 1) / mu_hat_e, N_all = all-channel
open orders at A_i (the paper's queueing-theory benchmark).  Writes L_full and
visibility for QLEN rows into gaps_full.csv."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path("D:/12920/LGU/MDS 5115/pilot")
RES = HERE / "results_full"
N_TRAIN, N_VAL = 20, 5

df = pd.read_parquet(RES / "paths.parquet",
                     columns=["T", "env", "path", "n_open_all", "n_open_app", "les", "hol", "rcs"])
ps = pd.read_csv(RES / "path_stats.csv")
y = df["T"].to_numpy()
env_of = df["env"].to_numpy()
path_of = df["path"].to_numpy()
tr_all = path_of < N_TRAIN

mu_ps = ps[ps.path < N_TRAIN]
mu_e = {e: float((mu_ps[mu_ps.env == e].mu_hat * mu_ps[mu_ps.env == e].svc_n).sum()
                 / mu_ps[mu_ps.env == e].svc_n.sum()) for e in range(45)}
mu_e_arr = np.array([mu_e[e] for e in env_of])

pred_app = (df.n_open_app.to_numpy() + 1.0) / mu_e_arr      # visible QLEN (as before)
pred_full = (df.n_open_all.to_numpy() + 1.0) / mu_e_arr     # full-state QLEN

te_all = path_of >= N_TRAIN + N_VAL
g = pd.read_csv(RES / "gaps_full.csv")
mask = g.method == "QLEN"
for e in range(45):
    te = te_all & (env_of == e)
    la = float(np.mean((pred_app[te] - y[te]) ** 2))
    lf = float(np.mean((pred_full[te] - y[te]) ** 2))
    sel = mask & (g.env == e)
    g.loc[sel, ["L_app", "L_full", "visibility"]] = [la, lf, la - lf]
g.to_csv(RES / "gaps_full.csv", index=False)
q = g[g.method == "QLEN"]
print("QLEN visibility gap: mean by rho =", q.groupby("rho").visibility.mean().round(1).to_dict())
print("QLEN median L_app vs L_full:", round(q.L_app.median(), 1), "vs", round(q.L_full.median(), 1))
