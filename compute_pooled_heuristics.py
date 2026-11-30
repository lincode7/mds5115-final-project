"""Add pooled-scope test MSE for the five heuristics to results_full/gaps_full.csv
(closed-form predictions; pooled scope = pooled train mean / pooled mu_hat)."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RES = HERE / "results_full"
N_TRAIN, N_VAL = 20, 5

df = pd.read_parquet(RES / "paths.parquet",
                     columns=["T", "env", "path", "n_open_app", "les", "hol", "rcs"])
ps = pd.read_csv(RES / "path_stats.csv")
y = df["T"].to_numpy()
env_of = df["env"].to_numpy()
path_of = df["path"].to_numpy()
tr_all = path_of < N_TRAIN

mu_ps = ps[ps.path < N_TRAIN]
mu_e = {e: float((mu_ps[mu_ps.env == e].mu_hat * mu_ps[mu_ps.env == e].svc_n).sum()
                 / mu_ps[mu_ps.env == e].svc_n.sum()) for e in range(45)}
mu_pool = float((mu_ps.mu_hat * mu_ps.svc_n).sum() / mu_ps.svc_n.sum())

hm_scen = np.zeros(len(df)); hm_pool_arr = np.zeros(len(df))
mu_e_arr = np.array([mu_e[e] for e in env_of])
for e in range(45):
    m = env_of == e
    hm_scen[m] = y[m & tr_all].mean()
hm_pool_arr[:] = y[tr_all].mean()

scen = {"HistoryMean": hm_scen,
        "QLEN": (df.n_open_app.to_numpy() + 1.0) / mu_e_arr,
        "LES": df.les.to_numpy() + (1.0 / mu_e_arr - 1.0),
        "HOL": df.hol.to_numpy() + (1.0 / mu_e_arr - 1.0),
        "RCS": df.rcs.to_numpy()}
pool = {"HistoryMean": hm_pool_arr,
        "QLEN": (df.n_open_app.to_numpy() + 1.0) / mu_pool,
        "LES": df.les.to_numpy() + (1.0 / mu_pool - 1.0),
        "HOL": df.hol.to_numpy() + (1.0 / mu_pool - 1.0),
        "RCS": df.rcs.to_numpy()}

te_all = path_of >= N_TRAIN + N_VAL
g = pd.read_csv(RES / "gaps_full.csv")
for name in scen:
    mask = (g.method == name)
    for e in range(45):
        te = te_all & (env_of == e)
        lp = float(np.mean((pool[name][te] - y[te]) ** 2))
        sel = mask & (g.env == e)
        g.loc[sel, "L_pooled"] = lp
        g.loc[sel, "envgap"] = lp - float(g.loc[sel, "L_app"].iloc[0])
g.to_csv(RES / "gaps_full.csv", index=False)
print("pooled-scope heuristic env gaps (median by method):")
print(g[g.method.isin(scen)].groupby("method").envgap.median().round(3).to_string())
print("mu_pool:", round(mu_pool, 4))
