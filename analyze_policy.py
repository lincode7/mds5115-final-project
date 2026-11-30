"""Policy evaluation: ΔL = L_scenario − L_FCFS and operational pairing.

For every (rho, p_app) regime, the FCFS policy cell serves as the baseline:
  dL(scope, policy, method) = L(scope, policy) − L(scope, FCFS)
with scope in {L_app (primary), L_full, L_pooled} from gaps_full.csv
(scenario-specific test losses; test paths touched only here and in
analyze_full). Operational pairing comes from path_stats.csv (n-weighted
post-warm-up sojourn means): dT_app / dT_dine vs the FCFS cell, plus the
app-rejection rate (thresh policy shrinks the served sample — a raw T_overall
comparison is unfair to it, so rejections are reported explicitly).

"Best policy" output = per-regime lowest median-across-methods dL_app, with
its operational columns alongside; the final criterion weighting (prediction
only vs prediction+operations) is a kickoff decision (WORK_SPLIT.md) — this
module reports the pieces, it does not pick a winner by fiat.

Usage: python analyze_policy.py [results_dir]   (default results_full)
Outputs <results_dir>/policy_eval/{deltas_long.csv,policy_ranking.csv,
ops_deltas.csv,best_policy.csv} + figs/ (figures live with their results dir,
so smoke runs never touch the tracked figure folders).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = Path(__file__).parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results_full"
OUT = RES / "policy_eval"
FIGS = OUT / "figs"
OUT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(exist_ok=True)

SCOPES = ("L_app", "L_full", "L_pooled")


def wmean(g, col, wcol):
    return float(np.average(g[col], weights=g[wcol])) if len(g) else np.nan


def heat(fig, ax, table, title, fmt="{:+.1f}"):
    """Heatmap of a policy × columns table centered at 0; NaN-safe."""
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


def main():
    long = pd.read_csv(RES / "gaps_full.csv")
    ps = pd.read_csv(RES / "path_stats.csv")

    # ---------- ΔL per scope vs the FCFS cell of the same regime ----------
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
    deltas.to_csv(OUT / "deltas_long.csv", index=False)

    # ---------- ranking: median ΔL per policy × method ----------
    rank = (deltas[deltas.scope == "L_app"]
            .groupby(["policy", "method"])["dL"].median().unstack("method"))
    rank.to_csv(OUT / "policy_ranking.csv")

    # ---------- operational pairing vs FCFS (all post-warm-up paths) ----------
    ops_rows = []
    for (rho, p_app), g in ps.groupby(["rho", "p_app"]):
        base = g[g.policy == "FCFS"]
        if base.empty:
            continue
        b_app = wmean(base, "meanT_app", "n_app")
        b_dine = wmean(base, "meanT_dine", "n_dine")
        for pol, gp in g.groupby("policy"):
            n_app, n_dine, n_rej = (float(gp.n_app.sum()), float(gp.n_dine.sum()),
                                    float(gp.n_rejected_app.sum()))
            t_app, t_dine = wmean(gp, "meanT_app", "n_app"), wmean(gp, "meanT_dine", "n_dine")
            t_all = ((gp.meanT_app * gp.n_app).sum() + (gp.meanT_dine * gp.n_dine).sum()) \
                    / max(n_app + n_dine, 1)
            ops_rows.append(dict(
                rho=rho, p_app=p_app, policy=pol, T_app=t_app, T_dine=t_dine,
                T_overall=t_all, dT_app=t_app - b_app, dT_dine=t_dine - b_dine,
                reject_rate=n_rej / max(n_app + n_rej, 1)))
    ops = pd.DataFrame(ops_rows)
    ops.to_csv(OUT / "ops_deltas.csv", index=False)

    # ---------- best policy per regime (median ΔL_app) + ops alongside ----------
    med = (deltas[deltas.scope == "L_app"]
           .groupby(["rho", "p_app", "policy"])["dL"].median().reset_index())
    best = (med.sort_values("dL").groupby(["rho", "p_app"]).head(1)
            .rename(columns={"dL": "median_dL_app"}))
    best = best.merge(ops[["rho", "p_app", "policy", "T_app", "T_dine",
                           "dT_app", "dT_dine", "reject_rate"]],
                      on=["rho", "p_app", "policy"], how="left")
    best.to_csv(OUT / "best_policy.csv", index=False)

    # ---------- figures ----------
    r = rank.dropna(axis=1, how="all")
    if not r.empty:
        fig, ax = plt.subplots(figsize=(0.55 * r.shape[1] + 2.6, 0.35 * r.shape[0] + 1.6))
        heat(fig, ax, r, "median ΔL_app by policy × method (vs FCFS)")
        fig.tight_layout(); fig.savefig(FIGS / "figP1_dL_ranking.png", dpi=150)

    for metric, name in (("dT_app", "figP2_dT_app.png"),
                         ("dT_dine", "figP3_dT_dine.png")):
        piv = ops.pivot_table(index="policy", columns=["rho", "p_app"], values=metric)
        if piv.empty or piv.dropna(how="all").empty:
            continue
        fig, ax = plt.subplots(figsize=(0.8 * piv.shape[1] + 2.4, 0.35 * piv.shape[0] + 1.4))
        heat(fig, ax, piv, f"{metric} vs FCFS  (min, mean sojourn)")
        fig.tight_layout(); fig.savefig(FIGS / name, dpi=150)

    print(f"policies vs FCFS: median dL_app across regimes")
    print(rank.median(axis=1).round(2).to_string())
    print(f"\nbest policy per regime (lowest median dL_app):")
    print(best.to_string(index=False))
    print(f"\noutputs -> {OUT}, {FIGS}")


if __name__ == "__main__":
    main()
