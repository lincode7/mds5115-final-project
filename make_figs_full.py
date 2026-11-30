"""Generate the three full-design figures from results_full/gaps_full.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RES = HERE / "results_full"
FIGS = HERE / "figs_full"
FIGS.mkdir(exist_ok=True)

RHO = (0.50, 0.90, 0.95)
P_APP = (0.10, 0.50, 0.90)
POLICIES = ["FCFS", "app-cap7/10", "app-cap3/10", "dine-cap7/10", "dine-cap3/10",
            "prop-quota", "app-thresh5", "dine-protect3"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#8D8D8D",
                     "axes.labelcolor": "#3A3653", "text.color": "#3A3653",
                     "xtick.color": "#3A3653", "ytick.color": "#3A3653",
                     "axes.spines.top": False, "axes.spines.right": False})
PURPLE, MID, LIGHT, GREY = "#4B456F", "#7B74A3", "#D8D8DE", "#8D8D8D"

long = pd.read_csv(RES / "gaps_full.csv")
xgb = long[long.method == "XGBoost"]
rid = long[long.method == "Ridge"]
xs = np.arange(len(RHO)); w = 0.26
shades = [PURPLE, MID, LIGHT]

# Fig A: visibility gap (XGBoost) by rho x p_app
fig, ax = plt.subplots(figsize=(3.95, 3.44), dpi=200)
vis = xgb.pivot_table(index="rho", columns="p_app", values="visibility", aggfunc="mean")
for k, p in enumerate(P_APP):
    ax.bar(xs + (k - 1) * w, [vis.loc[r, p] for r in RHO], w, color=shades[k],
           edgecolor="#FFFFFF", linewidth=0.6, label=f"app share {int(p*100)}%")
ax.axhline(0, color=GREY, lw=0.8)
ax.set_xticks(xs); ax.set_xticklabels([f"ρ = {r:g}" for r in RHO])
ax.set_ylabel("MSE gap (min²): app-only − full-state")
ax.legend(frameon=False, fontsize=8)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#8D8D8D")
fig.tight_layout()
fig.savefig(FIGS / "figA_visibility.svg"); fig.savefig(FIGS / "figA_visibility.png")
plt.close(fig)

# Fig C: model gap (fitted - History Mean), stacked: XGBoost gain + Ridge extra
cm = long.pivot_table(index=["rho", "p_app"], columns="method",
                      values=["L_app", "L_histmean"], aggfunc="mean")
fig, ax = plt.subplots(figsize=(3.95, 3.44), dpi=200)
for k, p in enumerate(P_APP):
    gx = np.array([-cm.loc[(r, p), ("L_app", "XGBoost")]
                   + cm.loc[(r, p), ("L_histmean", "XGBoost")] for r in RHO])
    gr = np.array([-cm.loc[(r, p), ("L_app", "Ridge")]
                   + cm.loc[(r, p), ("L_histmean", "Ridge")] for r in RHO])
    ax.bar(xs + (k - 1) * w, -gx, w, color=LIGHT, edgecolor="#FFFFFF", linewidth=0.6,
           label="boosted (XGBoost)" if k == 0 else None)
    ax.bar(xs + (k - 1) * w, -(gr - gx), w, bottom=-gx, color=PURPLE,
           edgecolor="#FFFFFF", linewidth=0.6,
           label="linear (Ridge), extra" if k == 0 else None)
ax.axhline(0, color=GREY, lw=0.8)
ax.set_yscale("symlog", linthresh=1)
ax.set_ylim(-650, 0.4)
ax.set_yticks([-500, -100, -10, -1, 0])
ax.set_yticklabels(["-500", "-100", "-10", "-1", "0"])
import matplotlib.ticker as mtk
ax.yaxis.set_minor_formatter(mtk.NullFormatter())
ax.set_xticks(xs); ax.set_xticklabels([f"ρ = {r:g}" for r in RHO])
ax.set_ylabel("Model gap (min²): fitted − History Mean")
ax.legend(frameon=False, fontsize=8, loc="lower left")
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#8D8D8D")
fig.tight_layout()
fig.savefig(FIGS / "figC_model.svg"); fig.savefig(FIGS / "figC_model.png")
plt.close(fig)

# Fig B: env gap median by policy, Ridge vs XGBoost
fig, ax = plt.subplots(figsize=(5.2, 3.44), dpi=200)
labels = ["FCFS", "app\ncap 7/10", "app\ncap 3/10", "dine\ncap 7/10", "dine\ncap 3/10",
          "prop\nquota", "app\nthresh 5", "dine\nprot 3"]
xs5 = np.arange(len(POLICIES)); wb = 0.34
vr = [rid[rid.policy == p]["envgap"].median() for p in POLICIES]
vx = [xgb[xgb.policy == p]["envgap"].median() for p in POLICIES]
ax.bar(xs5 - wb / 2, vr, wb, color=PURPLE, edgecolor="#FFFFFF", linewidth=0.6,
       label="Ridge (linear)")
ax.bar(xs5 + wb / 2, vx, wb, color=LIGHT, edgecolor="#FFFFFF", linewidth=0.6,
       label="XGBoost")
ax.axhline(0, color=GREY, lw=0.8)
ax.set_xticks(xs5); ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("pooled − specific MSE (min²)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#8D8D8D")
fig.tight_layout()
fig.savefig(FIGS / "figB_envgap.svg"); fig.savefig(FIGS / "figB_envgap.png")
plt.close(fig)
print("figures -> figs_full/")
