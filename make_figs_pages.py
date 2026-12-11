"""Generate the four one-figure-per-page results charts (7.35 x 4.85 in)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).parent
RES = HERE / "results_full"
FIGS = HERE / "figs_pages"
FIGS.mkdir(exist_ok=True)

RHO = (0.50, 0.90, 0.95)
P_APP = (0.10, 0.50, 0.90)
W, H = 7.35, 4.6
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#8D8D8D",
                     "axes.labelcolor": "#3A3653", "text.color": "#3A3653",
                     "xtick.color": "#3A3653", "ytick.color": "#3A3653",
                     "axes.spines.top": False, "axes.spines.right": False})
PURPLE, MID, LIGHT, GREY = "#4B456F", "#7B74A3", "#D8D8DE", "#8D8D8D"

long = pd.read_csv(RES / "gaps_full.csv")
xgb = long[long.method == "XGBoost"]
rid = long[long.method == "Ridge"]
ebm = long[long.method == "EBM"]
xs = np.arange(len(RHO)); w = 0.26
shades = [PURPLE, MID, LIGHT]

# ---- R1: visibility gap heatmap, 5 fitted classes (shared scale) + QLEN (own scale) ----
cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "deck", ["#A95539", "#FFFFFF", "#4B456F"])
fitm = long[long.visibility.notna()]
order1 = fitm.groupby("method")["visibility"].mean().sort_values().index.tolist()
fitted_names = [m for m in order1 if m != "QLEN"]
piv0 = fitm.pivot_table(index="method", columns=["rho", "p_app"], values="visibility",
                        aggfunc="mean").loc[order1]
collabels = [f"ρ={r:g}, p_app={int(p*100)}%" for r, p in piv0.columns]
fig, ax = plt.subplots(figsize=(W, H), dpi=200)
vfit = float(np.nanmax(np.abs(piv0.loc[fitted_names].values)))
norm_fit = matplotlib.colors.TwoSlopeNorm(vcenter=0, vmin=-vfit, vmax=vfit)
ncol = piv0.shape[1]
im = ax.imshow(piv0.loc[fitted_names].values, cmap=cmap, norm=norm_fit, aspect="auto",
               extent=[-0.5, ncol - 0.5, len(fitted_names) - 0.5, -0.5],
               interpolation="nearest")
qrow = piv0.loc["QLEN"].values
vq = float(np.nanmax(np.abs(qrow)))
norm_q = matplotlib.colors.TwoSlopeNorm(vcenter=0, vmin=-vq, vmax=vq)
qtop = len(fitted_names) + 1.0
im2 = ax.imshow(qrow.reshape(1, -1), cmap=cmap, norm=norm_q, aspect="auto",
                extent=[-0.5, ncol - 0.5, qtop, qtop - 1.0], interpolation="nearest")
ax.set_yticks(list(range(len(fitted_names))) + [qtop - 0.5])
ax.set_yticklabels(fitted_names + ["QLEN (own scale)"], fontsize=11)
ax.set_xticks(range(ncol))
ax.set_xticklabels(collabels, fontsize=9, rotation=30, ha="right",
                   rotation_mode="anchor")
ax.set_xlim(-0.5, ncol - 0.5)
ax.set_ylim(qtop, -0.5)
for i, m in enumerate(fitted_names):
    for j, v in enumerate(piv0.loc[m].values):
        t = norm_fit(v)
        ax.text(j, i, f"{v:.1f}" if abs(v) < 10 else f"{v:.0f}", ha="center", va="center",
                fontsize=10, color="#FFFFFF" if t < 0.2 or t > 0.8 else "#3A3653")
for j, v in enumerate(qrow):
    t = norm_q(v)
    ax.text(j, qtop - 0.5, f"{v:.1f}" if abs(v) < 10 else f"{v:.0f}", ha="center", va="center",
            fontsize=10, color="#FFFFFF" if t < 0.2 or t > 0.8 else "#3A3653")
cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
cb.set_label("visibility gap (min²) — fitted scale", fontsize=10)
cb.set_ticks([])
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#8D8D8D")
fig.tight_layout()
fig.savefig(FIGS / "figR1_visibility.png"); plt.close(fig)

# ---- R2: model gap heatmap, all methods x (rho x p_app) ----
cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "deck", ["#A95539", "#FFFFFF", "#4B456F"])
order = long.groupby("method")["model"].mean().sort_values().index.tolist()
piv = long.pivot_table(index="method", columns=["rho", "p_app"], values="model",
                       aggfunc="mean").loc[order]
collabels = [f"ρ={r:g}, p_app={int(p*100)}%" for r, p in piv.columns]
fig, ax = plt.subplots(figsize=(W, H), dpi=200)
vmax = float(np.nanmax(np.abs(piv.values)))
import math as _m
vmax_r = _m.ceil(vmax / 100) * 100
norm = matplotlib.colors.SymLogNorm(linthresh=1, linscale=1, vmin=-vmax_r, vmax=vmax_r)
im = ax.imshow(piv.values, cmap=cmap, norm=norm, aspect="auto")
ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(collabels, fontsize=9, rotation=30, ha="right",
                   rotation_mode="anchor")
ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index, fontsize=11)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]
        ax.text(j, i, f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}", ha="center", va="center",
                fontsize=9, color="#FFFFFF" if norm(v) < 0.22 or norm(v) > 0.78 else "#3A3653")
cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
cb.set_label("model gap (min²): fitted − History Mean", fontsize=10)
cb.set_ticks([])
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#8D8D8D")
fig.tight_layout()
fig.savefig(FIGS / "figR2_model.png"); plt.close(fig)

# ---- R3: env gap heatmap, trained-scope methods only x (rho x p_app) ----
SCOPE_FREE = {"RCS", "QLEN", "LES", "HOL"}
# kNN is scenario-only (no L_pooled), so its envgap is all-NaN and pivot_table
# drops it from the index — keep only rows that actually carry an env gap
sub = long[~long.method.isin(SCOPE_FREE) & long.envgap.notna()]
order3 = sub.groupby("method")["envgap"].median().sort_values().index.tolist()
piv3 = sub.pivot_table(index="method", columns=["rho", "p_app"], values="envgap",
                       aggfunc="median").loc[order3]
fig, ax = plt.subplots(figsize=(W, H), dpi=200)
vmax3 = float(np.nanmax(np.abs(piv3.values)))
vmax3_r = _m.ceil(vmax3 / 20) * 20
norm3 = matplotlib.colors.SymLogNorm(linthresh=0.5, linscale=1, vmin=-vmax3_r, vmax=vmax3_r)
im3 = ax.imshow(piv3.values, cmap=cmap, norm=norm3, aspect="auto")
ax.set_xticks(range(piv3.shape[1])); ax.set_xticklabels(collabels, fontsize=9, rotation=30, ha="right",
                   rotation_mode="anchor")
ax.set_yticks(range(len(piv3.index))); ax.set_yticklabels(piv3.index, fontsize=11)
for i in range(piv3.shape[0]):
    for j in range(piv3.shape[1]):
        v = piv3.values[i, j]
        ax.text(j, i, f"{v:.1f}" if abs(v) < 10 else f"{v:.0f}", ha="center", va="center",
                fontsize=9, color="#FFFFFF" if norm3(v) < 0.22 or norm3(v) > 0.78 else "#3A3653")
cb = fig.colorbar(im3, ax=ax, shrink=0.85, pad=0.02)
cb.set_label("env gap (min²): pooled − specific, median", fontsize=10)
cb.set_ticks([])
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#8D8D8D")
fig.tight_layout()
fig.savefig(FIGS / "figR3_envgap.png"); plt.close(fig)

# ---- R4: method ranking, median test MSE (horizontal bars) ----
med = long.groupby("method")["L_app"].median().sort_values()
from analyze_full import FITTED_ALL                   # single source of roster truth
fitted = set(FITTED_ALL)
fig, ax = plt.subplots(figsize=(W, H), dpi=200)
names = list(med.index)[::-1]
vals = list(med.values)[::-1]
cols = [PURPLE if n in fitted else LIGHT for n in names]
bars = ax.barh(names, vals, color=cols, edgecolor="#FFFFFF", linewidth=0.6, height=0.62)
ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=10, color="#3A3653")
ax.set_xlim(0, float(med.max()) * 1.18)
ax.set_xlabel(f"median test MSE (min²) across all environments")
ax.legend(handles=[Patch(color=PURPLE, label=f"fitted models ({len(fitted)})"),
                   Patch(color=LIGHT, label=f"baselines & heuristics ({len(med) - len(fitted)})")],
          frameon=False, fontsize=10, loc="lower right")
ax.tick_params(axis="y", labelsize=11)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#8D8D8D")
fig.tight_layout()
fig.savefig(FIGS / "figR4_ranking.png"); plt.close(fig)
print("figures -> figs_pages/")
