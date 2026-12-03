"""Fit predictors on the pilot paths and compute the three comparison gaps.

Gaps (per environment e, test = e's held-out paths):
  visibility(e) = L_app(fitted | e) - L_full(fitted | e)      same class, same data
  model(e)      = L_app(fitted | e) - L_app(History Mean | e)  < 0 = fitted wins
  env(e)        = L_app(pooled | e) - L_app(fitted | e)        > 0 = pooling costs

Fitted classes: Ridge (standardized) and HistGradientBoosting.  The pooled model
is trained on all environments' training paths, blind to the environment.
Usage: python analyze.py [results_dir]   (default results)
Outputs <results_dir>/gaps.csv, summary.json, figs/figA_visibility.svg+png,
figs/figB_envgap.svg+png and a console sanity report.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from sim import FEATURES, SCHEMA, VIS_FEATURES, policy_label

HERE = Path(__file__).parent
_ARGS = sys.argv[1:]
RES = Path(_ARGS[0]) if _ARGS and not _ARGS[0].startswith("--") else HERE / "results"
FIGS = (HERE / "figs") if RES == HERE / "results" else RES / "figs"
FIGS.mkdir(parents=True, exist_ok=True)


def _arg(flag, default):
    return int(_ARGS[_ARGS.index(flag) + 1]) if flag in _ARGS else default

RHO = (0.50, 0.90, 0.95)
P_APP = (0.10, 0.50, 0.90)
POLICIES = [policy_label(c, s) for c, s in
            [(None, 0), ("app", 7), ("app", 3), ("dine", 7), ("dine", 3),
             ("prop", 0), ("thresh", 5), ("dine_protect", 3)]]
N_TRAIN = _arg("--n-train", 8)          # paths 0-7 train, 8-9 val, 10-11 test
N_VAL = _arg("--n-val", 2)
ALPHAS = (0.03, 1.0, 30.0)

IVIS = list(range(len(VIS_FEATURES)))
IFULL = list(range(len(FEATURES)))


def histgb():
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1,
                                         early_stopping=False, random_state=0)


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def fit_ridge(Xtr, ytr, Xva, yva):
    best, best_m = None, np.inf
    for a in ALPHAS:
        m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(Xtr, ytr)
        mm = float(np.mean((m.predict(Xva) - yva) ** 2))
        if mm < best_m:
            best, best_m = m, mm
    return best


def mse(model, X, y):
    return float(np.mean((model.predict(X) - y) ** 2))


def main():
    t0 = time.perf_counter()
    df = pd.read_parquet(RES / "paths.parquet")
    ps = pd.read_csv(RES / "path_stats.csv")
    _found = set(ps["schema"].unique()) if "schema" in ps.columns else set()
    if _found != {SCHEMA}:
        raise SystemExit(f"{RES} predates schema {SCHEMA!r} (found "
                         f"{sorted(_found) or 'no marker'}) — regenerate with run_full.py --scale pilot")
    X_all = df[FEATURES].to_numpy()
    y_all = df["T"].to_numpy()
    env_of = df["env"].to_numpy()
    path_of = df["path"].to_numpy()

    def env_masks(ei):
        m_env = env_of == ei
        tr = m_env & (path_of < N_TRAIN)
        va = m_env & (path_of >= N_TRAIN) & (path_of < N_TRAIN + N_VAL)
        te = m_env & (path_of >= N_TRAIN + N_VAL)
        return tr, va, te

    rows = []
    n_envs = int(df["env"].max()) + 1
    pooled_train = pooled_val = None
    for kind, cols in (("ridge", IVIS), ("histgb", IVIS)):
        Xi = X_all[:, cols]
        Xtr, ytr, Xva, yva = [], [], [], []
        for ei in range(n_envs):
            tr, va, _ = env_masks(ei)
            Xtr.append(Xi[tr]); ytr.append(y_all[tr])
            Xva.append(Xi[va]); yva.append(y_all[va])
        pooled_train = (np.vstack(Xtr), np.concatenate(ytr))
        pooled_val = (np.vstack(Xva), np.concatenate(yva))
        m = (fit_ridge(*pooled_train, *pooled_val) if kind == "ridge"
             else histgb().fit(*pooled_train))
        df[f"pred_pooled_{kind}"] = m.predict(Xi)

    for ei in range(n_envs):
        tr, va, te = env_masks(ei)
        ytr, yva, yte = y_all[tr], y_all[va], y_all[te]
        rec = dict(env=ei, rho=df["rho"][te].iloc[0], p_app=df["p_app"][te].iloc[0],
                   policy=df["policy"][te].iloc[0], n_test=int(te.sum()))
        rec["L_histmean"] = float(np.mean((ytr.mean() - yte) ** 2))
        for kind, cols in (("ridge", IVIS), ("histgb", IVIS)):
            Xi = X_all[:, cols]
            m_app = (fit_ridge(Xi[tr], ytr, Xi[va], yva) if kind == "ridge"
                     else histgb().fit(Xi[tr], ytr))
            rec[f"L_app_{kind}"] = mse(m_app, Xi[te], yte)
            Xf = X_all[:, IFULL]
            m_full = (fit_ridge(Xf[tr], ytr, Xf[va], yva) if kind == "ridge"
                      else histgb().fit(Xf[tr], ytr))
            rec[f"L_full_{kind}"] = mse(m_full, Xf[te], yte)
            pc = f"pred_pooled_{kind}"
            rec[f"L_pooled_{kind}"] = float(np.mean((df[pc][te] - yte) ** 2))
        rows.append(rec)
        if (ei + 1) % 10 == 0:
            print(f"  env {ei+1}/{n_envs} ({time.perf_counter()-t0:.0f}s)", flush=True)

    g = pd.DataFrame(rows)
    for kind in ("ridge", "histgb"):
        g[f"visibility_{kind}"] = g[f"L_app_{kind}"] - g[f"L_full_{kind}"]
        g[f"model_{kind}"] = g[f"L_app_{kind}"] - g["L_histmean"]
        g[f"env_{kind}"] = g[f"L_pooled_{kind}"] - g[f"L_app_{kind}"]
    g.to_csv(RES / "gaps.csv", index=False)
    RHOS = [r for r in RHO if r in set(g.rho.unique())]      # figures follow data
    PAPPS = [p for p in P_APP if p in set(g.p_app.unique())]

    # ---------- summary for the slide ----------
    h = g  # histgb columns
    def agg(col):
        return h.groupby("rho")[col].mean().to_dict()
    vis_by = {str(r): {str(p): float(h[(h.rho == r) & (h.p_app == p)]["visibility_histgb"].mean())
                       for p in PAPPS} for r in RHOS}
    env_by = {p: float(h[h.policy == p]["env_histgb"].mean()) for p in POLICIES}
    env_med = {p: float(h[h.policy == p]["env_histgb"].median()) for p in POLICIES}
    env_med_r = {p: float(g[g.policy == p]["env_ridge"].median()) for p in POLICIES}
    env_pos = int((h["env_histgb"] > 0).sum())
    vis_pos = int((h["visibility_histgb"] > 0).sum())
    mod_neg = int((h["model_histgb"] < 0).sum())
    worst = h.loc[h["visibility_histgb"].idxmax()]
    summary = dict(
        scale=dict(environments=n_envs, paths_per_env=int(df["path"].max()) + 1,
                   warmup=10000, train_val_test="8/2/2", classes=["Ridge", "HistGB"]),
        visibility_histgb_by_rho_papp=vis_by,
        visibility_histgb_median=float(h["visibility_histgb"].median()),
        visibility_histgb_pos=vis_pos,
        visibility_ridge_median=float(g["visibility_ridge"].median()),
        worst_cell=dict(rho=float(worst.rho), p_app=float(worst.p_app),
                        vis=float(worst["visibility_histgb"]),
                        L_app=float(worst.L_app_histgb),
                        L_full=float(worst.L_full_histgb)),
        model_histgb_median=float(h["model_histgb"].median()),
        model_histgb_neg=mod_neg,
        histmean_test_mse_median=float(h["L_histmean"].median()),
        env_histgb_by_policy=env_by,
        env_histgb_median_by_policy=env_med,
        env_ridge_median_by_policy=env_med_r,
        env_histgb_mean=float(h["env_histgb"].mean()),
        env_histgb_pos=env_pos,
        env_ridge_mean=float(g["env_ridge"].mean()),
        env_ridge_pos=int((g["env_ridge"] > 0).sum()),
        L_app_histgb_by_rho={str(r): float(h[h.rho == r]["L_app_histgb"].mean()) for r in RHOS},
        model_ratio_by_rho={str(r): float((h[h.rho == r]["L_histmean"]
                                           / h[h.rho == r]["L_app_histgb"]).mean())
                            for r in RHOS},
        model_ratio_min=float((g["L_histmean"] / g["L_app_histgb"]).min()),
    )
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---------- console sanity report ----------
    print("\n--- sanity ---")
    print(f"visibility > 0: {vis_pos}/{n_envs}   median vis gap (HistGB): {h['visibility_histgb'].median():.1f}")
    print(f"model gap < 0 : {mod_neg}/{n_envs}   median model gap: {h['model_histgb'].median():.1f}")
    print(f"env gap > 0   : {env_pos}/{n_envs}   mean env gap (HistGB): {h['env_histgb'].mean():.1f} "
          f"(Ridge: {g['env_ridge'].mean():.1f})")
    print(f"test MSE HistGB app by rho: {summary['L_app_histgb_by_rho']}")
    print(f"total {time.perf_counter()-t0:.0f}s")

    # ---------- figures (deck palette) ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#8D8D8D",
                         "axes.labelcolor": "#3A3653", "text.color": "#3A3653",
                         "xtick.color": "#3A3653", "ytick.color": "#3A3653",
                         "axes.spines.top": False, "axes.spines.right": False})
    PURPLE, MID, LIGHT, GREY = "#4B456F", "#7B74A3", "#D8D8DE", "#8D8D8D"

    # Fig A: visibility gap by rho x p_app (HistGB, mean over the policies)
    fig, ax = plt.subplots(figsize=(3.95, 3.44), dpi=200)
    xs = np.arange(len(RHOS)); w = 0.26
    shades = [PURPLE, MID, LIGHT]
    for k, p in enumerate(PAPPS):
        vals = [vis_by[str(r)][str(p)] for r in RHOS]
        ax.bar(xs + (k - 1) * w, vals, w, color=shades[k],
               edgecolor="#FFFFFF", linewidth=0.6, label=f"app share {int(p*100)}%")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels([f"ρ = {r:g}" for r in RHOS])
    ax.set_ylabel("MSE gap (min²)"); ax.set_xlabel("utilization")
    ax.legend(frameon=False, fontsize=8)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#8D8D8D")
    fig.tight_layout()
    fig.savefig(FIGS / "figA_visibility.svg"); fig.savefig(FIGS / "figA_visibility.png")
    plt.close(fig)

    # Fig B: environment gap by policy, Ridge vs HistGB (median over all envs)
    fig, ax = plt.subplots(figsize=(5.2, 3.44), dpi=200)
    labels = ["FCFS", "app\ncap 7/10", "app\ncap 3/10", "dine\ncap 7/10", "dine\ncap 3/10",
              "prop\nquota", "app\nthresh 5", "dine\nprot 3"]
    xs = np.arange(len(POLICIES)); w = 0.34
    vr = [env_med_r[p] for p in POLICIES]
    vh = [env_med[p] for p in POLICIES]
    ax.bar(xs - w / 2, vr, w, color=PURPLE, edgecolor="#FFFFFF", linewidth=0.6,
           label="Ridge (linear)")
    ax.bar(xs + w / 2, vh, w, color=LIGHT, edgecolor="#FFFFFF", linewidth=0.6,
           label="boosted trees")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("pooled − specific MSE (min²)")
    ax.legend(frameon=False, fontsize=8)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#8D8D8D")
    fig.tight_layout()
    fig.savefig(FIGS / "figB_envgap.svg"); fig.savefig(FIGS / "figB_envgap.png")
    plt.close(fig)
    # Fig C: model gap (fitted - History Mean, slide-4 sign), stacked by model class
    xs = np.arange(len(RHOS)); w = 0.26
    cellm = g.groupby(["rho", "p_app"])[["L_histmean", "L_app_histgb", "L_app_ridge"]].mean()
    fig, ax = plt.subplots(figsize=(3.95, 3.44), dpi=200)
    for k, p in enumerate(PAPPS):
        vgb = np.array([cellm.loc[(r, p), "L_histmean"] - cellm.loc[(r, p), "L_app_histgb"]
                        for r in RHOS])
        vrd = np.array([cellm.loc[(r, p), "L_histmean"] - cellm.loc[(r, p), "L_app_ridge"]
                        for r in RHOS])
        ax.bar(xs + (k - 1) * w, -vgb, w, color=LIGHT, edgecolor="#FFFFFF", linewidth=0.6,
               label="boosted trees" if k == 0 else None)
        ax.bar(xs + (k - 1) * w, -(vrd - vgb), w, bottom=-vgb, color=PURPLE,
               edgecolor="#FFFFFF", linewidth=0.6,
               label="linear (Ridge), extra" if k == 0 else None)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(-650, 0.4)
    ax.set_yticks([-500, -100, -10, -1, 0])
    ax.set_yticklabels(["-500", "-100", "-10", "-1", "0"])
    import matplotlib.ticker as _mtk
    ax.yaxis.set_minor_formatter(_mtk.NullFormatter())
    ax.set_xticks(xs); ax.set_xticklabels([f"ρ = {r:g}" for r in RHOS])
    ax.set_ylabel("Model gap (min²): fitted − History Mean")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#8D8D8D")
    fig.tight_layout()
    fig.savefig(FIGS / "figC_model.svg"); fig.savefig(FIGS / "figC_model.png")
    plt.close(fig)
    print("figures written to figs/")


if __name__ == "__main__":
    main()

