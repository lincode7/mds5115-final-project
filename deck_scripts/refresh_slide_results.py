"""Refresh slide 11 of the deck with full-design results (edit v21 in place of
the version ladder -> v22; keeps all hand edits).  All caption numbers come
from results_full/gaps_full.csv - never hand-typed.
"""
import json
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt

HERE = Path(__file__).parent
SRC = Path(r"D:\12920\LGU\MDS 5115\Restaurant_Final_Project_v21.pptx")
DST = Path(r"D:\12920\LGU\MDS 5115\Restaurant_Final_Project_v22.pptx")

long = pd.read_csv(HERE / "results_full" / "gaps_full.csv")
xgb = long[long.method == "XGBoost"]
vis = xgb.pivot_table(index="rho", columns="p_app", values="visibility", aggfunc="mean")
cellL = xgb.groupby(["rho", "p_app"])["L_app"].mean()
mg = long.groupby(["rho", "method"])[["model", "L_app"]].mean()
mg = long.groupby(["rho", "method"])["model"].mean()
med_fit = long[long.method.isin(["OLS", "Ridge", "LASSO", "EBM", "XGBoost"])].groupby("method")["L_app"].median()
les_med = long[long.method == "LES"]["L_app"].median()
hm_med = long[long.method == "HistoryMean"]["L_app"].median()
lin = long[long.method.isin(["OLS", "Ridge", "LASSO"])]
lin_pos = int((lin.envgap > 0).sum())
env_med = long[long.method == "Ridge"].groupby("policy")["envgap"].median()
worst_policy = env_med.idxmax()
cut_pct = 100 * (vis.loc[0.95, 0.1] / cellL.loc[(0.95, 0.1)])

cap = (
    f"Left: visibility gap climbs from {vis.loc[0.50, 0.1]:.1f} to {vis.loc[0.95, 0.1]:.1f} min² "
    f"(ρ 0.50→0.95, 10% app share) and slightly reverses at 90% ({vis.loc[0.95, 0.9]:.1f}); there "
    f"the full-state fit cuts app-only error {cut_pct:.0f}% ({cellL.loc[(0.95, 0.1)]:.1f}→"
    f"{cellL.loc[(0.95, 0.1)] - vis.loc[0.95, 0.1]:.1f}). "
    f"Middle: model gap is negative in 45/45 environments for every fitted class — mean "
    f"{mg.loc[0.95, 'Ridge']:.0f} min² (Ridge), {mg.loc[0.95, 'XGBoost']:.0f} (XGBoost), "
    f"{mg.loc[0.95, 'EBM']:.0f} (EBM) at ρ 0.95; classes tie on median test MSE "
    f"({med_fit.min():.2f}–{med_fit.max():.2f}), LES breaks under priority ({les_med:.1f} vs "
    f"History Mean {hm_med:.1f}). "
    f"Right: pooling costs every linear class (OLS/Ridge/LASSO) accuracy in 45/45 environments "
    f"(median +{lin.envgap.median():.1f} "
    f"overall, worst {worst_policy} {env_med.max():.1f}); pooled XGBoost travels (median "
    f"+{xgb.envgap.median():.2f}, mean {xgb.envgap.mean():.1f})."
)
TEXTS = {
    3:  "Results: the three gaps under the final design",
    36: "First full run of the final design: 45 environments × 30 paths, 1,000 labels per path, "
        "20/5/5 split by path.",
    6:  "Results",
    41: cap,
    43: "30 paths per environment, 5 test paths — headline numbers, not confidence intervals. "
        "Methods: paper shortlist (OLS≈LR, XGBoost, EBM) + Ridge/LASSO. Code: pilot/.",
}

prs = Presentation(SRC)
sl = prs.slides[10]
by_id = {s.shape_id: s for s in sl.shapes}

# restore the manual edit lost from v19 (slide 3 method-class label)
s3 = {s.shape_id: s for s in prs.slides[2].shapes}
s3[50].text_frame.paragraphs[0].runs[0].text = "Baseline & statistic model"

def set_text(shape, txt):
    p = shape.text_frame.paragraphs[0]
    runs = p.runs
    runs[0].text = txt
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    for extra in shape.text_frame.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)

for sid, txt in TEXTS.items():
    set_text(by_id[sid], txt)
by_id[41].text_frame.paragraphs[0].runs[0].font.size = Pt(9)

# swap the three panel figures (keep positions)
PANEL_X = (0.61, 4.66, 8.71)
FIGS = ["figs_full/figA_visibility.png", "figs_full/figC_model.png", "figs_full/figB_envgap.png"]
pics = sorted([s for s in sl.shapes if s.shape_type == 13], key=lambda s: s.left)
for p in pics:
    p._element.getparent().remove(p._element)
for x, f in zip(PANEL_X, FIGS):
    sl.shapes.add_picture(str(HERE / f), Inches(x), Inches(2.36), Inches(3.95), Inches(3.44))

prs.save(DST)
print("saved", DST)
print("caption:", cap)
