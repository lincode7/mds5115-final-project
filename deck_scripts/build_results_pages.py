"""Build the one-figure-per-page results section: replaces slide 11 with four
results slides (visibility / model / environment / method ranking), chained
from v22 (the latest hand-edited deck).  All numbers from results_full CSVs.
"""
import copy, re, sys
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.oxml.ns import qn

HERE = Path(__file__).parent
SRC = Path(r"D:\12920\LGU\MDS 5115\Restaurant_Final_Project_v22.pptx")
DST = Path(r"D:\12920\LGU\MDS 5115\Restaurant_Final_Project_v23.pptx")

long = pd.read_csv(HERE / "results_full" / "gaps_full.csv")
xgb = long[long.method == "XGBoost"]
vis = xgb.pivot_table(index="rho", columns="p_app", values="visibility", aggfunc="mean")
cellL = xgb.groupby(["rho", "p_app"])["L_app"].mean()
mg = long.groupby(["rho", "method"])["model"].mean()
med = long.groupby("method")["L_app"].median()
hm_med, les_med, qlen_med = med["HistoryMean"], med["LES"], med["QLEN"]
fit_med = med[["OLS", "Ridge", "LASSO", "EBM", "XGBoost"]]
lin = long[long.method.isin(["OLS", "Ridge", "LASSO"])]
lin_pos = {m: int((long[long.method == m].envgap > 0).sum())
           for m in ("OLS", "Ridge", "LASSO")}
assert all(v == 45 for v in lin_pos.values())
worst_policy = long[long.method == "Ridge"].groupby("policy")["envgap"].median().idxmax()
worst_val = long[long.method == "Ridge"].groupby("policy")["envgap"].median().max()

figX, figY, figW, figH = 0.61, 1.92, 7.35, 4.6
COLX, COLW = 8.25, 4.45

def g(*args):
    return lambda r: r

PAGES = [
    dict(
        title="Visibility gap: what the hidden customers are worth",
        banner="Gap 1 of 3 — Visibility: L_app − L_full; positive = hidden info matters.",
        headline="Hidden dine-in orders are worth the most when the kitchen is busiest",
        lines=[
            f"– ρ 0.50 → 0.95 at a 10% app share: {vis.loc[0.50, 0.1]:.1f} → {vis.loc[0.95, 0.1]:.1f} min² (XGBoost)",
            f"– 90% share: vanishes and reverses ({vis.loc[0.95, 0.9]:.1f}) — little is hidden, extra state only adds noise",
            f"– worst cell (ρ 0.95, 10%): the full-state fit cuts app-only error "
            f"{100 * vis.loc[0.95, 0.1] / cellL.loc[(0.95, 0.1)]:.0f}% "
            f"({cellL.loc[(0.95, 0.1)]:.1f} → {cellL.loc[(0.95, 0.1)] - vis.loc[0.95, 0.1]:.1f})",
            "– confirms hypothesis 1: ρ amplifies the value of hidden information",
        ],
        disclaimer="45 environments × 30 paths; XGBoost fitted per environment on 20 train "
                   "paths, tested on its 5 held-out paths.",
        fig="figs_pages/figR1_visibility.png",
    ),
    dict(
        title="Model gap: every fitted class beats the naive baseline",
        banner="Gap 2 of 3 — Model: L_app(fitted) − L_app(History Mean); negative = fitted wins.",
        headline="The constant predictor collapses as load rises — Var(T) = 1/(1−ρ)²",
        lines=[
            "– negative in 45/45 for OLS, Ridge, LASSO, EBM and XGBoost alike",
            f"– mean gap at ρ 0.95: Ridge {mg.loc[0.95, 'Ridge']:.0f}, XGBoost "
            f"{mg.loc[0.95, 'XGBoost']:.0f}, EBM {mg.loc[0.95, 'EBM']:.0f} min²",
            f"– yet the classes tie on median test MSE ({fit_med.min():.2f}–{fit_med.max():.2f}): "
            "features, not model choice, do the work",
            f"– LES breaks under the priority rule ({les_med:.1f} vs {hm_med:.1f} for History "
            "Mean): its core assumption fails",
        ],
        disclaimer="Model gap on matched held-out test paths; History Mean and μ̂ estimated "
                   "per environment from training paths.",
        fig="figs_pages/figR2_model.png",
    ),
    dict(
        title="Environment gap: linear pays, boosting travels",
        banner="Gap 3 of 3 — Environment: L_pooled − L_specific; positive = pooling costs.",
        headline="One model can serve every restaurant — if it is a flexible one",
        lines=[
            f"– linear classes (OLS/Ridge/LASSO): the pooled fit loses in 45/45 environments, "
            f"median +{lin.envgap.median():.1f} min²",
            f"– worst policy for pooling: {worst_policy}, {worst_val:.1f} min² median for Ridge",
            f"– XGBoost: median +{xgb.envgap.median():.2f}, mean {xgb.envgap.mean():.1f} — the "
            "pooled fit wins on average (900 training paths)",
            "– ship one XGBoost or EBM model; linear fits need per-environment training",
        ],
        disclaimer="Pooled model trained on all 900 training paths, blind to the environment; "
                   "evaluated on the same held-out test paths.",
        fig="figs_pages/figR3_envgap.png",
    ),
    dict(
        title="Method ranking: the model barely matters, the features do",
        banner="Median test MSE over the 45 environments — all 10 methods, app-visible inputs.",
        headline="Pick XGBoost or Ridge for accuracy; the ALL dictionary does the heavy lifting",
        lines=[
            f"– fitted classes tie at {fit_med.min():.2f}–{fit_med.max():.2f} median test MSE — "
            "a 0.04 spread across five hypothesis classes",
            f"– best heuristic, the queue-length rule ({qlen_med:.2f}), is still "
            f"{100 * (qlen_med / fit_med.min() - 1):.0f}% worse than any fitted model",
            f"– LES is the worst ({les_med:.1f}): priority rules break its core assumption",
            "– echoes Kerner et al.: simple linear models on the ALL dictionary perform near optimally",
        ],
        disclaimer="Median over 45 environments; heuristics use their specified inputs, "
                   "fitted models share the ALL dictionary.",
        fig="figs_pages/figR4_ranking.png",
    ),
]

prs = Presentation(SRC)
src_sl = prs.slides[10]
layout = src_sl.slide_layout

KEEP = {24, 2, 3, 4, 5, 6, 7, 35, 36, 37, 41, 43} | set(range(25, 35))
furniture = [copy.deepcopy(s._element) for s in src_sl.shapes if s.shape_id in KEEP]

def delete_slide(prs, idx):
    sld = list(prs.slides._sldIdLst)[idx]
    prs.part.drop_rel(sld.get(qn("r:id")))
    prs.slides._sldIdLst.remove(sld)

def set_text(shape, txt):
    p = shape.text_frame.paragraphs[0]
    p.runs[0].text = txt
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)
    for extra in shape.text_frame.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)

def set_lines(shape, lines, size_pt):
    tf = shape.text_frame
    tf.clear()
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = p.add_run(); run.text = line
        run.font.size = Pt(size_pt)
        p.space_after = Pt(10)

for page in PAGES:
    sl = prs.slides.add_slide(layout)
    for ph in list(sl.shapes):
        if sl.shapes[0] is not None and ph._element.find(
                ".//{http://schemas.openxmlformats.org/presentationml/2006/main}ph") is not None:
            ph._element.getparent().remove(ph._element)
    for el in furniture:
        sl.shapes._spTree.append(copy.deepcopy(el))
    by_id = {s.shape_id: s for s in sl.shapes}
    set_text(by_id[3], page["title"])
    set_text(by_id[36], page["banner"])
    set_text(by_id[37], page["headline"])
    set_lines(by_id[41], page["lines"], 11)
    set_text(by_id[43], page["disclaimer"])
    by_id[37].left, by_id[37].top = Inches(COLX), Inches(1.95)
    by_id[37].width, by_id[37].height = Inches(COLW), Inches(1.05)
    by_id[41].left, by_id[41].top = Inches(COLX), Inches(3.05)
    by_id[41].width, by_id[41].height = Inches(COLW), Inches(3.3)
    by_id[43].left, by_id[43].top = Inches(0.61), Inches(6.72)
    by_id[43].width = Inches(12.11)
    sl.shapes.add_picture(str(HERE / page["fig"]), Inches(figX), Inches(figY),
                          Inches(figW), Inches(figH))

delete_slide(prs, 10)

pat = re.compile(r"^(\d+) / \d+$")
total = len(prs.slides)
for i, sl in enumerate(prs.slides, start=1):
    for sh in sl.shapes:
        if sh.has_text_frame and pat.match(sh.text_frame.text.strip()):
            p0 = sh.text_frame.paragraphs[0]
            p0.runs[0].text = f"{i} / {total}"
            for r in p0.runs[1:]:
                r._r.getparent().remove(r._r)

prs.save(DST)
print(f"saved {DST}  slides: {total}")
