"""v26 -> v27: page 11 figure -> 5-class visibility heatmap + updated notes."""
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Pt

HERE = Path("D:/12920/LGU/MDS 5115/pilot")
SRC = Path("D:/12920/LGU/MDS 5115/Restaurant_Final_Project_v26.pptx")
DST = Path("D:/12920/LGU/MDS 5115/Restaurant_Final_Project_v27.pptx")
long = pd.read_csv(HERE / "results_full" / "gaps_full.csv")
fitm = long[long.method.isin(["OLS", "Ridge", "LASSO", "EBM", "XGBoost"])]
xg = fitm[fitm.method == "XGBoost"].pivot_table(index="rho", columns="p_app",
                                                values="visibility", aggfunc="mean")
cellL = fitm[(fitm.method == "XGBoost") & (fitm.rho == 0.95) & (fitm.p_app == 0.1)]
xgb_cell_L = float(fitm[(fitm.method == "XGBoost") & (fitm.rho == 0.95)
                        & (fitm.p_app == 0.1)].L_app.mean())
cut = 100 * float(cellL.visibility.iloc[0]) / float(cellL.L_app.iloc[0])
vmed = fitm.groupby("method").visibility.median()

prs = Presentation(SRC)
sl = prs.slides[10]
for s in [s for s in sl.shapes if s.shape_type == 13]:
    pos = (s.left, s.top, s.width, s.height)
    s._element.getparent().remove(s._element)
    sl.shapes.add_picture(str(HERE / "figs_pages/figR1_visibility.png"), *pos)

def set_lines(shape, lines, size_pt):
    tf = shape.text_frame
    tf.clear()
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = p.add_run(); run.text = line
        run.font.size = Pt(size_pt)
        p.space_after = Pt(10)

by_id = {s.shape_id: s for s in sl.shapes}
set_lines(by_id[41], [
    f"– all five fitted classes share the shape: the gap grows with ρ and shrinks with "
    f"app share (median {vmed.min():.2f}–{vmed.max():.2f} min²)",
    f"– XGBoost at a 10% app share: {xg.loc[0.50, 0.1]:.1f} → {xg.loc[0.95, 0.1]:.1f} min²; "
    f"vanishes and slightly reverses at 90% ({xg.loc[0.95, 0.9]:.1f})",
    f"– worst cell (ρ 0.95, 10%): the full-state fit cuts app-only error {cut:.0f}% under "
    f"FCFS ({float(cellL.L_app.iloc[0]):.1f} → {float(cellL.L_app.iloc[0] - cellL.visibility.iloc[0]):.1f}), "
    f"{100 * float(xg.loc[0.95, 0.1]) / float(xgb_cell_L):.0f}% on average across policies",
    "– heuristics are omitted: they have no full-state counterpart, so the visibility "
    "gap is defined for fitted classes only",
    "– confirms hypothesis 1: ρ amplifies the value of hidden information",
], 11)
by_id[43].text_frame.paragraphs[0].runs[0].text = (
    "45 environments × 30 paths; each fitted class trained twice per environment "
    "(app-visible vs full-state features), tested on its 5 held-out paths.")
prs.save(DST)
print("saved", DST)
