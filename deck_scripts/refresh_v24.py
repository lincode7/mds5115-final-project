"""v23 -> v24: rewrite slide-10 hypotheses H2/H3, swap pages 12/13 figures to the
all-method heatmaps, extend page 13 notes.  Chained from v23 (keeps hand edits).
"""
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt

HERE = Path(__file__).parent
SRC = Path(r"D:\12920\LGU\MDS 5115\Restaurant_Final_Project_v23.pptx")
DST = Path(r"D:\12920\LGU\MDS 5115\Restaurant_Final_Project_v24.pptx")

long = pd.read_csv(HERE / "results_full" / "gaps_full.csv")
hm_env = float(long[long.method == "HistoryMean"].envgap.median())

prs = Presentation(SRC)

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

# slide 10: hypothesis rewrites
s10 = {s.shape_id: s for s in prs.slides[9].shapes}
set_text(s10[41], "App-only error decreases as p_app rises — the visibility gap narrows; "
                  "compare History Mean with ALL-based OLS, Ridge and XGBoost.")
set_text(s10[44], "The priority rule redistributes waiting: versus FCFS, channel C's mean "
                  "and P95 fall while the other channel's rise.")

# page 12 (index 11): swap figure to all-method model-gap heatmap
def swap_pic(sl, png):
    for s in [s for s in sl.shapes if s.shape_type == 13]:
        pos = (s.left, s.top, s.width, s.height)
        s._element.getparent().remove(s._element)
        sl.shapes.add_picture(str(HERE / png), *pos)
        return True
    return False

swap_pic(prs.slides[11], "figs_pages/figR2_model.png")

# page 13 (index 12): swap figure + extend notes with the all-method picture
xgb_m = long[long.method == "XGBoost"]
xgb_med, xgb_mean = float(xgb_m.envgap.median()), float(xgb_m.envgap.mean())
sl13 = prs.slides[12]
swap_pic(sl13, "figs_pages/figR3_envgap.png")
by13 = {s.shape_id: s for s in sl13.shapes}
set_lines(by13[41], [
    "– linear classes (OLS/Ridge/LASSO): the pooled fit loses in 45/45 environments, "
    f"median +{long[long.method.isin(['OLS','Ridge','LASSO'])].envgap.median():.1f} min²",
    f"– pooled History Mean is catastrophic: median +{hm_env:.1f} — one average wait "
    "fits no environment",
    "– scope-free heuristics (LES/HOL/RCS) sit at ~0 by construction; only μ̂ pools",
    f"– XGBoost: median +{xgb_med:.2f}, mean {xgb_mean:.1f} — the pooled fit wins "
    "on average (900 training paths)",
    "– ship one XGBoost or EBM model; linear fits need per-environment training",
], 11)

prs.save(DST)
print("saved", DST)
