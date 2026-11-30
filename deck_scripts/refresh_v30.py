"""v29 -> v30: swap page 11 figure to the two-scale visibility heatmap + notes."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Pt

HERE = Path("D:/12920/LGU/MDS 5115/pilot")
SRC = Path("D:/12920/LGU/MDS 5115/Restaurant_Final_Project_v29.pptx")
DST = Path("D:/12920/LGU/MDS 5115/Restaurant_Final_Project_v30.pptx")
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
    "– all five fitted classes share the shape: the gap grows with ρ and shrinks with "
    "app share (median 0.25–0.39 min²)",
    "– XGBoost at a 10% app share: 0.9 → 6.0 min²; vanishes and slightly reverses at "
    "90% (−3.2)",
    "– worst cell (ρ 0.95, 10%): the full-state fit cuts app-only error 55% under FCFS "
    "(42.3 → 18.8), 49% on average across policies",
    "– QLEN (bottom row, own color scale ×40): its full-state counterpart (N_all+1)/μ̂ "
    "goes NEGATIVE under priority — the FCFS formula is misled by the full queue",
    "– HistoryMean's gap is 0 by construction (no inputs); LES/HOL/RCS lack defined "
    "full-state variants under priority",
    "– confirms hypothesis 1 for the fitted classes: ρ amplifies the value of hidden "
    "information",
], 11)
prs.save(DST)
print("saved", DST)
