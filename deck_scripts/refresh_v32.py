"""Group_8 deck (latest, user-edited 2026-11-30 13:57) -> v32:
slide 12/13 chart figures regenerated without colorbar ticks.
Reads the user's Group_8 file, never writes to it."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Emu

HERE = Path("D:/12920/LGU/MDS 5115/pilot")
SRC = Path("D:/12920/LGU/MDS 5115/Group_8-Restaurant_App_Order_Ready_Time_Predition.pptx")
DST = Path("D:/12920/LGU/MDS 5115/Restaurant_Final_Project_v32.pptx")
CHART_W = 7.35  # inches — the results-page charts are the only pictures this wide

prs = Presentation(SRC)
print(f"source has {len(prs.slides)} slides")

for slide_idx, png in ((12, "figR2_model.png"), (13, "figR3_envgap.png")):
    sl = prs.slides[slide_idx - 1]
    charts = [s for s in sl.shapes if s.shape_type == 13
              and round(Emu(s.width).inches, 2) == CHART_W]
    assert len(charts) == 1, f"slide {slide_idx}: expected 1 chart picture, got {len(charts)}"
    s = charts[0]
    pos = (s.left, s.top, s.width, s.height)
    s._element.getparent().remove(s._element)
    sl.shapes.add_picture(str(HERE / "figs_pages" / png), *pos)
    print(f"slide {slide_idx}: replaced with {png}")

prs.save(DST)
print("saved", DST)
