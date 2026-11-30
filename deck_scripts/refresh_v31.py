"""v30 -> v31: swap pages 11/12/13 figures (colorbar ticks removed)."""
from pathlib import Path
from pptx import Presentation

HERE = Path("D:/12920/LGU/MDS 5115/pilot")
SRC = Path("D:/12920/LGU/MDS 5115/Restaurant_Final_Project_v30.pptx")
DST = Path("D:/12920/LGU/MDS 5115/Restaurant_Final_Project_v31.pptx")
prs = Presentation(SRC)

def swap_pic(sl, png):
    for s in [s for s in sl.shapes if s.shape_type == 13]:
        pos = (s.left, s.top, s.width, s.height)
        s._element.getparent().remove(s._element)
        sl.shapes.add_picture(str(HERE / png), *pos)
        return True
    return False

swap_pic(prs.slides[10], "figs_pages/figR1_visibility.png")
swap_pic(prs.slides[11], "figs_pages/figR2_model.png")
swap_pic(prs.slides[12], "figs_pages/figR3_envgap.png")
prs.save(DST)
print("saved", DST)
