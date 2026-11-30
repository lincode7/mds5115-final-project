"""Build v18: append the initial-results slide (cloned furniture from the v15
pilot page) to v17 and renumber footers.  Three panels = the three gaps of
slide 4 (visibility / model / environment); every caption number is generated
from results/summary.json and results/gaps.csv - never hand-typed.
"""
import copy, json, re
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Inches

HERE = Path(__file__).parent
SRC = Path(r"D:\12920\LGU\MDS 5115\Restaurant_Final_Project_v17.pptx")
V15 = Path(r"D:\12920\LGU\MDS 5115\Restaurant_Final_Project_v15.pptx")
DST = Path(r"D:\12920\LGU\MDS 5115\Restaurant_Final_Project_v20.pptx")

s = json.loads((HERE / "results" / "summary.json").read_text())
g = pd.read_csv(HERE / "results" / "gaps.csv")

# ---- generated numbers ----
vis = s["visibility_histgb_by_rho_papp"]
cell = g.groupby(["rho", "p_app"])[["L_app_histgb", "L_full_histgb"]].mean()
L_app_w, L_full_w = cell.loc[(0.95, 0.1)]
cut_pct = 100 * (1 - L_full_w / L_app_w)
rmed = s["env_ridge_median_by_policy"]
rmin, rmax = min(rmed.values()), max(rmed.values())
cellg = g.groupby("rho")[["L_histmean", "L_app_ridge", "L_app_histgb"]].mean()
mgap = cellg["L_app_ridge"] - cellg["L_histmean"]          # slide-4 model gap (negative)
neg_r = int((g.L_app_ridge < g.L_histmean).sum())
neg_h = int((g.L_app_histgb < g.L_histmean).sum())
cap = (
    f"Left: visibility gap climbs from {vis['0.5']['0.1']:.1f} to {vis['0.95']['0.1']:.1f} min² "
    f"as ρ goes 0.50 → 0.95 at a fixed 10% app share, and vanishes once the app share "
    f"reaches 90%; in the worst cell (ρ 0.95, 10%) the full-state fit cuts "
    f"app-only error {cut_pct:.0f}% ({L_app_w:.1f}→{L_full_w:.1f}). "
    f"Middle: model gap (fitted − History Mean) is negative in {neg_r}/45 linear and "
    f"{neg_h}/45 boosted fits, widening with load (mean {mgap[0.50]:.1f} min² at ρ 0.50, "
    f"{mgap[0.95]:.0f} min² at 0.95); linear currently edges boosting. "
    f"Right: pooling costs a linear fit in {s['env_ridge_pos']}/45 "
    f"(median +{rmin:.1f}…+{rmax:.1f} min²); boosted trees recover it (median ≈ 0)."
)
TEXTS = {
    3:  "Initial results: the three gaps at pilot scale",
    36: "Same protocol as the evaluation page: 45 environments × 12 paths, "
        "1,000 labels per path, 8/2/2 split by path.",
    37: "Hidden load costs most at high ρ",
    39: "Fitted beats the naive baseline",
    101: "Pooling cost is method-dependent",
    41: cap,
    43: "Pilot scale, 2 test paths per environment — read signs and orders of magnitude, "
        "not point estimates. Simulation, features and fits: pilot/.",
}
PANEL_X = (0.61, 4.66, 8.71)
HEAD_X = (0.69, 4.74, 8.79)
FIGS = [("figs/figA_visibility.png", 0), ("figs/figC_model.png", 1), ("figs/figB_envgap.png", 2)]

prs = Presentation(SRC)
v15 = Presentation(V15)
src_sl = v15.slides[10]

layout = next(l for l in prs.slide_layouts
              if l.part.partname == src_sl.slide_layout.part.partname)
new_sl = prs.slides.add_slide(layout)
PH = "{http://schemas.openxmlformats.org/presentationml/2006/main}ph"
for sp in list(new_sl.shapes):
    if sp._element.find(f".//{PH}") is not None:
        sp._element.getparent().remove(sp._element)

# clone furniture except the two old pictures (ids 38/42)
for shp in src_sl.shapes:
    if shp.shape_id in (38, 42):
        continue
    new_sl.shapes._spTree.append(copy.deepcopy(shp._element))

# third header: clone id=39, renumber to 101, move right
hdr = by_id0 = {sh.shape_id: sh for sh in new_sl.shapes}
third = copy.deepcopy(hdr[39]._element)
cnv = third.find(".//{http://schemas.openxmlformats.org/presentationml/2006/main}cNvPr")
cnv.set("id", "101"); cnv.set("name", "TextBox header-mid-clone")
new_sl.shapes._spTree.append(third)

by_id = {sh.shape_id: sh for sh in new_sl.shapes}
for sid, hx in ((37, HEAD_X[0]), (39, HEAD_X[1]), (101, HEAD_X[2])):
    by_id[sid].left = Inches(hx)
    by_id[sid].width = Inches(3.95)
by_id[41].height = Inches(0.76)

for fname, k in FIGS:
    new_sl.shapes.add_picture(str(HERE / fname), Inches(PANEL_X[k]),
                              Inches(2.36), Inches(3.95), Inches(3.44))

def set_text(shape, txt):
    p = shape.text_frame.paragraphs[0]
    runs = p.runs
    if not runs:
        shape.text_frame.text = txt
        return
    runs[0].text = txt
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    for extra in shape.text_frame.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)

for sid, txt in TEXTS.items():
    set_text(by_id[sid], txt)
from pptx.util import Pt as _Pt
by_id[41].text_frame.paragraphs[0].runs[0].font.size = _Pt(9)   # keep caption inside the strip

SLIDE10_TEXTS = {
    39: "P95 and held-out MSE rise with ρ; ρ also amplifies hidden information's "
        "value — visibility gap widens.",
}
s10 = by_id_sl10 = {sh.shape_id: sh for sh in prs.slides[9].shapes}
for sid, txt in SLIDE10_TEXTS.items():
    set_text(s10[sid], txt)


# renumber footers: "N / 10" -> "N / 11" everywhere
pat = re.compile(r"^(\d+) / 10$")
for i, sl in enumerate(prs.slides, start=1):
    for sh in sl.shapes:
        if sh.has_text_frame and pat.match(sh.text_frame.text.strip()):
            sh.text_frame.paragraphs[0].runs[0].text = f"{i} / 11"

prs.save(DST)
print("saved", DST, "slides:", len(prs.slides))
print("caption:", cap)
