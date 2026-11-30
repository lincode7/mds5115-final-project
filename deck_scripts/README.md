# Deck-refresh scripts

python-pptx scripts that produced every generated page of the presentation deck.
**Single-machine tooling**: all `SRC` / `DST` / `HERE` paths are hardcoded to one
machine (`D:\12920\LGU\MDS 5115\...`), and each script chains one deck version to the
next — they will not run as-is for collaborators. Treat this folder as the provenance
record of how the deck's result numbers and figures got into the slides (numbers are
read from `results*/` CSV/JSON — never hand-typed into the deck).

Run pattern (from the repo root, python-pptx is not in `pyproject.toml`):

```bash
uv run --with python-pptx python deck_scripts/<script>.py
```

## Version chain

| script | input → output | what it does |
|---|---|---|
| `build_slide.py` | v17 + v15 → v20 | appends the pilot initial-results slide (three-gap panels cloned from the v15 furniture), renumbers footers; numbers from `results/summary.json` + `results/gaps.csv` |
| `refresh_slide_results.py` | v21 → v22 | refreshes slide 11 with full-design results, keeps all hand edits; from `results_full/gaps_full.csv` |
| `build_results_pages.py` | v22 → v23 | one-figure-per-page results section (slides 11–14: visibility / model / environment / method ranking) |
| `refresh_v24.py` | v23 → v24 | rewrites slide-10 hypotheses H2/H3, swaps pages 12/13 to all-method heatmaps, extends page-13 notes |
| `refresh_v27.py` | v26 → v27 | page-11 figure → 5-class visibility heatmap + updated notes |
| `refresh_v28.py` | v27 → v28 | page-11 notes updated for the QLEN full-state row |
| `refresh_v29.py` | v28 → v29 | swaps pages 11/12/13 figures to symlog-mapped heatmaps |
| `refresh_v30.py` | v29 → v30 | page-11 figure → two-scale visibility heatmap + notes |
| `refresh_v31.py` | v30 → v31 | swaps pages 11/12/13 figures (colorbar ticks removed) |
| `refresh_v32.py` | `Group_8-…` (user-edited) → v32 | replaces slides 12/13 charts with the colorbar-tick-free `figR2/figR3`; reads the Group_8 file, never writes to it |

## Rules

- The chain has **hand-edit gaps** with no script (v20→v21, v24→v26, and the 13:57
  edits inside the Group_8 file): those were made directly in PowerPoint and are part
  of the lineage. **Never rebuild from an older version** — rebuilds already lost
  v19's hand edits once; always chain from the latest file.
- The deck shipped for the group lives at `docs/deck/` (currently v32, built by
  `refresh_v32.py` on top of the user-edited Group_8 file).
