# MDS 5115 Final Project — Restaurant App-Order Ready-Time Prediction

Group 8, MDS 5115 (CUHKSZ, AY 2026–27 Term 1). Private collaboration repo.

We extend *Waiting Time Prediction with Invisible Customers* (Kerner, Roet-Green,
Senderovich, Shaposhnik & Yuan, 2025, M&SOM 27(5):1433–1448 — `docs/paper/`) from an
FCFS M/M/1 queue with partially visible customers to a restaurant kitchen serving two
streams: online (app, visible) and dine-in (invisible) orders. Each stream has its own
FIFO queue; the kitchen picks orders under a **window-capped priority** policy. The
prediction target is an app order's **ready time** (order-to-ready, including cooking),
estimated from **app-visible features only**. The original paper's closed forms rely on
FCFS and no longer apply — see `docs/final_project_simulation.md` (Chinese spec) for
the environment design and `docs/deck/` for the presentation deck (v32, shipped as
`Group_8-Restaurant_App_Order_Ready_Time_Predition.pptx`).

## Repo layout

Three pipeline stages, one entry point each (docs/WORK_SPLIT.md):
**stage 1 实验环境准备** (`run_full.py`) → **stage 2 跑实验** (`validate.py`
cv → best_params, then `analyze_full.py` fit → loss records, two independent
tracks) → **stage 3 gap 计算** (`merge_fragments.py`: every gap, once).

```
sim.py                  DES: dual Poisson streams, one non-preemptive Exp(1/mu) kitchen,
                        FCFS or window-capped priority; snapshot features at each app
                        order's arrival; asserts the spec's never-stall property
run_full.py             Stage 1. Grid runner with --scale presets: full (default,
                        72 env x 30 paths -> results_full/), pilot (12 paths ->
                        results/, deck's initial-results page), smoke (1 regime x
                        8 policies x 4 paths -> results_smoke/, pipeline check).
                        Seed = 10_000*env+path — bit-identical across machines
analyze.py              Pilot/deck analysis (HistoryMean / Ridge / HistGB) ->
                        results/ + figs/  (deck-era tooling, superseded for the
                        report by the stage-2/3 pipeline)
validate.py             Stage 2 (cv). Two-track GroupKFold validation ->
                        <res>/validation/: --pooled-only (Track A: one CV per
                        method on pooled rows -> best_params_pooled) and
                        --envs (Track B: per-environment CV -> best_params_env)
                        — every experiment env runs cv -> best_params -> fit ->
                        loss. Ridge/LASSO alpha IS their hyperparameter
                        (fold-MSE selection on train rows, written to
                        best_params); overfit tables & learning curves
                        evaluate the CV-selected params; per-runner
                        --methods/--tag fragments
analyze_full.py         Stage 2 (fit -> loss). 15 methods (5 heuristics + 10
                        fitted, scoped + pooled); two INDEPENDENT compute
                        tracks: --pooled-only/--methods (Track A) and --envs
                        (Track B, no Track A dependency); --params consumes
                        validate.py's best_params files (comma-separated,
                        auto-detected pooled-flat vs per-env-nested) so
                        training uses the searched configs. Writes
                        EXPERIMENT RECORDS only: (env, method, L_app, L_full)
                        — QLEN's full-state arm is computed natively; gaps are
                        never written here
merge_fragments.py      Stage 3 (gap 计算). Assembles the experiment records and
                        computes every cross-record quantity exactly once:
                        joins L_pooled (fitted from Track A records; heuristics
                        as closed forms from the parquet), visibility,
                        model, envgap, and the policy dL = L(scope, policy) −
                        L(scope, FCFS) with the n-weighted ops pairing
                        (dT_app/dT_dine, reject rate) and per-regime best
                        policy -> policy_eval/; plus method_ranking.csv,
                        summary_full.json (recomputed via
                        analyze_full.build_summary, never assembled from
                        fragment stats) and validation/best_params
                        deep-merge. HARD gates: 72x15 record coverage,
                        72x14 pooled coverage, best_params conflicts and missing
                        tunable CV params abort the merge (a forgotten --with
                        extra or missing CV entry can no longer poison
                        results). (Absorbed the former analyze_policy.py and
                        add_qlen_fullstate.py — both deleted.)
make_figs_full.py       Full-run figures
make_figs_pages.py      4 results-page charts (7.35x4.6, SymLogNorm heatmaps)
deck_scripts/           Deck-refresh scripts: the python-pptx provenance chain behind
                        every generated deck page (single-machine tooling, see
                        deck_scripts/README.md — experiment code never imports it)
docs/                   Paper PDF, presentation deck (final v32), simulation spec,
                        WORK_SPLIT.md (experiment matrix, 6+1-person split)
results/                Pilot outputs: path_stats.csv, gaps.csv, summary.json
results_full/           Full outputs: paths' records (gaps_full.csv),
                        pooled_losses.csv, method_ranking.csv, summary_full.json,
                        policy_eval/
figs/, figs_full/       Analysis figures (SVG/PNG; figs_full regenerates with v2)
figs_pages/             Deck-embedded result charts — provenance for shipped deck v32,
                        regenerated from v2 results at the deck refresh
```

Raw per-order trajectories (`results*/paths.parquet`, ≈80 MB pilot / ≈200 MB full)
are **not tracked** — regenerate them with `run_full.py --scale ...` (~15 s,
plus fit time for the analysis stage). Everything derived from them
(gaps, stats, summaries, figures) **is** tracked, so collaborators can read all results
without running anything.

## Environment guide — policies, models, validation, policy eval

**Schema:** `sim.SCHEMA` (`v2-2026-11-30-les-fix`) is written into
`path_stats.csv`; analysis scripts refuse files whose marker does not match —
regenerate with the runners before any analysis.

1. **Kitchen policy registry + 3 new policies** (dispatch in `sim.py::pick`):
   `prop` (proportional quota θ = arrival share), `thresh` (app admission control,
   reject arrivals while app queue ≥ b; platform circuit-breaker), `dine_protect`
   (serve dine-in first while its queue ≥ k, else FCFS). Window counters are gated
   to the capped family; `n_rejected_app` recorded in `path_stats.csv`.
   All `run_full.py --scale` grids carry 8 policies: FCFS, app/dine-cap7|3,
   prop-quota, app-thresh5, dine-protect3.
2. **Models — 15 methods**: fitted classes = OLS / Ridge / LASSO / XGBoost / EBM /
   RandomForest / ANN (scaled MLP) / HGB / kNN (scenario-only — pooled pairwise
   distances infeasible) / LightGBM (lazy: skipped with a note unless
   `--with lightgbm`), plus 5 closed-form heuristics. One computation
   path (`fit_method`).
3. **Validation** (`validate.py`, two tracks): Ridge/LASSO α paths, GroupKFold
   by path (train paths only, deterministic seed-0 subsample, per-method row
   caps) — Track A `--pooled-only` searches once per method on the pooled rows
   (best_params_pooled), Track B `--envs "0-11"` gives EVERY environment its own
   CV on its own 20 train paths (best_params_env) — the closed
   cv -> best_params -> fit -> loss loop per experiment env. Ridge/LASSO alpha
   is selected by fold MSE on train rows and written into best_params;
   over/underfit tables + learning curves evaluate the CV-selected params →
   `<res>/validation/`; both best_params files are REQUIRED by
   `analyze_full --params` (every tunable method — all fitted methods except
   OLS — must have a valid CV entry before any training starts; missing entries
   or omitted `--params` abort immediately with no fallback to pooled params or
   factory defaults). XGBoost keeps val-side early stopping at fit time; its
   SEARCH estimator drops early stopping (no eval_set inside cross-validation)
   and the n_estimators grid carries the length choice.
   CV folds run inner n_jobs=1 (under the search's n_jobs) so results are
   deterministic — no multi-threaded floating-point tie flips.
4. **Policy evaluation** (stage 3, inside `merge_fragments.py`): ΔL =
   L_scenario − L_FCFS per regime and scope, n-weighted operational pairing
   (dT_app / dT_dine vs the FCFS cell, app rejection rate), best policy per
   regime with ops columns alongside → `<res>/policy_eval/`. The FCFS baseline
   cell of a regime may live in any runner's env block, so the 4th gap can only
   be computed on the fully merged table — hence it lives in stage 3 with the
   other gaps. Criterion weighting (prediction only vs +operations) is a
   kickoff decision — WORK_SPLIT.md.
5. **Smoke scale**: `uv run python run_full.py --scale smoke` → `results_smoke/`
   (1×1×8 policies × 4 paths, seconds) — end-to-end pipeline check, never a
   source of report numbers; `analyze_full.py results_smoke --n-train 2 --n-val 1`
   etc. take a results dir + split overrides.
6. **Fragment mode for the compute-split runs** (docs/WORK_SPLIT.md): the two
   tracks run independently per runner, no intermediate sync —
   Track A: `validate.py --pooled-only --methods XGBoost,LightGBM --tag r2`
   then `analyze_full.py --pooled-only --methods XGBoost,LightGBM --tag r2
   --params results_full/validation/best_params_pooled.r2.json`
   → `pooled_losses.r2.csv`;
   Track B: `validate.py --envs 0-11 --tag r1` (per-env CV) then
   `analyze_full.py --envs 0-11 --tag r1
   --params results_full/validation/best_params_env.r1.json` →
   `gaps_full.r1.csv` records (L_app / L_full only). After all runners'
   PRs, stage 3 `merge_fragments.py` joins pooled into records and computes
   every gap (visibility / model / envgap / policy ΔL + ops pairing +
   best policy), recomputes summary_full.json via `build_summary`, deep-merges
   best_params, and enforces coverage/conflict gates. **Split-path equivalence
   verified**: 6-runner fragments + merge reproduce the single-machine run
   (best_params bit-identical; all losses < 1e-12).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (Python ≥ 3.12) — `uv run` resolves the
environment from `pyproject.toml` automatically.

```bash
# ---- stage 1 实验环境准备 (pick a scale) ----
uv run python run_full.py --scale full     # 72 env x 30 paths -> results_full/ (~15 s)
uv run python run_full.py --scale pilot    # 72 env x 12 paths -> results/ (deck page)
uv run python run_full.py --scale smoke    # pipeline check -> results_smoke/ (seconds)
# (PyPI direct was slow — use UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple)

# ---- stage 2 跑实验 (single machine = both tracks, no --tag) ----
# validation: two-track GroupKFold search -> best_params_{pooled,env}.json
uv run --with xgboost --with interpret --with lightgbm python validate.py
# fit -> loss records; training consumes the searched hyperparams (auto-detected)
uv run --with xgboost --with interpret --with lightgbm python analyze_full.py \
    --params results_full/validation/best_params_pooled.json,results_full/validation/best_params_env.json

# ---- stage 3 gap 计算 (every gap, once + policy eval + gates) ----
uv run python merge_fragments.py
uv run python make_figs_full.py
uv run python make_figs_pages.py
# pilot scale for the deck page: run_full.py --scale pilot && uv run python analyze.py
```

## Deck-refresh scripts (single-machine tooling)

`deck_scripts/` holds the python-pptx refreshers behind every generated page of the
deck chain (`Restaurant_Final_Project_v15 → v31`, then the user-edited `Group_8` file →
`v32`); the version-by-version chain is documented in `deck_scripts/README.md`. The
experiment pipeline (repo root) never writes to the deck and never imports these — the
only coupling is one-way: deck scripts read `results*/` CSV/JSON. They use **hardcoded
absolute paths** on one machine and chain version-to-version, so they will not run
as-is for collaborators — treat them as documentation of how the deck's result numbers
were produced. The deck shipped for the group lives at `docs/deck/` (currently v32).
Hand-edits made in PowerPoint are part of the chain: never rebuild from an older
version.

## Full run — v1 record (superseded; v2 = the 6+1-person matrix run in docs/WORK_SPLIT.md)

The v1 full-design outputs (45 envs, 5 policies, old schema) were
**purged on 2026-11-30** — every number below is a historical record of that era,
not current results. M1 (docs/WORK_SPLIT.md) regenerates `results_full/` with
15 methods × 8 policies × 72 environments via the fragment protocol. The shipped
deck (v32) carries v1-era numbers; a deck refresh via `deck_scripts/` is pending
until the v2 merge lands.

v1 configuration, for the record: `run_full.py` (45 env x 30 paths, 20/5/5,
warm-up 10k, 1k labels/path) + `analyze_full.py` (then 10 methods:
HistoryMean/QLEN/LES/HOL/RCS + OLS/Ridge/LASSO/EBM/XGBoost;
scenario-specific + pooled scopes) + `make_figs_full.py` +
`deck_scripts/refresh_slide_results.py` (refreshes deck slide 11 + restores the slide-3
method-class label).
Outputs: `results_full/` (paths.parquet 1.35M rows [gitignored], path_stats.csv,
gaps_full.csv, method_ranking.csv, summary_full.json), `figs_full/`.
Results section: pooled-scope heuristic env gaps (now native in `analyze_full.py`;
in v1 via the since-removed `compute_pooled_heuristics.py`; pooled HistoryMean
was catastrophic, median +44.5) +
`make_figs_pages.py` (4 charts at 7.35x4.6; all heatmaps over (rho x p_app) 9 columns,
SymLogNorm color (monotonic/lossless across decades); R3 = env-gap heatmap,
trained-scope methods only (5 fitted + HistoryMean) x (rho x p_app), scope-free
heuristics omitted; R1 rows = 5 fitted classes + QLEN with full-state counterpart
(N_all+1)/mu_hat - its gap goes NEGATIVE under priority (FCFS formula misled by the
full queue), L_full median 16.0 vs L_app 6.6) + `deck_scripts/build_results_pages.py`
(v23) + `deck_scripts/refresh_v27.py`/`deck_scripts/refresh_v28.py` (page-11 refresh)
-> v28 = one-figure-per-page
results slides 11-14 (visibility / model / environment / method ranking), 14 slides
total; footers renumbered to N/14. Known stale refs to fix in a later pass: slide 3
fitted list (OLS/Ridge/XGBoost, missing LASSO/EBM), slide 9 "8 prediction methods =
360 core evaluations" (now 10 methods / 450 + pooled), slide 10 banner "no outcomes
yet" (still stale; hypotheses H2/H3 rewritten in v24).
Deps: `uv run --with xgboost --with interpret python analyze_full.py` (PyPI direct was
slow - use UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple).
mu_hat is estimated from visible app service durations (C-B) of training paths.

## Pilot (reduced scale)

Pilot grid backing the deck's initial-results page, regenerated 2026-11-30 on the
fixed schema (8 policies × 9 regimes = 72 environments × **12 paths**, warm-up
**10,000** orders, **1,000** app labels per path, 8/2/2 split by path). Implements
`docs/final_project_simulation.md` + the deck's evaluation page. The pre-fix era
headline numbers (41/45 visibility counts etc.) are retired with the v1 record above.

## Headline pilot numbers (72 envs x 12 paths, regenerated 2026-11-30 on the fixed schema — directional)

- Conservation: FCFS overall mean T = 2.01 / 10.07 / 19.79 min vs M/M/1 theory
  2 / 10 / 20 at ρ = 0.50 / 0.90 / 0.95 — all within 1%.
- Visibility gap (HistGB): 66/72 environments > 0, median 0.6 min²; worst cell
  (ρ 0.95, 10% app) L_app 10789 vs L_full 9084 (−16%).
- Model gap: fitted beats History Mean in 67/72 environments (HistGB median
  −5.5); HistGB test MSE by ρ = 3.1 / 117 / 1211 min².
- Environment gap is **method- and policy-dependent**: pooling COSTS Ridge in
  70/72 environments (mean +33.2 min²) but HELPS boosted trees on average
  (mean −229.4 min², positive in only 48/72) — the extreme negatives come from
  the priority-policy cells, where a specific fit starves on its 20 train paths
  and the pooled model generalizes. Per-policy medians ≈ 0 for FCFS and the
  capped family, −0.8 for dine-protect3, +0.5 for app-thresh5.

## Caveats

- 2 test paths per environment (pilot): treat signs and orders of magnitude, not
  point estimates (the methodology doc's own warning about ρ ≥ 0.95 applies).
- Snapshot features exclude the arriving order (paper convention); LES/HOL use
  the deck's "+1 min cooking" constant (μ = 1).
- Full-state reference uses simulator state at A_i only (queues, in-service,
  window counters) — never future events, never the policy parameters.
