# 实验矩阵分工 · 6+1 人（2026-12-03，v4：双 Track 独立闭环 + 6 人零同步并行）

> **实验矩阵 = 方法矩阵 × 数据矩阵**。前置环境就绪；旧结果作废（schema
> `v2-2026-11-30-les-fix`，脚本自动拦截）。
> v4 变化：
> 1. **每个实验环境严格闭环** `cv → best_params.json → fit → loss`（含 Ridge/LASSO
>    的 GroupKFold α 选型写入 `best_params`，`overfit` / 学习曲线均基于选出超参评估）；
> 2. **Pooled（Track A）与 Env-specific（Track B）完全解耦为 2 个独立 Track**：
>    Track B 不再依赖 `pooled_losses.csv` 或 Track A 的 `best_params`，**取消中间同步点**；
> 3. **6 人完全独立一次跑完各自片段**，最后统一 `merge_fragments.py` 一次汇总
>    （左连接算 `envgap`、重算 `summary_full.json`、深合并 `best_params`、硬覆盖门校验），
>    已做全链 smoke 等价性验证（与单机全跑数值差 < 1e-12，`best_params` 逐位一致）。

## 统一实验流程（双 Track 均走同一闭环）

```text
Track A（Pooled 全局环境，1.44M train 行，仅 app 特征；不可按 env 拆 → 按方法分人）：
  1. CV 选参   validate.py --pooled-only --methods <组> --tag <id>
               -> validation/best_params_pooled.<id>.json + cv_table_pooled / reg_paths_pooled
                  + overfit_pooled + learning_curves + figs.<id>/
  2. 拟合+评估 analyze_full.py --pooled-only --methods <组> --tag <id>
                  --params results_full/validation/best_params_pooled.<id>.json
               -> pooled_losses.<id>.csv (env, method, L_pooled)

Track B（Env-specific 72 个独立环境，每 env 20k train 行 × app/full 双口径 → 按 env 块分人）：
  1. CV 选参   validate.py --envs <块> --tag <id>          (每 env 独立 GroupKFold by path)
               -> validation/best_params_env.<id>.json + cv_table_env / reg_paths_env + overfit_env
  2. 拟合+评估 analyze_full.py --envs <块> --tag <id>
                  --params results_full/validation/best_params_env.<id>.json
               -> gaps_full.<id>.csv (L_app / L_full / visibility / model；L_pooled=NaN 等 merge 连接)

全部 6 人 PR 合并后，汇总一次：
  3. 汇总+门禁 merge_fragments.py
               -> 合并 pooled_losses.csv + gaps_full.csv + method_ranking.csv
                  + summary_full.json（从合并表精确重算）+ validation/*（含 best_params 深合并）
               -> 硬门禁：72×15 全覆盖、72×9 pooled 全覆盖、best_params 零冲突
  4. 策略评估  analyze_policy.py -> policy_eval/（第 4 个 gap：ΔL = L_scenario − L_FCFS）
```

**交付三件套**（缺一不算完成）：① 模型超参（`best_params_{pooled,env}.<id>.json`）
② test loss（`pooled_losses.<id>.csv` + `gaps_full.<id>.csv`）③ 过/欠拟合诊断
（`overfit_{pooled,env}.<id>.csv` + `learning_curves.<id>.csv`，过拟合比 ≤ 阈值 + 守恒 OK）。

## 矩阵与算力实测

- **数据矩阵**：8 策略 × 9 regime = **72 个数据环境**；每环境 30 path（20/5/5），
  warm-up 10k / 1k 标签，seed = `10_000 * env + path`（全员 bit-identical，各自本地
  `run_full.py` 重生成 ~15 s，不传 parquet）。
- **方法矩阵**：10 拟合方法（OLS / Ridge / LASSO / XGBoost / LightGBM / RandomForest /
  HGB / EBM / ANN / kNN，其中 kNN 仅 env-specific）× 2 特征口径（app / full）+ 5 启发式。
- **Track B 实测耗时**（真实规模单 env = 20k train，10 拟合方法全跑）：
  per-env CV（`--n-iter-env 6 --cv 3` + overfit）≈ **113 s/env**，拟合（app+full）≈ **27 s/env**，
  单人 12 个 env 合计约 **28 分钟**。

## 6+1 分工（6 人完全独立并行，无需等彼此）

> Track A 把 HGB 挪到 #1 与线性族打包，#3 单独跑 RandomForest、#4 单独跑 EBM、#5 单独跑 ANN，
> 避免旧版 #3/#4 过载；Track B 每人 12 个 env，**所有 Track B 命令统一带齐 3 个 extras**
> （`--with xgboost --with interpret --with lightgbm`），缺包会被 `merge_fragments.py` 覆盖门拦截。

| # | Track A（Pooled：CV → best_params → fit） | Track B（Env-specific：per-env CV → best_params → fit） | 额外产出 / 报告分工 |
|---|---|---|---|
| **1** | `OLS,Ridge,LASSO,HGB`（~10–15 min） | `--envs 0-11`（~28 min） | `add_qlen_fullstate.py`（~2 s）；仿真/策略 + 线性族 + 验证协议 |
| **2** | `XGBoost,LightGBM`（~15–25 min） | `--envs 12-23`（~28 min） | GBDT 族小节 |
| **3** | `RandomForest`（~30–45 min） | `--envs 24-35`（~28 min） | 树族小节 |
| **4** | `EBM`（~30–50 min） | `--envs 36-47`（~28 min） | EBM 小节 |
| **5** | `ANN`（~20–35 min） | `--envs 48-59`（~28 min） | ANN 小节 |
| **6** | 无 pooled（kNN 仅 env-specific） | `--envs 60-71`（~28 min） | 稳健性（3-seed 子集 × Ridge/HGB）+ thresh b / dine_protect k 扫描 |
| **7** | 不跑拟合：6 人 PR 齐后跑 `merge_fragments.py` → `analyze_policy.py` → 4 gap 分析 + 图表 + 合稿 | | Introduction + Results + 全文统稿 |

## 统一命令（每人独立一次跑完，换 `--methods` / `--envs` / `--tag` 即可）

```bash
# 0. 本地生成 v2 数据（每人，~15 s；如 PyPI 慢加 UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple）
uv run python run_full.py

# 设为快捷前缀（全员统一带齐 extras，确保 LightGBM/XGBoost/EBM 零缺失）
PY="uv run --with xgboost --with interpret --with lightgbm python"

# ===== 示例：#3（tag=r3，Track A=RandomForest，Track B=envs 24-35）=====
# Track A：Pooled CV -> best_params_pooled.r3.json -> pooled fit -> pooled_losses.r3.csv
$PY validate.py --pooled-only --methods RandomForest --tag r3
$PY analyze_full.py --pooled-only --methods RandomForest --tag r3 \
    --params results_full/validation/best_params_pooled.r3.json

# Track B：Per-env CV -> best_params_env.r3.json -> env fit -> gaps_full.r3.csv
$PY validate.py --envs 24-35 --tag r3
$PY analyze_full.py --envs 24-35 --tag r3 \
    --params results_full/validation/best_params_env.r3.json

# #1 额外跑一条 QLEN 全状态片段（~2 s，不依赖其他命令）：
uv run python add_qlen_fullstate.py
# #6 不跑 Track A（kNN 仅 env-specific，传 --pooled-only --methods kNN 会被脚本明确拒绝），只跑 Track B（--envs 60-71 --tag r6）。
```

### 全部 6 人合入 `main` 后，#7 一次性汇总

```bash
uv run python merge_fragments.py          # 硬校验 72×15 + 72×9 全覆盖、best_params 零冲突，重算 summary_full.json
uv run python analyze_policy.py           # 算第 4 个 gap（policy ΔL）+ 操作指标
uv run python make_figs_full.py
uv run python make_figs_pages.py
```

## 预期节奏

| 阶段 | 内容 | 时长 | 谁 |
|---|---|---|---|
| M0 | pull → `run_full.py` 生成 v2 数据 → 认领编号 | ~15 min | 全员 |
| M1 | **6 人完全独立并行**：各自本地一次跑完 Track A + Track B（零中间等待）→ 提交带 `<tag>` 片段 PR | ~45–80 min | #1–#6 独立并行 |
| M2 | 片段 PR 齐后 #7 跑 `merge_fragments.py` + `analyze_policy.py` + 出图 | ~5 min | #7 |
| M3 | 4 gap 结果分析；各人方法学小节；deck 刷新（单机，Xuanlin） | 1–2 天 | 全员 |

## Kickoff 待定（3 个）

1. 最佳 policy 判据（纯 ΔL_app vs 预测+操作加权；#5 提案）
2. `busy_flag` 可见性审计——影响 visibility gap 口径（#7 牵头）
3. 过拟合阈值（建议 ratio ≤3；#1 按 validate 全量结果提数）

## 纪律

沿用 `AGENTS.md`：分支名 = GitHub 用户名；**变更前和 push 前都 rebase 到
`origin/main`**；test path 只碰一次；数字只生成不手打；每个实验交付三件套。
