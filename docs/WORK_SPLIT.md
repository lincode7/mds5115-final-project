# 实验矩阵分工 · 6+1 人（2026-12-03，v5：三阶段脚本架构 + 双 Track 独立闭环）

> **实验矩阵 = 方法矩阵 × 数据矩阵**。前置环境就绪；旧结果作废（schema
> `v2-2026-11-30-les-fix`，脚本自动拦截）。
> v5 变化（脚本设计对齐三阶段，无残留）：
> 1. **每个实验环境严格闭环** `cv → best_params.json → fit → loss`（含 Ridge/LASSO
>    的 GroupKFold α 选型写入 `best_params`，`overfit` / 学习曲线均基于选出超参评估）；
> 2. **Pooled（Track A）与 Env-specific（Track B）完全解耦为 2 个独立 Track**：
>    Track B 不依赖 `pooled_losses.csv` 或 Track A 的 `best_params`，**取消中间同步点**；
> 3. **记录纯度**：实验 = (env, method)，app/full 是同一实验的两种数据口径；
>    **片段 = 实验记录 (env × method)，只交付自身事实 L_app / L_full**，
>    不复制其他实验的产出；
> 4. **6 人完全独立一次跑完各自片段**，最后统一 `merge_fragments.py` 一次汇总
>    （已做全链 smoke 等价性验证：与单机全跑数值差 < 1e-12，`best_params` 逐位一致）。

## 三阶段脚本架构（每阶段一个入口，职责互斥）

```
阶段 1  实验环境准备   run_full.py --scale {full|pilot|smoke}
阶段 2  跑实验         validate.py（cv → best_params）+ analyze_full.py（fit → loss 记录）
阶段 3  gap 计算       merge_fragments.py（全部 4 个 gap 各算一次 + 策略评估 + 门禁）
```

- **阶段 1**：`run_full.py` 是唯一仿真入口，规模是参数（full 30 path /
  pilot 12 path 供 deck 初页 / smoke 4 path 自检）；`run_pilot.py` 已并入删除。
- **阶段 2**：实验 = (env, method)，app/full 是同一实验的两种数据口径；
  `analyze_full` 只写实验记录（L_app / L_full；QLEN 的 full-state 臂原生计算）。
- **阶段 3**：`merge_fragments.py` 是所有跨实验量的**唯一计算点**——
  L_pooled 连接（fitted 来自 Track A 记录，启发式为闭式、由 merge 从 parquet 直接算）、
  visibility = L_app − L_full、model = L_app − HistoryMean 记录的 L_app、
  envgap = L_pooled − L_app、policy ΔL = L(scope, policy) − L(scope, FCFS)
  （含 path_stats 的运营配对 dT_app/dT_dine、reject_rate、per-regime best policy
  → `policy_eval/`）+ method_ranking + summary_full.json + 硬门禁。
  原 `analyze_policy.py` / `add_qlen_fullstate.py` 已分别并入阶段 3 / 阶段 2，删除。

## 统一实验流程（双 Track 均走同一闭环）

```
阶段 1（每人本地，~15 s）：
  uv run python run_full.py                      # full 规模数据（各自生成，bit-identical）

阶段 2（6 人完全独立并行，示例 = #3）：
  # Track A：pooled CV -> best_params_pooled.r3.json -> pooled fit -> pooled_losses.r3.csv
  $PY validate.py --pooled-only --methods RandomForest --tag r3
  $PY analyze_full.py --pooled-only --methods RandomForest --tag r3 \
      --params results_full/validation/best_params_pooled.r3.json
  # Track B：per-env CV -> best_params_env.r3.json -> env fit -> gaps_full.r3.csv
  $PY validate.py --envs 24-35 --tag r3
  $PY analyze_full.py --envs 24-35 --tag r3 \
      --params results_full/validation/best_params_env.r3.json

阶段 3（6 人 PR 齐后 #7 一次跑完，全部跨实验量只在这里算一次）：
  uv run python merge_fragments.py
      # 连接 L_pooled + 计算 visibility/model/envgap/policy ΔL + 运营配对 + best policy
      # + method_ranking.csv + summary_full.json（从合并表精确重算）
      # + 硬门禁：72×15 记录全覆盖、72×14 pooled 全覆盖、best_params 零冲突且全部可调参模型 CV 参数齐备（analyze_full 训练前同样硬拦截缺参，除 OLS 外不允许回退默认参数）
  uv run python make_figs_full.py && uv run python make_figs_pages.py   # 图表
```

**交付三件套**（缺一不算完成）：① 模型超参（`best_params_{pooled,env}.<id>.json`）
② test loss 记录（`pooled_losses.<id>.csv` + `gaps_full.<id>.csv`）③ 过/欠拟合诊断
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
> 避免旧版 #3/#4 过载；Track B 每人 12 个 env，**所有阶段 2 命令统一带齐 3 个 extras**
> （`--with xgboost --with interpret --with lightgbm`），缺包会被覆盖门拦截。

| # | Track A（Pooled：CV → best_params → fit） | Track B（Env-specific：per-env CV → best_params → fit） | 额外产出 / 报告分工 |
|---|---|---|---|
| **1** | `OLS,Ridge,LASSO,HGB`（~10–15 min） | `--envs 0-11`（~28 min） | 仿真/策略 + 线性族 + 验证协议 |
| **2** | `XGBoost,LightGBM`（~15–25 min） | `--envs 12-23`（~28 min） | GBDT 族小节 |
| **3** | `RandomForest`（~30–45 min） | `--envs 24-35`（~28 min） | 树族小节 |
| **4** | `EBM`（~30–50 min） | `--envs 36-47`（~28 min） | EBM 小节 |
| **5** | `ANN`（~20–35 min） | `--envs 48-59`（~28 min） | ANN 小节 |
| **6** | 无 pooled（kNN 仅 env-specific） | `--envs 60-71`（~28 min） | 稳健性（3-seed 子集 × Ridge/HGB）+ thresh b / dine_protect k 扫描 |
| **7** | 不跑拟合：6 人 PR 齐后跑阶段 3（`merge_fragments.py`：gap 计算 + 策略评估 + 门禁）→ 4 gap 分析 + 图表 + 合稿 | | Introduction + Results + 全文统稿 |

## 预期节奏

| 阶段 | 内容 | 时长 | 谁 |
|---|---|---|---|
| M0 | pull → `run_full.py` 生成 v2 数据 → 认领编号 | ~15 min | 全员 |
| M1 | **6 人完全独立并行**：各自本地一次跑完 Track A + Track B（零中间等待）→ 提交带 `<tag>` 片段 PR | ~45–80 min | #1–#6 独立并行 |
| M2 | 片段 PR 齐后 #7 跑 `merge_fragments.py`（gap 计算 + 策略评估）+ 出图 | ~5 min | #7 |
| M3 | 4 gap 结果分析；各人方法学小节；deck 刷新（单机，Xuanlin） | 1–2 天 | 全员 |

## Kickoff 待定（3 个）

1. 最佳 policy 判据（纯 ΔL_app vs 预测+操作加权；#5 提案）
2. `busy_flag` 可见性审计——影响 visibility gap 口径（#7 牵头）
3. 过拟合阈值（建议 ratio ≤3；#1 按 validate 全量结果提数）

## 纪律

沿用 `AGENTS.md`：分支名 = GitHub 用户名；**变更前和 push 前都 rebase 到
`origin/main`**；test path 只碰一次；数字只生成不手打；每个实验交付三件套。
