# 实验矩阵分工 · 7 人（2026-11-30，v3：统一实验流程 + 按环境块均衡）

> **实验矩阵 = 方法矩阵 × 数据矩阵**。前置环境就绪；分片执行已做等价性验证
> （< 1e-6）；旧结果作废（schema `v2-2026-11-30-les-fix`，脚本自动拦截）。
> v3 变化：**validate 从 #1 的附带任务改为每个 runner 自己方法组的内建流程**——
> 每个实验统一走"CV 选参 → 训练 → test 评估 → 曲线查欠/过拟合"，CV 选出的
> 超参通过 `analyze_full --params` 真实进入训练（闭环已 smoke 验证）。

## 统一实验流程（每个实验 = 方法 m × 数据环境 e，全员一致）

```
1. 训练      analyze_full --envs <块> --params validation/best_params.json
             · 超参来源 = 本方法组的 GroupKFold 随机搜索（validate.py 产出）
             · Ridge/LASSO 的正则化选型 = α 路径（fit_linear，validate.py 产出）
             · CR 门（PR review）：写明用的哪组超参、来源是搜索还是 α 路径
2. test 评估 L_app / L_full / L_pooled 写进 gaps 片段（test path 只碰这一次）
3. 曲线检查  overfit.csv（train resubstitution vs val 的差与比值）+
             learning_curves.csv（学习曲线趋势）→ 欠/过拟合判定
```

**交付三件套**（缺一不算完成）：①模型结构（best_params 项或 α 值 + 特征口径）
②loss（片段行）③验证通过结论（过拟合比 ≤ 阈值 [kickoff 定，建议 ≤3] + 守恒 OK）。

## 矩阵定义

- **数据矩阵**：8 策略 × 9 regime = **72 个数据环境**；每环境 30 path
  （20/5/5），warm-up 10k / 1k 标签，seed = 10000×env+path（全员 bit-identical，
  各自本地 `run_full.py` 重生成 ~1 min，不传文件）。
- **方法矩阵**：10 拟合方法 × 2 特征口径（app / full）+ 5 免拟合启发式。
- 总实验 ≈ 1440 次训练 + 10 次池化拟合（池化不能按 env 拆 → 按方法分人）。

## 6+1 分工（每人 ≈ 1.5–2h 计算 + 验证流程）

| # | 池化责任（阶段 A） | 验证责任（阶段 A，各管各的组） | 环境块（阶段 B） |
|---|---|---|---|
| 1 | OLS/Ridge/LASSO 池化（~5 min） | 线性族 α 路径（reg_paths） | `--envs 0-11` |
| 2 | XGBoost + LightGBM 池化（~10 min） | XGB/LGBM 搜索网格 | `--envs 12-23` |
| 3 | RandomForest + HGB 池化（~20 min） | RF/HGB 搜索网格 | `--envs 24-35` |
| 4 | EBM 池化（~30 min） | EBM 搜索网格 | `--envs 36-47` |
| 5 | ANN 池化（~30 min） | ANN 搜索网格 | `--envs 48-59` |
| 6 | —（kNN 无池化） | kNN 搜索网格 + **稳健性**（3-seed 子集 × Ridge/HGB）+ thresh b / dine_protect k 扫描仿真 | `--envs 60-71` |
| 7 | 不跑拟合：两次 merge → **4 gap**（visibility / model / environment / policy）→ 分析写报告 | | |

> 报告小节与池化+验证责任挂钩：#2 GBDT 族、#3 树族、#4 EBM、#5 ANN、
> #1 仿真/策略 + 线性族 + 验证协议、#6 稳健性、#7 Introduction + Results + 合稿。

## 统一命令（换参数不换命令）

```bash
# M0：本地数据生成（每人，~1 min）
uv run python run_full.py

# 阶段 A（示例 = #3）：池化片段 + 自己方法组的验证
uv run --with xgboost --with interpret --with lightgbm python analyze_full.py \
    --pooled-only --methods RandomForest,HGB --tag r3
uv run python validate.py --methods RandomForest,HGB --tag v_r3 \
    --max-rows 150000 --n-iter 15
# extras 规则：validate 只在方法组含 XGBoost/LightGBM/EBM 时需要对应
# --with（#2 加 --with xgboost --with lightgbm，#4 加 --with interpret）；
# 纯 sklearn 方法组（#1/#3/#5/#6）不用。
uv run python merge_fragments.py        # 片段集齐后（谁先空闲谁跑；merge 会汇总
                                        # best_params → 全员阶段 B 的 --params 输入）

# 阶段 B（示例 = #3）：环境块，训练吃 CV 选出的超参
uv run --with xgboost --with interpret --with lightgbm python analyze_full.py \
    --envs 24-35 --tag r3 --params results_full/validation/best_params.json

# #1 阶段 B 前追加 QLEN 全状态片段：uv run python add_qlen_fullstate.py
```

线性族的正则化：`validate.py --methods Ridge,LASSO` 产出 α 路径
（`reg_paths`），`fit_linear` 在 val 上选 α——这就是线性族的"CV 选超参 + 正则化"，
不另走搜索网格。OLS 无可选参数。

## 预期节奏

| 阶段 | 内容 | 时长 | 谁 |
|---|---|---|---|
| M0 | pull → 本地数据生成 → 认领 | ~30 min | 全员 |
| M1 | 阶段 A：池化片段 + 自己组的 validate（搜索/α 路径/学习曲线）→ **merge（产出 best_params.json）** | ~30–60 min | #1–#6 并行，#7 盯 merge |
| M2 | 阶段 B：环境块 `--params` 训练 → gaps 片段 → merge | ~1 h | #1–#6 并行 |
| M3 | #7 算 4 gap + 结果分析；各人方法学小节；deck 刷新（单机，Xuanlin） | 1–2 天 | 全员 |

每个 PR 过 CR 门：三件套齐 + 超参来源写清 + 片段能被 merge。M2 开工的硬前置：
**阶段 A 的池化片段与 best_params 已合并**（env 块缺 `pooled_losses.csv` 会拒绝启动）。

## Kickoff 待定（3 个）

1. 最佳 policy 判据（纯 ΔL_app vs 预测+操作加权；#5 提案）
2. `busy_flag` 可见性审计——影响 visibility gap 口径（#7 牵头）
3. 过拟合阈值（建议 ratio ≤3；#1 按 validate 全量结果提数）

## 纪律

沿用 `AGENTS.md`：分支名 = GitHub 用户名；**变更前和 push 前都 rebase 到
origin/main**；test path 只碰一次；数字只生成不手打；每个实验交付三件套。
