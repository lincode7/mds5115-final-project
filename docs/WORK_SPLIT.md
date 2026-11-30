# 实验矩阵分工 · 7 人（2026-11-30，v2：按环境块均衡）

> **实验矩阵 = 方法矩阵 × 数据矩阵**。前置环境就绪（`--smoke` 全链绿）。
> 分片执行已做**等价性验证**：池化片段 + 环境块片段 + `merge_fragments.py`
> 的结果与单机全跑逐数一致（< 1e-6）。
> 旧 parquet/结果作废（schema `v2-2026-11-30-les-fix`，脚本自动拦截）。
> LES vs LES_old 消融已移除——纯 issue 验证，不是实验。

## 为什么这样切（v1 教训）

v1 按**方法**切组，块与块差 6 倍（EBM/ANN 单方法 ~6h，线性族 ~1h）——单方法
的计算量不可拆，配平只能靠猜。v2 改按**数据环境**切：每个 env 的计算量天然
均匀（同样的行数、同样的方法清单），**均衡由结构保证**，不依赖估算。
唯一不能按 env 拆的是**池化拟合**（全环境 train 合并训练）——总量小
（~10 次重拟合 ≈ 1–1.5h），按方法分给各人当"池化责任"。

## 矩阵定义

- **数据矩阵**：8 策略 × 9 regime = **72 个数据环境**；每环境 30 path
  （20 train / 5 val / 5 test），warm-up 10k / 1k 标签，seed = 10000×env+path
  （全员 bit-identical，parquet 各自本地 `run_full.py` 重生成 ~1 min，不传文件）。
- **方法矩阵**：10 拟合方法 × 2 特征口径（app / full）+ 5 免拟合启发式。
- **实验单元 = (方法, 数据环境)**：20 train path 训练、5 val path 选型、
  5 test path 出 loss。总实验数 ≈ 1440 次训练 + 10 次池化拟合。

### 每个实验的交付（三件套，缺一不算完成）

1. **模型结构**：超参（`validation/best_params.json` 对应项或工厂默认）+ 特征口径
2. **loss**：该 cell 的 L_app / L_full / L_pooled（片段 CSV 行）
3. **验证通过结论**：val 选型完成、过拟合比在阈值内（kickoff 定，建议 ≤3）、
   对应 sim cell 守恒检查 OK

## 6+1 分工（每人总计算量 ≈ 1–1.5h，±30% 内）

### 阶段 A · 池化拟合（并行，按方法认领）

| # | 池化责任 | 估时 |
|---|---|---|
| 1 | OLS / Ridge / LASSO 的池化 + **`validate.py` 全量** | ~5 min + ~30 min |
| 2 | XGBoost + LightGBM 池化 | ~10 min |
| 3 | RandomForest + HGB 池化 | ~20 min |
| 4 | EBM 池化 | ~30 min |
| 5 | ANN 池化 | ~30 min |
| 6 | —（kNN 仅场景口径，无池化）→ 最先自由进入阶段 B | — |

### 阶段 B · 场景拟合（并行，按环境块认领——结构性均衡）

每人 12 个环境 × 全部方法 × 2 口径 ≈ 240 次训练，约 45–70 min：

| # | 环境块 |
|---|---|
| 1 | `--envs 0-11` |
| 2 | `--envs 12-23` |
| 3 | `--envs 24-35` |
| 4 | `--envs 36-47` |
| 5 | `--envs 48-59` |
| 6 | `--envs 60-71` + 稳健性（3-seed 子集 × 代表方法 Ridge/HGB）+ thresh b∈{3,8} / dine_protect k∈{2,5} 扫描的仿真生成 |

> 若扫描批准进正式矩阵：新增 env 由全员重切块（扩展 `--envs` 区间即可，机制不变）。

### #7 · 合并 + 4 gap + 报告（不跑拟合）

`merge_fragments.py` 两次（阶段 A 后、阶段 B 后）→ 计算 4 个 gap → 分析写报告：
visibility（L_app−L_full）/ model（L_app−L_HistoryMean）/ environment
（L_pooled−L_app）/ **policy**（L_scenario−L_FCFS，`analyze_policy.py`）。

## 统一命令（全员相同，只换参数；extras 人人都带，省心）

```bash
# M0：本地数据生成（每人，~1 min，bit-identical）
uv run python run_full.py

# 阶段 A（示例 = #2 的池化责任）
uv run --with xgboost --with interpret --with lightgbm python analyze_full.py \
    --pooled-only --methods XGBoost,LightGBM --tag r2
uv run python merge_fragments.py        # 池化片段集齐后（谁先空闲谁跑）

# 阶段 B（示例 = #2 的环境块）
uv run --with xgboost --with interpret --with lightgbm python analyze_full.py \
    --envs 12-23 --tag r2
uv run python merge_fragments.py

# #1 额外：uv run python validate.py
```

片段（`pooled_losses.<tag>.csv`、`gaps_full.<tag>.csv` 等小 CSV）提交到自己
分支并 PR；**阶段 B 开工前必须先合并阶段 A 的池化片段**（env 块要从
`pooled_losses.csv` 取 L_pooled，缺了会直接报错提示）。

## 阶段与报告章节

| 阶段 | 内容 | 谁 |
|---|---|---|
| M0（30 min） | 各自本地数据生成 + 认领 | 全员 |
| M1（~30–60 min） | 池化片段 + validate + merge | #1–#5，#7 盯合并 |
| M2（~1 h） | 环境块片段 + merge | #1–#6 |
| M3（1–2 天） | #7 算 4 gap + 报告结果章；方法学小节各人认领；**deck 刷新**——v32 里的数字是修复前（v1）产物，v2 合并后用 `deck_scripts/` 重刷结果页（单机工具，Xuanlin 执行） | 全员 |

报告小节（与池化责任挂钩——谁训练了该方法的池化模型谁写）：#2 GBDT 族小节、
#3 树族小节、#4 EBM 小节、#5 ANN 小节、#1 仿真/策略 + 验证协议 + Data &
Experiments、#6 稳健性与敏感性、#7 Introduction + Results（4 gap）+ 合稿。

## Kickoff 待定（3 个）

1. 最佳 policy 判据（纯 ΔL_app vs 预测+操作加权；#5 提案）
2. `busy_flag` 可见性审计——影响 visibility gap 口径（#7 牵头）
3. 过拟合阈值（建议 ratio ≤3；#1 按 validate 全量结果提数）

## 纪律

沿用 `AGENTS.md`：分支名 = GitHub 用户名；**变更前和 push 前都 rebase 到
origin/main**；test path 只碰一次；数字只生成不手打；每个实验交付三件套。
