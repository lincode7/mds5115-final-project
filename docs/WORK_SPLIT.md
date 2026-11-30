# 实验矩阵分工 · 7 人（2026-11-30）

> **状态（2026-11-30 晚）**：前置环境已就绪——`sim.py` 8 策略注册表（LES 修复 +
> prop / thresh / dine_protect）、`analyze_full.py` 15 方法、`validate.py`、
> `analyze_policy.py`、`--smoke` 全链验证通过（见根 README "2026-11-30 update"）。
> **旧 parquet/结果全部作废**（schema bump），勿引用。
> 本分工 = 剩余的**实验矩阵工作**：全量重跑 → 各维度分析 → 报告章节。

## 实验矩阵现状

- 环境：8 策略 × 9 regime（ρ ∈ {0.50, 0.90, 0.95} × p_app ∈ {0.10, 0.50, 0.90}）
  × 30 path（20/5/5），warm-up 10k / 1k 标签，seed = 10000×env+path
- 方法：6 启发式（含 LES_old 消融）+ 9 拟合类（OLS/Ridge/LASSO/XGBoost/EBM/
  RandomForest/ANN/HGB/kNN，LightGBM 随 `--with lightgbm` 启用）
- 待产出：`results_full/` v2（gaps_full、validation、policy_eval 三套衍生物）

## 分工总览（矩阵维度 → 负责人）

| # | 矩阵维度 | 具体工作 | 报告章节（本人主笔） |
|---|---|---|---|
| 1 | **运行矩阵** | 全量 `run_full.py` + `analyze_full.py`（含 lightgbm），守恒/never-stall 核验，分块与耗时记录，results_full v2 入库 | Data & Experiments：设计与运行 |
| 2 | **LES 消融矩阵** | `LES` vs `LES_old` 全量成对对比（启发式口径 + 作为拟合特征进线性/树模型的增量），修复后 `last_start_flag`/`since_last_event` 行为核验，特征文档 | Methodology：特征构建与 LES |
| 3 | **方法矩阵** | 15 方法全量结果表 + method_ranking/R4 解读；可选扩维：CatBoost / quantile GB（registry 加一个工厂函数即可） | Methodology：预测模型 + Results：方法对比 |
| 4 | **验证矩阵** | `validate.py` 全量（α 路径、GroupKFold 搜索、过拟合表、学习曲线）+ 结果解读（哪些方法过拟合、正则化收益多大） | Experiments：验证协议与结果 |
| 5 | **策略评估矩阵** | `analyze_policy.py` 全量 ΔL + 操作配对；**可选扩维**：thresh 的 b ∈ {3,5,8} / dine_protect 的 k ∈ {2,3,5} 参数扫描；ΔL 判据定夺（kickoff 决定②） | Results：策略评估与最佳 policy |
| 6 | **稳健性矩阵** | seed 扰动子集重跑（3 seeds × 代表 cell，量化 ±区间）、ρ=0.95 高方差警示、pooled-vs-specific 交叉核对 | Experiments：稳健性与敏感性 |
| 7 | **报告整合** | Introduction + Methodology 骨架 + 合稿定稿；图表管线（一切数字脚本生成自 CSV）；提交打包 | Introduction + 统稿 |

依赖关系：**#1 先行**（全量跑是其他人的输入），#2–#6 在 results_full v2 上并行，
#7 收口。

## 执行顺序

| 阶段 | 内容 | 谁 | 预估 |
|---|---|---|---|
| M1 全量重跑 | `run_full.py`（仿真 ~1 min）→ `analyze_full.py`（拟合 1–2 h，可 `--n-train/--n-val` 不变）；守恒检查必须全 OK（CHECK = 先解释） | #1 | 半天 |
| M2 并行分析 | #2–#6 各自消费 v2 产出自己的 CSV/图 + 解读；扩维改动走小 PR（各自分支） | #2–#6 | 1–2 天 |
| M3 报告 | #7 合稿；各人自审数字；定稿 | 全员 | 1–2 天 |

M1 命令（按 AGENTS.md 纪律：分支上做，push 前 rebase）：

```bash
uv run python run_full.py
uv run --with xgboost --with interpret --with lightgbm python analyze_full.py
uv run python validate.py
uv run python analyze_policy.py
```

## Kickoff 要定死的决定（环境就绪后剩 2 个 + 2 个新增）

1. ~~LES 可见定义~~ ✅ 已落地（可见事件流口径 + les_old 消融列）
2. **"最佳 policy" 判据**：纯 ΔL_app，还是预测 + 操作加权？（#5 提案，全组确认）
3. ~~新模型清单~~ ✅ 已落地 15 方法（#3 可再扩 CatBoost/quantile，走小 PR）
4. ~~运行预算~~ ✅ smoke 链 ~1.5 min，全量拟合 1–2 h（#1 实测后更新）
5. **新增**：`busy_flag` 可见性审计——"在制订单是否线上单"对 App 用户是否可观测？
   历史数据里该特征恒 0/恒 NaN 的问题不存在了，但口径要全组确认（影响
   visibility gap 定义；#2 牵头）
6. **新增**：thresh/dine_protect 参数扫描是否进正式矩阵（#5 估算拟合耗时后定）

## 纪律

全部沿用 `AGENTS.md`（分支名 = GitHub 用户名；**变更前和 push 前都 rebase 到
origin/main**；test path 只碰一次；数字只生成不手打；先 smoke 后全量）。
