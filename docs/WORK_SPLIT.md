# 期末项目剩余工作 · 7 人分工（2026-11-30）

> **状态更新（2026-11-30 晚）**：模块 1–5 的技术核心已落地（LES 修复 + 策略注册表
> + 3 新策略、15 方法、validate.py、analyze_policy.py、smoke 模式），见根 README
> "2026-11-30 update"。剩余 = **全量矩阵重跑**（模块 6，schema 已变，必须重新生成）
> + 各自的报告章节。旧 parquet/结果全部作废，勿再引用。

背景：pilot + full run（visibility / model / environment 三 gap）已完成入库（见根
README 与 `results*/`）。剩余工作 = 下列**实验变更** + **实验报告**
（Introduction / Methodology / Data & Experiments / Results）。

## 分工总览

| # | 模块 | 主产出 | 报告子章节（本人主笔） |
|---|---|---|---|
| 1 | 仿真策略扩展（上游） | 策略注册表 + 3–5 个贴近真实餐厅经营的新策略 | Methodology：仿真环境与策略集 |
| 2 | LES 建模问题 + 特征审计 | LES 修复 + 新旧成对消融 | Methodology：特征构建（LES/可见性口径） |
| 3 | 模型扩展 | RF / ANN / 其他模型注册进 `analyze_full.py` | Methodology：预测模型 |
| 4 | 验证模块 | 正则化路径 / CV 超参搜索 / 过拟合-欠拟合分析 | Experiments：验证协议与结果 |
| 5 | 策略评估 | ΔL = L_scenario − L_FCFS + 最佳 policy 结论 | Results：策略评估 |
| 6 | 实验矩阵运行与结果工程 | results_full v2 + 全套图 + 一致性检查 | Data & Experiments 主笔 |
| 7 | 报告主编 | Introduction + 框架 + 合稿定稿 | Introduction + 汇总编辑 |

每人：做自己的模块 + 主笔对应报告子章节；成员 7 合稿。认领按"谁最熟哪块"调整。

## 具体任务

### 1 · 仿真策略扩展（上游，最先开工）
- **扩展点**：`sim.py::pick(t)`（出单决策）+ `policy_label()`。把 `(c, s_count)` 硬编码
  改成**策略注册表**（名称 → pick 函数 + 参数），新策略不动事件主循环。
- 现有 5 策略：FCFS、app-cap7/10、app-cap3/10、dine-cap7/10、dine-cap3/10
  （θ=0.6/0.4、S=10 固定，`sim.py` 顶部常量）。
- **建议新增（贴近真实经营，选 3–5 个）**：
  - 分时段优先 θ(t)：高峰保堂食、平峰保线上（对应餐厅高峰出餐压力）
  - 准入门槛：线上等待队列 > b 就停止接单（平台 promise 上限 / 超载熔断）
  - 按到达占比的比例服务：配额轮转 θ = p_app（窗口计数的平滑版）
  - 线上类内最长等待优先：替代类内 FIFO（"久等订单优先出餐"）
  - （可选，挑战）线上批次出餐：攒 b 份一起做
- **硬性要求**：每个新策略过 never-stall 断言；FCFS 的 M/M/1 守恒检查不被破坏；
  策略参数（θ/S/b）写入 parquet/CSV 列。

### 2 · LES 建模问题（与 1 协同，**先于大跑落地**）
- **现状**：`sim.py::snapshot()` 里 `les = last_start_wait + 1.0` —— 用"上一个开始
  制作的线上单的等待 + 1"，与论文 LES 语义（当前在制订单的已服务时长 /
  最近服务事件）不一致；`in_svc_elapsed` 目前只在全状态特征里。
- **任务**：
  1. 定下部分可见下的 LES 可见代理（例：厨房忙 → busy 年龄 + 1/μ̂；闲 → 回退），
     改 `snapshot()`；同 seed 新旧成对（paired）对比，量化对 L 的影响；
  2. 保留一版 `les_old` 列做消融，保证改动可审计；
  3. 特征审计：快照排除到达单本身（论文口径）、无未来信息；μ̂ 仍由可见服务时长
     （C−B）估计，口径写进文档。
- **产出**：修复后的特征 + 消融小节 + `README` 特征说明更新。

### 3 · 模型扩展
- **扩展点**：`analyze_full.py` 模型工厂（`ols/ridge/lasso/xgb/ebm` 同款接口 +
  `fit_linear` 验证集选择）。
- **新增**：RandomForest、ANN（`MLPRegressor`，标准化输入；或小 torch 模型）、
  LightGBM 或 CatBoost（快速 GBDT）、sklearn `HistGradientBoosting`、kNN；
  可选 quantile GB（输出 promise-time 分位数，贴合"承诺出餐时间"叙事）。
- **要求**：同一套 split 与口径进 `method_ranking.csv` 与 R4 图；超参默认值与
  成员 4 的 CV 协议对齐。

### 4 · 验证模块
- **正则化**：Ridge / LASSO 的 α 路径（可加 elastic net 混合比）。
- **CV 超参搜索**：Grid/RandomizedSearchCV，**按 path 分组的 GroupKFold** ——
  现有 20/5/5 按 path 切，CV 不得跨 path 泄漏同一 env 的信息；只在 train+val
  路径上调参，test 路径只在最终评估碰一次。
- **过拟合 / 欠拟合**：learning curve（训练量 × MSE）、train/val/test 三段差
  （per 模型 × cell）、偏差-方差汇总表。
- **产出**：验证表格 + 图 + Methodology 的验证协议文字。

### 5 · 策略评估：ΔL = L_scenario − L_FCFS
- **定义**：同 (ρ, p_app) 下 `L_specific(policy) − L_specific(FCFS)`，隔离策略效应
  （数据里 policy 已是独立 cell，`run_full.py::POLICIES`）。
- **同时配操作指标**：`path_stats.csv` 的 T_app / T_dine 均值 vs FCFS —— "最佳
  policy"要同时看**可预测性**与**经营等待**；主判据（纯 ΔL 还是加权）kickoff 定死。
- **产出**：`analyze_policy.py`：policy × (ρ × p_app) 的 ΔL 热图、总排名表、
  分 regime 最佳策略结论。

### 6 · 实验矩阵运行与结果工程
- 扩展 `run_full.py::POLICIES`（接 1 的注册表）+ 方法清单（接 3）；固定 seed、
  固定 20/5/5 split。
- **运行预算**：当前 10 方法拟合 ~25 min；方法 ×2、策略 ×2 → 数小时——分块跑 +
  可断点续跑（parquet 重新生成只要 ~11 s，拟合才贵）。
- 一致性检查：每 cell 守恒检查、never-stall、μ̂ 合理性；重跑
  `add_qlen_fullstate.py` / `compute_pooled_heuristics.py` / `make_figs_pages.py` 全链。
- **产出**：results_full v2 + 全套图 + 复现记录（seed、分块、耗时）。

### 7 · 报告主编
- Introduction（论文定位 → 扩展 → 研究问题）+ Methodology 骨架；收集 1–6 子章节；
  LaTeX 模板搭建；**全部数字脚本生成自 results CSV，禁止手打**（历史教训：手打
  数字必漂移）；统稿 + 一致性检查 + 提交打包。

## 阶段与依赖

| 阶段 | 内容 | 依赖 |
|---|---|---|
| P0 接口冻结（~1 天） | 1 定策略注册表 API；3 定模型注册接口；5 定 ΔL 判据；6 定 seed/split | 无 |
| P1 并行开发 | 1+2 改 sim（**LES 修复先于大跑落地**：特征变了所有模型要重训，`les_old` 留消融）；3+4 基于现有 FCFS/priority parquet 开发，不依赖新跑 | P0 |
| P2 大跑 | 6 跑扩展矩阵（1+2 落地后）；4 的 CV 在冻结模型集上跑；5 出策略评估 | P1 |
| P3 报告 | 7 合稿；各人自审；数字核对；定稿 | P2 |

## Kickoff 要定死的 4 个决定

1. LES 的可见定义（成员 2 提案，全组确认）
2. "最佳 policy" 判据（纯 ΔL，还是预测 + 操作加权）
3. 新模型最终清单（成员 3 提案）
4. 运行时间预算与分块策略（成员 6 估算）

## 纪律（沿用既有惯例）

- 20/5/5 按 path 切分；test 路径只在最终评估碰一次；调参只用 train+val（GroupKFold）。
- 每个策略过 never-stall + FCFS 守恒检查。
- 报告数字一律脚本生成自 results CSV。
- 结果 parquet 不入库（`.gitignore`），衍生产物（CSV/JSON/图）入库。
- 报告截止时间待课程 spec 出来后在 README 锚定。
