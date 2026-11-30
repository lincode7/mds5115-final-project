# 实验矩阵分工 · 7 人（2026-11-30）

> **实验矩阵 = 方法矩阵 × 数据矩阵**。前置环境已就绪（`--smoke` 全链验证通过，
> 见根 README "2026-11-30 update"）；旧 parquet/结果作废（schema
> `v2-2026-11-30-les-fix`，分析脚本遇旧文件直接报错拦截）。
> **分工按计算量**：6 人跑实验（方法组分片），1 人合并全部实验输出、算
> **4 个 gap**、写结果分析进报告。
> LES vs LES_old 消融已移除——那是对已修复 issue 的验证，不是实验矩阵的一部分
> （修复记录在 git 历史与根 README）。

## 矩阵定义

- **数据矩阵**：8 策略 × 9 regime（ρ ∈ {0.50,0.90,0.95} × p_app ∈ {0.10,0.50,0.90}）
  = **72 个数据环境**；每个环境 30 条 path（20 train / 5 val / 5 test），
  warm-up 10k / 1k 标签，seed = 10000×env+path（全员 bit-identical）。
- **方法矩阵**：10 个拟合方法（OLS / Ridge / LASSO / XGBoost / EBM /
  RandomForest / ANN / HGB / kNN / LightGBM）× 2 个特征口径（app-visible /
  full-state）+ 5 个免拟合启发式（HistoryMean / QLEN / LES / HOL / RCS）。
- **实验单元 = (方法, 数据环境)**：在该环境的 20 条 train path 上训练、5 条
  val path 上选型/早停、5 条 test path 上出 loss。72 环境 × 10 方法 × 2 口径
  ≈ **1440 次训练** + 每方法 1 次池化拟合（900k+ 行，全环境 train 合并）。

### 每个实验的交付（三件套，缺一不算完成）

1. **模型结构**：超参（`validation/best_params.json` 对应项，或工厂默认）+
   特征口径（app / full）
2. **loss**：该 cell 的 L_app / L_full（片段 CSV 行；池化口径另有 L_pooled）
3. **验证通过结论**：val 选型完成、过拟合比在阈值内（`validate.py` overfit 表，
   阈值 kickoff 定，建议 ratio ≤ 3）、对应 sim cell 的守恒检查 OK

## 按计算量的 6+1 分工

单次拟合耗时按 20k 行 train 估（校准值，M1 后由 #1 实测更新）；
72 环境 × 2 口径 ≈ 1440 次拟合/方法组：

| # | 方法组 | 估算总时长 | 附带工作 |
|---|---|---|---|
| 1 | **仿真全量 + 线性族** OLS / Ridge / LASSO / kNN | ~1 h（最轻） | + `validate.py` 全量（正则化路径本就是线性族的验证）；实测各方法组耗时回填本表 |
| 2 | **GBDT 族** XGBoost / LightGBM | ~4 h | 需 `--with xgboost --with lightgbm` |
| 3 | **树族** RandomForest / HGB | ~5 h | — |
| 4 | **EBM**（最重单方法） | ~6 h | — |
| 5 | **ANN**（最重训练循环，单核） | ~6 h | — |
| 6 | **稳健性 + 数据扩维** | ~4 h | ① 3-seed 子集（9 个代表 regime cell × 代表方法 Ridge/HGB，量化 ±区间）；② thresh b∈{3,8} / dine_protect k∈{2,5} 的仿真数据生成（seed 协议不变，tag 进 path_stats） |
| 7 | **合并 + 4 gap + 报告** | — | 不跑拟合 |

> 平衡备注：#1 最轻，作为机动——若 #4/#5 超时，接手其池化拟合或部分 cell。

## 片段协议（6 个 runner 通用）

parquet 不入库且 seed 固定 ⇒ **每人本地 `uv run python run_full.py` 重新生成
（~1 min，全员 bit-identical），不需要传任何数据文件**。然后各跑各的方法组：

```bash
# 例：#5（ANN）
uv run python analyze_full.py --methods ANN --tag r5
# 例：#2（XGBoost/LightGBM 需要 extras；纯 sklearn 方法组不用 --with）
uv run --with xgboost --with lightgbm python analyze_full.py --methods XGBoost,LightGBM --tag r2
# 例：#1（线性族 + kNN，另跑 validate）
uv run python analyze_full.py --methods OLS,Ridge,LASSO,kNN --tag r1
uv run python validate.py
```

- 产出 `gaps_full.<tag>.csv`（含免拟合启发式行，合并时去重）、
  `method_ranking.<tag>.csv`、`summary_full.<tag>.json` → 提交到自己分支并 PR。
- 启发式行人人都有、拟合方法互不重叠 ⇒ 合并即全量。
- `--methods` 必须带 `--tag`（保护正式文件不被片段覆盖）。

## 阶段

| 阶段 | 内容 | 谁 |
|---|---|---|
| M1（半天） | 各自本地 `run_full.py`（~1 min）；#1 跑线性族 + validate，实测耗时回填分工表 | 全员 |
| M2（1–2 天） | #2–#5 并行片段；#6 稳健性 + 扫描仿真；各自交付三件套 | #2–#6 |
| M3（1–2 天） | #7 `merge_fragments.py` → 计算 4 gap → 分析 + 报告结果章；各人写自己方法组的方法学小节 | #7 + 全员 |

## #7 的 4 个 gap（在合并后的 results_full v2 上）

| gap | 定义 | 工具 |
|---|---|---|
| visibility | L_app − L_full（拟合方法） | analyze_full 产物 |
| model | L_app − L_HistoryMean | 同上 |
| environment | L_pooled − L_app | 同上 |
| **policy** | L_scenario(policy) − L_FCFS | `analyze_policy.py`（吃合并后的 gaps_full.csv） |

## Kickoff 待定（3 个）

1. **最佳 policy 判据**：纯 ΔL_app，还是预测 + 操作加权（#5 提案）
2. **`busy_flag` 可见性审计**："在制订单是否线上单"对 App 用户是否可观测——影响
   visibility gap 口径（#7 牵头，因为直接动第 1 个 gap）
3. **过拟合阈值**：overfit ratio 多少算"验证通过"（建议 ≤3，#1 按 validate 全量
   结果提数）

## 纪律

全部沿用 `AGENTS.md`：分支名 = GitHub 用户名；**变更前和 push 前都 rebase 到
origin/main**；test path 只碰一次；数字只生成不手打；每个实验交付三件套。
