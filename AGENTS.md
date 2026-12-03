# AGENTS.md — 协作与实验纪律（Group 8, MDS 5115 期末项目）

任何在本仓库工作的人（人类组员或编码 agent）都必须遵守以下纪律。
分工与剩余工作见 `docs/WORK_SPLIT.md`；技术背景见根 `README.md`。

## 一、协作纪律（Git 工作流）

1. **分支名 = 你的 GitHub 用户名**（如 `lincode7`）。每人常驻自己的分支，
   不直接在 `main` 上开发：
   ```bash
   git checkout -b <你的GitHub用户名> origin/main   # 首次
   git checkout <你的GitHub用户名>                   # 后续
   ```
2. **两个时点必须 rebase 到远程 main：任何变更开始前，以及每次 push 前**
   （保持线性历史，避免 merge commit）：
   ```bash
   git fetch origin
   git rebase origin/main          # 变更前：拿到最新基线；push 前：确认没人先推
   # 有未提交改动先 commit 或 stash
   # 冲突时：解决 → git rebase --continue；绝不 git rebase --abort 后撒手不管
   ```
3. push 用 `git push origin <你的GitHub用户名>`（被拒 = 有人先推了 → 回到第 2 步
   rebase 再推），然后在 GitHub 上开 PR 到 `main`；
   PR 描述写清：改了什么、为什么、如何验证（命令 + 关键输出）。
4. `main` 由仓库所有者（或 PR 审核通过后）合并；合并后所有人重复第 2 步。
5. **提交纪律**：小步提交、每提交一个逻辑单元（一个模块/一个修复）；提交信息
   用英文第一行 ≤72 字符说明"做了什么"，正文说明"为什么/如何验证"。绝不提交：
   `.venv/`、`__pycache__/`、`results*/paths.parquet`（已在 `.gitignore`）、
   数据集、模型权重、PPTX 历史版本（deck 只更新 `docs/deck/` 最终版）。

## 二、实验纪律

1. **数据切分不可侵犯**：20/5/5 按 path 切（`analyze_full.py` 的 N_TRAIN/N_VAL）。
   test path（每 env 后 5 条）只在最终评估碰**一次**；调参/选型只用 train+val。
2. **交叉验证必须按 path 分组**（`GroupKFold`，group = env×path）：同一 path 的
   所有行永远在同一个 fold，否则同一环境的样本跨 fold 泄漏。`validate.py` 是
   唯一入口，别在别处临时手写 CV。
3. **固定种子**：仿真 seed = `10_000 * env_index + path_index`（`run_full.py::run_one`）。
   任何新实验沿用该惯例并在产出里记录 seed；不允许"跑多次挑好的"。
4. **每个仿真策略必须过两道检查**才允许进实验矩阵：
   never-stall 断言（有单可做时厨房不空转，`sim.py` 内建）+ FCFS 的 M/M/1
   守恒检查（`run_full.py` 末尾打印，偏差 >15% 必须先解释再入库）。
5. **改特征 = 改 schema**：`sim.py` 的 `FEATURES` 或口径变化时必须 bump
   `sim.SCHEMA` 标记（runners 写进 path_stats.csv，分析脚本据此拒绝旧数据）。
   需要对照时保留旧列或单独的对照脚本；在 README 标注版本并声明哪些历史结果
   作废（当前有效 schema：`v2-2026-11-30-les-fix`）。
6. **结果只生成、不手改**：`results*/` 下所有 CSV/JSON/图由脚本产出；发现数字
   有疑问，改脚本重跑，不许直接编辑结果文件。衍生产物入库，原始 parquet 不入库。
7. **大跑预算**：先跑 smoke（`uv run python run_full.py --scale smoke` → `results_smoke/`）
   验证全链，再跑全量；全量拟合数小时，分块跑、记录耗时与断点位置
   （parquet 重生成只要 ~11 s，拟合才贵）。
8. **同一指标只有一条计算路径**：三阶段各管各的指标——阶段 2 `validate.py`（CV 选型）
   + `analyze_full.py`（fit→loss 记录），阶段 3 `merge_fragments.py`（全部 4 个 gap：
   visibility / model / envgap / policy ΔL）；别处引用结果，不重新实现公式。

## 三、报告纪律

1. 报告章节与主笔人见 `docs/WORK_SPLIT.md`；每人主笔自己的模块章节，交
   报告主编合稿。报告用英文。
2. **报告中的一切结果数字必须脚本生成自 `results*/` CSV/JSON**（宏/表格/图），
   禁止手打——手打数字必漂移（已有前车之鉴：15 个手打数字错 3 个）。
   对比必须同口径（同一 scope、同一 harness）。
3. 图表由脚本生成（`make_figs_*.py` / `validate.py` / `merge_fragments.py`），
   SVG/PNG 入库，报告引用文件而不是截图。
4. 引用外部来源（论文、AI 工具、代码片段）必须标注；AI 协作按课程政策披露。
5. deck 相关：结果页的数字由 `deck_scripts/` 刷新（python-pptx），**永远从
   最新版本链式修改**，不许从旧版重建（`deck_scripts/README.md` 有版本链表）。

## 四、环境速查

- Python ≥ 3.12，[uv](https://docs.astral.sh/uv/) 管理：`uv run python <script>`；
  extras 用 `--with`：
  ```bash
  uv run --with xgboost --with interpret python analyze_full.py
  uv run --with xgboost --with interpret --with lightgbm python analyze_full.py  # 含 LightGBM
  ```
  PyPI 直连慢时：`UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`。
- 分析脚本一律接受结果目录参数：`python analyze_full.py [results_dir]`（默认 `results_full`）。
- `deck_scripts/` 是单机溯源工具（硬编码绝对路径），组员不运行、只读其 README。
