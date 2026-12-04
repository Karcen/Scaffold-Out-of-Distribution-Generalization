# Structural-frontier OOD audit for ADMET models

[预印本（arXiv 2607.10729）](https://arxiv.org/abs/2607.10729) · [2026-11-08 修订版](revisions/2026_11_08/README_ZH.md) · [Revision reproducibility guide](revisions/2026_11_08/README.md)

## 研究问题

按分子骨架留出测试集时，模型能否泛化到训练样本支持较弱的结构区域？本项目在六项 ADMET 任务上比较骨架划分与结构前沿（frontier）划分，并检验模型表现和排序对前沿定义的敏感性。六个终点涵盖血脑屏障通透性（BBB）、人体肠道吸收（HIA）、CYP2D6、药物性肝损伤（DILI）、血浆蛋白结合率（PPBR）和水溶性。

## 结果

- **修订版。** 模型排序随终点和前沿几何变化。以 BBB 的 AUROC 点估计为例，使用 Morgan 指纹的随机森林和逻辑回归在描述符 frontier 上分别为 0.825 和 0.666，在 Morgan frontier 上分别为 0.852 和 0.862。[BBB 结果与条件区间](revisions/2026_11_08/results/figures_2026_11_08/figure1_bbb_absolute_display.csv)
- **原版。** 在划分比例和分组规则都匹配的比较中，ERM 在结构 frontier 上的主要误差平均增加 130.3%（六终点等权，描述性 95% 区间 [52.1%, 246.0%]）。在 frontier 上，MV-FREX 相对 ERM 的误差降幅为 0.16%（[−0.43%, 0.84%]）。[统计汇总](results/summary/statistical_summary.json)
- 原版主实验清单记录了 468 个完整运行、5,616 条指标和 120 份划分。仓库另有 27 个 Lo-Hi 和 DataSAIL 对照运行。修订包提供实验代码、方案、环境记录及部分聚合结果，随包结果支持重绘七张图。[原版运行清单](results/summary/completion_summary.json) · [修订版结果说明](revisions/2026_11_08/results/README.md)

## 意义

不同划分会改变哪些分子进入测试集，以及类别比例或回归标签分布。分数差异因此同时反映模型表现与测试集组成，只能解释为实际评估方案之间的比较。原版区间对任务和配对种子重采样，修订版区间以已拟合模型和实际入选的测试分子或分组为条件。二分类的类别比例会影响 AUPRC 和 Brier 分数，AUROC 对类内常数重加权保持不变。CMNPD 审计单独报告模型与 Pipeline Pilot 计算标签的一致性。[分布诊断](results/summary/reviewer_endpoint_shift_decomposition_summary.csv) · [修订版实验方案](revisions/2026_11_08/docs/revision/EXPERIMENT_PROTOCOL.md)

## 方法

原版严格对照采用相同的分组规则及 70/10/20 目标比例。骨架对照按组大小进行带种子的分配，frontier 则按无标签的理化距离和邻域稀疏度对分组排序。主要误差使用 1 − AUROC、1 − AUPRC 或 MAE。修订版在共用的分组和分配规则下比较理化描述符与 Morgan 指纹定义的 frontier，并加入更丰富的基线和分配对照。

### 文件位置

| 路径 | 内容 |
| --- | --- |
| [`revisions/2026_11_08/`](revisions/2026_11_08/) | 修订版的代码、实验方案、环境和结果 |
| [`src/`](src/) · [`scripts/`](scripts/) · [`tests/`](tests/) | 原版实现、命令行入口和测试 |
| [`data/external/`](data/external/) · [数据来源和许可](DATA_LICENSES.md) | TDC 原始输入和来源记录。CMNPD 审计使用 `data/CMNPD_1.0_calc_prop.csv` |
| [`results/summary/`](results/summary/) | 主实验与对照的汇总、划分诊断、敏感性分析和输入哈希 |
| [`results/runs/`](results/runs/) · [`results/gnn_runs/`](results/gnn_runs/) | 逐次运行的配置、权重和预测，以及修订版使用的 [GNN 指标](results/gnn_metrics.csv) |
| [`results/splits/`](results/splits/) · [`results/external_splits/`](results/external_splits/) | 内部划分清单和 Lo-Hi、DataSAIL 外部划分 |
| [`figures/`](figures/) · [图件清单](figures/figure_manifest.json) | 原版六张图的 PDF、SVG、PNG 及作图数据。清单记录来源路径和原绘图脚本的哈希 |

### 从已有结果复现原版汇总

在仓库根目录运行。以下命令安装原版记录的依赖版本、执行原版测试，再根据已有运行重算汇总和 LaTeX 表格（`tables/`）。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r revisions/2026_11_08/codes/scaffold/requirements-lock.txt
python -m pytest -q tests
python scripts/analyze_results.py
python scripts/make_tables.py
```

### 重跑原版实验与对照

从仓库根目录执行主实验及配对对照。已有完整运行默认跳过。`--force` 会重新训练并覆盖同一运行的输出。

```bash
python scripts/run_experiments.py --include-ablations --include-linear-control
python scripts/run_experiments.py --splits scaffold_matched --methods ERM --include-linear-control
python scripts/run_experiments.py --splits scaffold_clustered_matched --methods ERM --include-linear-control
python scripts/run_external_splits.py
python scripts/analyze_results.py
python scripts/analyze_external_splits.py
```

| 任务 | 命令或依赖 |
| --- | --- |
| 补取 TDC 输入 | `python scripts/download_external_data.py` |
| 重建 Lo-Hi 和 DataSAIL 划分 | 先运行 `python scripts/export_harmonized_smiles.py`，再运行 `python scripts/make_external_splits.py`。后一步使用 Python 3.11、`lohi_splitter` 和 `datasail-lite` |
| 重跑 GNN 对照 | `python scripts/run_gnn_control.py`，需要 PyTorch Geometric |
| 核对输入及重算 CMNPD 审计 | `python scripts/diagnose.py` 生成诊断和哈希。`python scripts/run_cmnpd_audit.py` 使用主实验的特征缓存、划分与模型 |
| 重算审稿诊断及重绘原版图 | `python scripts/analyze_reviewer_priority1.py` 用已保存的 ERM/MLP 预测重算审稿诊断，默认 20,000 次重采样。运行 `python scripts/make_figures.py` 重绘原版图，全套图需要 CMNPD 输入和各项汇总。加 `--tiff` 可导出 600 dpi TIFF |

修订版的环境、数据准备和拟合命令见[复现指南](revisions/2026_11_08/README.md)。

### 许可与引用

当前仓库采用 Academic Research and Reproducibility License（ARRL）v1.0。第三方数据沿用各自的来源条款。使用本项目时请引用预印本或软件仓库。[仓库许可](LICENSE) · [数据来源与许可](DATA_LICENSES.md)
