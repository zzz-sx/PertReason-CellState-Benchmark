# PertReason Cell State Representation Benchmark

## 1. 项目概述 · Project Overview

本项目研究不同干预前细胞状态表征能否改善同一道扰动响应预测题上的 LLM 分类表现。实验以固定 1K 题集评估十组输入，研究范围为 Cell State Representation Benchmark。PertReasonQA 原论文还涉及机制解释、数据划分和模型训练等任务，本项目的复现范围限于本地数据上的路径生成与表达阈值方法。

## 2. 任务定义 · Task Definition

给定细胞背景、扰动类型与对象、目标基因，以及实验组对应的干预前状态，预测目标基因表达上升（Up）、下降（Down）或不变（Unchanged）。评价真值来自固定交接题集。

## 3. 数据集 · Dataset

GPSAdb-2.0 是基因扰动转录组，Parse-10M-PBMC 是细胞因子扰动，Tahoe-100M 是小分子扰动。先按来源 × 真实标签构造九层，在层内按 sample ID 排序，再用 Python `random.Random(42).sample` 无放回抽取。前两个来源各 333 道，Tahoe 334 道。其上升层为 112，其余各层为 111。剩余 9K 严格按题目 ID 排除固定 1K，用于阈值校准，部分细胞背景共享干预前对照。 [固定抽样清单](data/manifests/overnight_1k_seed42.json)

## 4. 细胞状态表征 · Cell State Representations

| 实验 | 给模型的细胞状态 |
| --- | --- |
| E0 | 基础题面 |
| E1 | 目标基因、可解析的扰动相关基因及查询相关表达 |
| E2a | 按原始表达排序的 Top-300 基因名 |
| E2a+ | E2a 加 E1 查询锚点 |
| E2b | 过滤指定管家、线粒体和核糖体基因后的 Top-300 名单，加锚点 |
| E3a | 相对跨状态非零中位数富集的 Top-300 排序及相对表达值，加锚点 |
| E3b | 按跨状态 z-score 选 High-100 / Low-50，加锚点 |
| E7a | OmniPath 候选路径基因的干预前表达 |
| E7b | E7a 的表达与显式有向调控边 |
| PertReason-style | 候选基因的 Low / Medium / High 表达档位 |

## 5. PertReason 适配 · PertReason Adaptation

图谱实验复用细胞条件化表达门控、Personalized PageRank、Dijkstra 路径与重复边惩罚。Tahoe 走至多 3 跳，GPSAdb 和 Parse 至多 4 跳，每题至多 4 条候选。三组路径一致，584 道题有有效路径，416 道题统一回退同题 E1。预测依赖 OmniPath 候选，不给出由当前标签筛选的参考路径。论文阈值方法与作者分档格式使用本项目三源数据进行适配。

## 6. 阈值校准 · Threshold Calibration

低阈值取 9K 中 unchanged 与 changed 干预前表达经验 CDF 有向差值最大点，高阈值取活跃表达经验 CDF 相对均匀参考绝对偏差最大点。每个来源用 101 个百分位作为特征分别训练高低两个梯度提升树回归器，每个 500 轮、学习率 0.05。996 道题使用背景内固定阈值，DES9525 的 4 道题使用排除本背景训练后的回归回退。模型文件只用于阈值回归。 [阈值训练代码](scripts/calibrate_threshold_v2.py) · [校准结果](results/threshold_v2_formal/calibrated_thresholds.json)

## 7. 实验设置 · Experimental Setup

十组共享 1,000 个测试题与标签定义。使用 GPT-5.6 Sol，zero-shot，reasoning effort 为 medium，Responses API 最大输出 2,048 tokens。前七组计入 11 条有效补发。测试标签只供评分和分层抽样；输入来自干预前对照、已知扰动和外部知识。模型 API 评测没有改动语言模型权重。

## 8. 正式结果 · Benchmark Results

| 实验 | Accuracy | Balanced Accuracy | Macro-F1 | Up Recall | Down Recall | Unchanged Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 38.30% | 38.32% | 33.18% | 13.77% | 21.62% | 79.58% |
| E1 | 38.90% | 38.92% | 33.82% | 14.37% | 21.92% | 80.48% |
| E2a | 38.80% | 38.82% | 35.27% | 15.87% | 28.53% | 72.07% |
| E2a+ | 38.60% | 38.62% | 34.15% | 14.67% | 24.32% | 76.88% |
| E2b | 38.70% | 38.72% | 33.91% | 13.77% | 24.02% | 78.38% |
| E3a | 39.20% | 39.22% | 34.67% | 16.47% | 22.22% | 78.98% |
| E3b | 38.10% | 38.12% | 32.52% | 13.47% | 19.52% | 81.38% |
| E7a | 38.40% | 38.43% | 33.21% | 12.87% | 22.82% | 79.58% |
| E7b | 37.00% | 37.01% | 35.56% | 24.25% | 27.93% | 58.86% |
| PertReason-style | 37.10% | 37.12% | 32.67% | 13.77% | 23.12% | 74.47% |

E3a 的总体准确率最高（39.20%，较 E0 高 0.90 个百分点）。E7b 的 Up 和 Down 召回较高，Unchanged 召回降至 58.86%。各组准确率落在 37.00%–39.20%，未显示稳定总体收益。 [分源指标、预测分布、混淆矩阵](results/final_1k/metrics.csv) · [完整科研汇报](reports/Cell_State_Benchmark_Advisor_Report.md)

## 9. 仓库结构 · Repository Structure

- `scripts/` 表征构建、阈值拟合、路径检索、推理和评分。
- `configs/` 论文阈值版正式配置和冻结映射入口。
- `outputs/final_1k/` 十组实际 Prompt 和有效预测。
- `outputs/threshold_v2_formal_seed42/` 已训练的回归器。
- `results/final_1k/` 正式指标、哈希和重现入口。
- `data/manifests/` 样本抽样和可核验的上游输入。
- `reports/` 科研汇报。

## 10. 复现 · Reproduction

Python 3.12.7 环境验证通过。下列第一条实测复算所有总体及分源指标。原始交接版 10K、干预前矩阵、OmniPath 快照和 HGNC 快照按清单从有权限的副本取得。上游来源网址用于定位来源，原发布的表达数据不能代替冻结矩阵。

```bash
python -m pip install -e .
python scripts/reproduce_release.py verify
python -m unittest discover -s tests

python scripts/prepare_release_inputs.py --inputs /path/to/handoff-inputs --fetch-author
python scripts/reproduce_release.py rebuild-prompts --output outputs/rebuilt_1k
# 可选，从冻结 10K 再拟合阈值。建议在独立副本运行，以保管已发布回归模型。
python scripts/calibrate_threshold_v2.py
```

如需重新推理，需要有可用提供方账号，并用环境变量 `AUTODL_ART_API_KEY` 注入凭据。以下命令为 1 条付费请求示例。复跑每组时使用同一新目录、分别指定 arm 和 `--limit 1000`；十组结束后评分。

```bash
python scripts/reproduce_release.py infer --arm e0 --limit 1 --output outputs/smoke --confirm-paid-api
python scripts/reproduce_release.py verify --predictions outputs/reproduction
```

## 11. 局限性 · Limitations

正式图谱覆盖只有 58.4%。表达矩阵的上游归一化、缺测与真零的区分无法完全确认。固定 1K 是分层抽样，使用单一模型和服务商配置，观察到的结果差异不能概括到其他模型、细胞背景或完整 10K。路径有向可达也不等于细胞中实际发生了相应机制。

## 12. 参考与许可 · References and Data Licenses

- [PertReason 论文](https://arxiv.org/abs/2607.18777v2) · [作者代码与数据索引](https://github.com/dongkwan-kim/PertReason)。作者原始分档代码按固定 commit 和 SHA-256 获取。
- [GPSAdb-2.0](https://www.gpsadb.com/) 的指定原始计数档案为 CC BY 4.0，其他输入以对应原始研究的许可为准。
- [Parse 10M PBMC 与 Allen 衍生下载](https://apps.allenimmunology.org/aifi/resources/parse-10m-cytokines/downloads/) 为 CC BY-NC 4.0。
- [Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M) 标注 CC0 1.0。
- [OmniPath](https://omnipathdb.org/info) 逐来源管理数据许可。冻结混合图谱、原始表达矩阵和完整交接题库在持授权的本地副本中使用。 [文件与校验和](data/manifests/release_inputs.json)

## 知识图谱补全进度

独立于正式模型结果的 G0–G4 覆盖对照使用原排序与正式固定跳数。G4 与 104 种药物映射在固定 1K 上覆盖 69.50%，完整 10K 覆盖 68.19%。 [图谱进度、来源与复现](reports/OmniPath_Graph_Progress.md)
