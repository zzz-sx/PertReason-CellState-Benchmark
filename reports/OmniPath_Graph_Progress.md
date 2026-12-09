# OmniPath 知识图谱补全 · 固定跳数离线进度

本轮保留正式 Benchmark 的细胞条件化表达门控、校准阈值、PPR、Dijkstra 与多样性处理。Tahoe 至多 3 跳，GPSAdb 和 Parse 至多 4 跳，同题最多保留 4 条候选。扩图结果来自离线检索，正式 1K 的预测及指标仍对应冻结图谱与映射。

## 图谱与扰动映射

Tahoe 从交接的 13/122 种药物映射补至 104/122 种，184 对药物–靶点中 182 对具有文献支持的作用方向，覆盖 102 种药物。GPSAdb 保留 HGNC 别名、历史名称、Ensembl 与 UniProt 映射；Parse 继续使用复核后的配体入口。18 种药物仍有异构体、活性代谢物、靶点复合体或证据冲突等限制。 [药物作用与证据](../results/graph_expansion/drug_target_actions.csv) · [未解决药物](../results/graph_expansion/remaining_drug_evidence.csv) · [基因映射](../data/knowledge_graphs/gpsadb/symbol_mapping.tsv) · [Parse 配体](../data/knowledge_graphs/parse/cytokine_mapping_curated.json)

| 图谱 | 增量来源 | 节点 | 有向边 | 阶段新增节点 / 边 |
| --- | --- | ---: | ---: | ---: |
| G0 | 原 OmniPath | 20,415 | 282,862 | 0 / 0 |
| G1 | 可靠转录调控。OmniPath collectri、dorothea、tf_target、TF–miRNA 及 TRRUST | 20,429 | 283,413 | 14 / 551 |
| G2 | 因果信号。SIGNOR、OmniPath pathwayextra、kinaseextra、ligrecextra 等 | 20,438 | 284,132 | 9 / 719 |
| G3 | Pathway Commons 因果通路、miRTarBase 与 OmniPath RNA 功能调控 | 21,321 | 295,109 | 883 / 10,977 |
| G4 | CollecTRI2 原始策展资源与 LncRNA2Target 的低通量功能记录 | 21,425 | 295,541 | 104 / 432 |

G4 相对 G0 累计增加 **1,010 个节点和 12,679 条有向边**。另有 7 条 G3 既有边获得一致符号。逐边证据保留数据库、PMID、机制、方向、符号和置信度；无符号功能证据与潜在线索独立保存。RegNetwork 2025 的 194,204 对潜在线索没有逐边功能与文献证据，保存在潜在线索层。 [G0–G3 来源与许可证](../results/graph_expansion/sources.json) · [G4 来源与许可证](../results/graph_expansion/G4_sources.json) · [图谱与证据快照哈希](../results/graph_expansion/fixed_release/artifact_hashes.json)

## 原排序固定深度覆盖

| 图谱 | 使用的 Tahoe 入口数 | 固定 1K | 完整 10K |
| --- | ---: | ---: | ---: |
| G0 | 90 | 679（67.90%） | 6,552（65.52%） |
| G1 | 90 | 681（68.10%） | 6,564（65.64%） |
| G2 | 90 | 684（68.40%） | 6,620（66.20%） |
| G3 | 90 | 688（68.80%） | 6,654（66.54%） |
| G3 | 104 | 695（69.50%） | 6,816（68.16%） |
| **G4** | **104** | **695（69.50%）** | **6,819（68.19%）** |

G1、G2、G3 在同一 90 种映射下分别为完整 10K 净增 12、56、34 道覆盖。G3 切换至 104 种后，固定 1K 增加 7 道、10K 增加 162 道。使用相同 104 种映射时，G4 再增加 3 道 10K 覆盖，固定 1K 题数保持 695。 [分源机器结果](../results/graph_expansion/fixed_release/coverage.csv)

| G4 来源 | 固定 1K | 完整 10K |
| --- | ---: | ---: |
| GPSAdb-2.0 | 226/333（67.87%） | 2,098/3,333（62.95%） |
| Parse-10M-PBMC | 281/333（84.38%） | 2,934/3,333（88.03%） |
| Tahoe-100M | 188/334（56.29%） | 1,787/3,334（53.60%） |

| G4 剩余原因 | 固定 1K | 完整 10K |
| --- | ---: | ---: |
| 缺起点 | 56 | 573 |
| 缺终点 | 146 | 1,374 |
| 有向不可达 | 63 | 805 |
| 可达但超过固定跳数 | 40 | 425 |
| 零跳 | 0 | 4 |

原因互斥，同时缺失时归入缺起点。缺失多集中在图谱尚无可用目标节点或具备调控证据的上游连接。

## 离线复现

原始表达、混合图谱、批量数据库证据和候选快照保存在本地，按来源许可证获取；公开仓库提供构建程序、映射、出处、哈希与机器汇总。候选基线来自指定原始快照，G0–G3 的 90 种入口历史对照与新 G3/G4 的 104 种对照分开保存。

```bash
python -m pip install -e '.[graph]'
python scripts/build_graph_expansion.py
python scripts/build_G4_regulation.py
python scripts/evaluate_graph_expansion.py G3 --drug-map results/graph_expansion/drug_targets_followup.json --output-dir outputs/graph_fixed_release
python scripts/evaluate_graph_expansion.py G4 --drug-map results/graph_expansion/drug_targets_followup.json --output-dir outputs/graph_fixed_release
python scripts/summarize_fixed_graph_release.py
```

复现前准备 README 所列输入、来源清单中的图谱数据库，以及 [本地构建输入](../results/graph_expansion/fixed_release/rebuild_inputs.json)。历史 G0–G3 候选也可依次运行 `python scripts/evaluate_graph_expansion.py G0` 到 `G3` 重建。使用发布 SHA-256 核实原始快照。
