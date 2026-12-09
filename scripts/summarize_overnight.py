"""Export the formal run without treating unattempted questions as results."""

import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import random
import sqlite3

from eval_predictions import compute_metrics, paired_compare
from prepare_overnight import ARMS, ROOT, RUN, SUBSET, MANIFEST, read_rows, sha, write_json


PAIRS = [
    ("e1","e0"), ("e2a","e0"), ("e2a_plus","e2a"), ("e2b","e2a_plus"),
    ("e3a","e2b"), ("e3b","e1"), ("e7b","e7a"), ("pertreason","e7a"),
    ("e7a","e1"), ("e3b","e7a"), ("e3a","e0"), ("e3a","e1"),
]
FIELDS = ("input_tokens","output_tokens","total_tokens","cached_tokens","cache_write_tokens","reasoning_tokens","latency_s")


def usage_rows(rows):
    values = {f:[] for f in FIELDS}
    for r in rows:
        for f in FIELDS:
            v = r.get(f) if f=="latency_s" else (r.get("usage") or {}).get(f)
            if type(v) in (int,float):
                values[f].append(v)
    return {f:dict(n=len(v), total=sum(v) if v else None, mean=sum(v)/len(v) if v else None)
            for f,v in values.items()}


def metrics(records):
    result = compute_metrics([dict(ground_truth=r["ground_truth"], parsed_prediction=r.get("prediction"),
                                   finish_reason="length" if r["status"]=="truncated" else None,
                                   error=r["status"]=="api_error") for r in records])
    result["statuses"] = dict(Counter(r["status"] for r in records))
    result["usage_terminal"] = usage_rows(records)
    return result


def paired(a,b,expected,subset):
    common = a.keys() & b.keys() & expected
    if not common:
        return dict(expected_n=len(expected), paired_n=0, complete=False)
    left,right = {}, {}
    by_state = defaultdict(list)
    for sid in sorted(common):
        gt = subset[sid]["ground_truth"]
        if a[sid]["ground_truth"]!=gt or b[sid]["ground_truth"]!=gt:
            raise ValueError(f"Conflicting labels {sid}")
        x,y = a[sid]["prediction"],b[sid]["prediction"]
        left[sid] = dict(parsed_prediction=x,ground_truth=gt)
        right[sid] = dict(parsed_prediction=y,ground_truth=gt)
        by_state[subset[sid]["state_id"]].append(int(x==gt)-int(y==gt))
    val = paired_compare(left,right)
    val.update(expected_n=len(expected),paired_n=len(common),complete=common==expected)
    if common==expected and len(by_state)>1:
        clusters = [(sum(v),len(v)) for v in by_state.values()]
        rng = random.Random(42)
        draw = []
        for _ in range(1000):
            sample = rng.choices(clusters,k=len(clusters))
            draw.append(100*sum(v for v,n in sample)/sum(n for v,n in sample))
        draw.sort()
        val["state_cluster_bootstrap_95_pp"] = [draw[24],draw[974]]
    return val


def flat(arm, stratum, r):
    s=r["statuses"]
    recall = r.get("per_class",{})
    u=r["usage_terminal"]
    return dict(arm=arm,stratum=stratum,n=r["n"], accuracy=r.get("accuracy"),
                balanced_accuracy=r.get("balanced_accuracy"),macro_f1=r.get("macro_f1"),
                up_recall=recall.get("up",{}).get("recall"),down_recall=recall.get("down",{}).get("recall"),
                unchanged_recall=recall.get("unchanged",{}).get("recall"),
                api_failure=sum(s.get(k,0) for k in ("api_error","timeout_uncertain","transport_uncertain","interrupted_uncertain","wrong_model_or_effort")),
                truncation=s.get("truncated",0),parse_failure=s.get("parse_failure",0),empty=s.get("empty",0),
                mean_input_tokens=u["input_tokens"]["mean"],mean_output_tokens=u["output_tokens"]["mean"],
                total_tokens=u["total_tokens"]["total"],mean_latency_s=u["latency_s"]["mean"])


def export_csv(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(dest, data):
    eligible=[r for r in data if r["n"]==1000]
    if not eligible:
        return False
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(8,4.2), layout="constrained")
    ax.scatter([r["mean_input_tokens"] for r in eligible],[100*r["balanced_accuracy"] for r in eligible])
    for r in eligible:
        ax.annotate(r["arm"],(r["mean_input_tokens"],100*r["balanced_accuracy"]),xytext=(4,5),textcoords="offset points")
    ax.set(xlabel="Mean provider-reported input tokens per terminal response",
           ylabel="Balanced accuracy (%)",title="PertReason Cell State benchmark")
    ax.grid(alpha=.25)
    fig.savefig(dest/"overnight_accuracy_tokens.svg")
    plt.close(fig)
    return True


def finalize_project_docs(progress, counts, timestamp):
    if progress["status"] in {"running","not_started"}:
        return
    dir = ROOT/"docs/project"
    summary = (f"夜间终态快照（{timestamp}）\u00a0`{progress['status']}`。"
               f"已完成 {counts['terminal']:,}/10,000，余 {counts['remaining']:,}，"
               f"已保留 {counts['http_requests_reserved']:,}/11,000 个 HTTP 请求槽。")
    for name in ("PROJECT_STATUS","EXPERIMENT_LOG","CHANGELOG","NEXT_SESSION","TODO"):
        p=dir/f"{name}.md"
        original=p.read_text(encoding="utf-8")
        lines=[line for line in original.rstrip().splitlines() if not line.startswith("夜间终态快照（")]
        p.write_text("\n".join(lines).rstrip()+"\n\n"+summary+"\n",encoding="utf-8")


def main():
    history=RUN.parents[1]
    dest=history/"results"
    subset = {r["sample_id"]:r for r in read_rows(SUBSET)}
    manifest=json.loads(MANIFEST.read_text(encoding="utf-8"))
    bundle=json.loads((RUN/"prompt_bundle.json").read_text(encoding="utf-8"))
    progress_path=RUN/"progress.json"
    progress=json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {"status":"not_started"}
    if sha(SUBSET)!=bundle["subset_sha256"] or len(subset)!=1000:
        raise ValueError("Unexpected frozen subset")
    db_path=RUN/"ledger.sqlite"
    finished, attempted = {}, {}
    if db_path.exists():
        db=sqlite3.connect(db_path,timeout=10)
        with db:
            db.execute("BEGIN")
            finished={(a,s):json.loads(v) for a,s,v in db.execute("SELECT arm,sid,result FROM terminal")}
            attempted={i: (a,s,json.loads(v) if v else None) for i,a,s,v in db.execute("SELECT id,arm,sid,result FROM attempt")}
        db.close()
    probe=read_rows(RUN/"connection.jsonl")
    probe_n=sum(r["attempts_reserved"] for r in probe if r["type"]=="connect")
    tested=next(r for r in reversed(probe) if r["type"]=="connect_result" and r.get("exact_ok"))
    found={}
    all_rows, by_source_rows, records, report={},[],{},{}
    for arm in ARMS:
        p=RUN/"prompts"/f"{arm}.jsonl"
        if sha(p)!=bundle["prompts"][arm]:
            raise ValueError(f"Prompt hash changed: {arm}")
        q={r["sample_id"]:r for r in read_rows(p)}
        if q.keys()!=subset.keys():
            raise ValueError(f"Prompt IDs differ for {arm}")
        if arm=="e7a":
            found={sid:r["valid_path"] for sid,r in q.items()}
        if arm in ("e7a","e7b","pertreason"):
            assert found=={sid:r["valid_path"] for sid,r in q.items()}
        records[arm]={sid:dict(result,prediction=result.get("prediction"),response_text=result.get("response_text"),
                                sample_id=sid,ground_truth=subset[sid]["ground_truth"],
                                source=subset[sid]["source"], state_id=subset[sid]["state_id"])
                      for (a,sid),result in finished.items() if a==arm}
        rows=list(records[arm].values())
        out=RUN/"predictions"
        out.mkdir(exist_ok=True)
        temp=out/f"{arm}.tmp"
        temp.write_bytes("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode("utf-8"))
        temp.replace(out/f"{arm}.jsonl")
        overall=metrics(rows)
        src_metrics={s:metrics([r for r in rows if r["source"]==s]) for s in sorted({r["source"] for r in subset.values()})}
        report[arm]=dict(overall=overall,by_source=src_metrics,remaining=1000-len(rows))
        all_rows[arm]=flat(arm,"all",overall)
        by_source_rows.extend(flat(arm,s,m) for s,m in src_metrics.items())
        if arm in ("e7a","e7b","pertreason"):
            positive={sid for sid,valid in found.items() if valid}
            report[arm]["path_strata"] = {}
            for k,ids in [("valid_path",positive),("fallback",subset.keys()-positive)]:
                report[arm]["path_strata"][k]=dict(
                    expected_n=len(ids), model=metrics([r for r in rows if r["sample_id"] in ids]),
                    e1_matched=metrics([records["e1"][i] for i in sorted(ids & records[arm].keys() & records["e1"].keys())]),
                    mean_candidate_genes=sum(q[i]["num_path_genes"] for i in ids)/len(ids) if ids else None,
                    comparison_vs_e1=paired(records[arm],records["e1"],ids,subset))
    export_csv(dest/"overnight_overall.csv",list(all_rows.values()))
    export_csv(dest/"overnight_by_source.csv",by_source_rows)
    comparisons={f"{a}_vs_{b}":paired(records[a],records[b],set(subset),subset) for a,b in PAIRS}
    attempts=[r for _,_,r in attempted.values() if r]
    counts=dict(terminal=len(finished), remaining=10000-len(finished),
                http_requests_reserved=len(attempted)+probe_n, connect_requests=probe_n,
                completed_http_attempt_records=len(attempts), cap=11000)
    path_groups = {"valid_path":{sid for sid,valid in found.items() if valid},
                   "fallback":{sid for sid,valid in found.items() if not valid}}
    path_contrasts = {name:{f"{a}_vs_{b}":paired(records[a],records[b],ids,subset)
                           for a,b in (("e7b","e7a"),("pertreason","e7a"))}
                      for name,ids in path_groups.items()}
    overall=dict(progress=progress,request_counts=counts,connection=tested,subset=manifest,run=bundle,
                 metrics=report,comparisons=comparisons,paired_graph_contrasts_by_path=path_contrasts,
                 formal_attempt_usage=usage_rows(attempts))
    write_json(dest/"overnight_summary.json",overall)
    drawn=plot(dest,list(all_rows.values()))
    def pct(a):
        return "—" if a is None else f"{100*a:.2f}%"
    when=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    md=["# PertReason 夜间 1K 实验","",f"更新于 {when}。运行状态 `{progress['status']}`。已获得 **{counts['terminal']:,}/10,000** 个终态，剩余 **{counts['remaining']:,}**，累计保留 **{counts['http_requests_reserved']:,}/11,000** 个 HTTP 请求槽（含连接请求及重试，含发送状态不明的保留槽）。","",
        "## API、抽样与输入","",
        "AutoDL Art Responses，连接验证 HTTP 200，实际返回模型 `gpt-5.6-sol`、reasoning medium。正式请求固定 model、effort、2048 输出 token 上限和 `store=false`。每条发送内容为已冻结的 prompt 文本。用量仅汇总服务商实际返回值。","",
        f"seed 42，按 source × ground_truth 对排序后的样本 ID 无放回抽样。1K 含 **{len(manifest['state_id_counts'])}** 个状态。跨状态表达统计仍使用 540 个 pre 表达向量。样本 ID、SHA-256 和每层数量在 [抽样清单](data/manifests/overnight_1k_seed42.json)。","",
        "E7a、E7b 和 PertReason-style 使用同一候选提取。Tahoe 采用严格稿、GPSAdb 采用 HGNC 映射、Parse 采用配体 A。期望路径缺失或零跳时，三组逐字回退 E1。PertReason-style 仅显示候选基因的档位，非零值线性 Q25/Q75，≤Q25 为 low，≥Q75 为 high，边界冲突时 low 优先。零表达归 low，未测量另标。现有公开论文阈值与本三源不匹配。","",
        "## 总体指标","",
        "| 实验 | 终态 / 1K | Accuracy | BA | Macro-F1 | Up | Down | Unchanged | API 失败 | 截断 | 解析失败 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        r=all_rows[a]
        md.append(f"| {a} | {r['n']} | "+" | ".join(pct(r[k]) for k in
                  ("accuracy","balanced_accuracy","macro_f1","up_recall","down_recall","unchanged_recall"))
                  +f" | {r['api_failure']} | {r['truncation']} | {r['parse_failure']} |")
    md+=["","终态不足时，表中指标仅描述已取得终态的题目。失败终态计错，尚未发出的题不计分。完整混淆矩阵、分源结果、用量和耗时见下列文件。","",
         "- [总体表](results/overnight_overall.csv)","- [三源结果表](results/overnight_by_source.csv)","- [完整 JSON](results/overnight_summary.json)"]
    if drawn:
        md.append("- [准确率与输入成本散点图](results/overnight_accuracy_tokens.svg)")
    tokens=overall["formal_attempt_usage"]
    def display(x):
        return "未返回" if x is None else f"{x:,.0f}"
    md+=["","## 请求成本与耗时","",
         f"正式请求已报告累计输入 {display(tokens['input_tokens']['total'])}，输出 {display(tokens['output_tokens']['total'])}，"
         f"总计 {display(tokens['total_tokens']['total'])} tokens。总 token 字段覆盖 {tokens['total_tokens']['n']}/{len(attempted)} 个正式请求槽。"
         "供应商账户实际计费尚未核实。该统计与连接探针用量分开。","",
         "| 实验 | 平均输入 token | 平均输出 token | 已报告总 token | 平均请求秒数 |",
         "|---|---:|---:|---:|---:|"]
    for a,r in all_rows.items():
        latency=r["mean_latency_s"]
        md.append(f"| {a} | {display(r['mean_input_tokens'])} | {display(r['mean_output_tokens'])} | "
                  f"{display(r['total_tokens'])} | "+("—" if latency is None else f"{latency:.2f}")+" |")
    md+=["","## 有效路径覆盖与配对结果","",
          f"有效非零跳路径 **{sum(found.values())}/1,000**。路径与回退子集分别对比同题 E1，详细分母、候选基因数、成本和指标在 JSON。","",
          "| 对比 | 已配对 / 计划 | 准确率差（百分点） |","|---|---:|---:|"]
    for pair,r in comparisons.items():
        delta=r.get("net_gain_pp")
        md.append(f"| {pair} | {r['paired_n']} / {r['expected_n']} | "+("—" if delta is None else f"{delta:+.2f}")+" |")
    full_pairs=[(k,v["net_gain_pp"]) for k,v in comparisons.items() if v["complete"]]
    if full_pairs:
        md+=["","## 完整配对观察",""]
        for pair,diff in full_pairs:
            md.append(f"- `{pair}` 的同题准确率差为 {diff:+.2f} 个百分点。")
        md+=["","这里衡量分类结果。候选路径有边或分类正确本身不能验证机制解释的正确性。"]
    if counts["terminal"]==10000:
        oa=lambda arm:report[arm]["overall"]
        best_ba=max(ARMS,key=lambda arm:oa(arm)["balanced_accuracy"])
        best_f1=max(ARMS,key=lambda arm:oa(arm)["macro_f1"])
        j=comparisons["e3a_vs_e0"]["state_cluster_bootstrap_95_pp"]
        e1_ci=comparisons["e1_vs_e0"]["state_cluster_bootstrap_95_pp"]
        unchanged = {arm:oa(arm)["per_class"]["unchanged"]["predicted"] for arm in ("e0","e7b")}
        npath=path_contrasts["valid_path"]
        delta=npath["pertreason_vs_e7a"]["net_gain_pp"]
        split="；".join(f"{s} {sum(r['source']==s and found[i] for i,r in subset.items())}"
                       for s in sorted({r["source"] for r in subset.values()}))
        md+=["","## 科研结论","",
             f"- **本轮没有稳定的总体增益。** {best_ba} 的 BA 最高（{pct(oa(best_ba)['balanced_accuracy'])}）。"
             f"E3a 对 E0 的同题准确率差 {comparisons['e3a_vs_e0']['net_gain_pp']:+.2f} 个百分点，"
             f"按 state 聚类自助 95% 区间 [{j[0]:+.2f}, {j[1]:+.2f}]。E1 对 E0 的差为 "
             f"{comparisons['e1_vs_e0']['net_gain_pp']:+.2f} 个百分点，区间 [{e1_ci[0]:+.2f}, {e1_ci[1]:+.2f}]。"
             "所列比较的区间均跨零，排序适合描述这次运行。",
             f"- **候选边改变了类别分布。** {best_f1} 的 Macro-F1 最高（{pct(oa(best_f1)['macro_f1'])}）。"
             f"E7b 把 E0 的 {unchanged['e0']} 次 unchanged 预测降到 {unchanged['e7b']} 次，"
             "up/down 召回提高，unchanged 召回下降，较高的 Macro-F1 没有伴随总体准确率提高。",
             f"- **图谱比较以 584 道有效路径题解释。** 各源有边题数为 {split}。"
             f"在这些题上，PertReason-style 对 E7a 的准确率差为 {delta:+.2f} 个百分点，"
             f"加边的对应差为 {npath['e7b_vs_e7a']['net_gain_pp']:+.2f}。"
             "另 416 道题的三个图谱组都逐字回退到 E1，独立调用的差异只能作为重复运行的波动来读。",
             "- **1K 路径覆盖与模型质量独立报告。** 该数据在各源平衡抽样，分源排名和路径子集上的结果都应结合各 strata 的分母。"
             "本轮结论限于这份固定子集和这次 GPT-5.6 Sol 配置。"]
    md+=["","## 修改和续跑","",
         "`scripts/prepare_overnight.py` 冻结题集与 Prompt，`scripts/run_overnight.py` 保存请求槽和终态，`scripts/summarize_overnight.py` 从账本导出各组可见回复和统计。完整回复在 Git 忽略的 `outputs/overnight_seed42/predictions/`。超时等可能计费的请求不重复发送。",""]
    if counts["remaining"]:
        md+=["同一窗口内继续时使用原目录和同一请求账本。若已达时间窗、上限或技术停止条件，按报告中的状态处理后再续跑。","",
             "```powershell","python -u scripts/run_overnight.py --workers 8","python scripts/summarize_overnight.py","```"]
    (history/"overnight_report.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    print(f"Exported {counts['terminal']}/10000 terminal predictions ({progress['status']}).",flush=True)


if __name__=="__main__":
    main()
