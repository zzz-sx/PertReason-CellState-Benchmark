"""Compare frozen graph mappings using the original OmniPath search core."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from build_cell_state_prompts import load_pre_expression
from build_omnipath_cell_state import OmniPathGraph, estimate_tau_low_no_gt, resolve_start_genes


ROOT = Path(__file__).resolve().parents[1]
KG = ROOT / "data/knowledge_graphs"
PROFILES = ("original", "curated", "curated_parse_receptor")
WORKER = {}
STATUSES = ("no_start", "no_target", "unreachable", "zero_hop", "nonzero_hop")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def init_worker():
    graph = OmniPathGraph(KG / "omnipath_edges.tsv.gz")
    genes, expression = load_pre_expression(ROOT / "data/raw/pre_perturbation_union.csv")
    WORKER.update(graph=graph, genes=genes, expression=expression,
                  original_drug=read_json(KG / "tahoe/drug_targets_seed.json"),
                  curated_drug=read_json(KG / "tahoe/drug_targets_omnipath.json"),
                  original_ligand=read_json(KG / "parse/cytokine_mapping_original.json"),
                  curated_ligand=read_json(KG / "parse/cytokine_mapping_curated.json"),
                  receptor=read_json(KG / "parse/receptor_entry_existing_edges.json"),
                  aliases=read_json(KG / "gpsadb/symbol_mapping.json"))


def mapping_inputs(profile, source, perturbation, target, data):
    graph = data["graph"]
    if profile == "original":
        drug_map, ligand_map = data["original_drug"], data["original_ligand"]
    else:
        drug_map, ligand_map = data["curated_drug"], data["curated_ligand"]
        if source == "GPSAdb-2.0":
            perturbation = data["aliases"].get(perturbation, perturbation)
            target = data["aliases"].get(target, target)
    seeds = resolve_start_genes({"source": source, "perturbation": perturbation}, graph, ligand_map, drug_map)
    if profile == "curated_parse_receptor" and source == "Parse-10M-PBMC":
        seeds = list(dict.fromkeys([*seeds, *data["receptor"][perturbation]]))
    return tuple(graph.node_to_id[g] for g in seeds), graph.node_to_id.get(target)


def status_for(starts, target, paths):
    if not starts:
        return "no_start"
    if target is None:
        return "no_target"
    if not paths:
        return "unreachable"
    return "nonzero_hop" if any(len(path) > 1 for path in paths) else "zero_hop"


def compute_state(job):
    state, source, modality, perturbation, queries, profiles = job
    graph = WORKER["graph"]
    vals = WORKER["expression"][state]
    expr = dict(zip(WORKER["genes"], vals))
    tau = estimate_tau_low_no_gt(vals)
    depth = 3 if modality == "chemical" else 4
    scores, paths_by_key, output = {}, {}, {}
    for sample_id, target_gene in queries:
        result = {}
        for profile in profiles:
            starts, target = mapping_inputs(profile, source, perturbation, target_gene, WORKER)
            key = (starts, target)
            if key not in paths_by_key:
                paths = ()
                if starts and target is not None:
                    if starts not in scores:
                        scores[starts] = graph.compute_cell_weights_and_ppr(expr, tau, list(starts))
                    paths = tuple(tuple(x) for x in graph.extract_diverse_paths(
                        list(starts), target, *scores[starts], max_paths=4, max_hops=depth))
                paths_by_key[key] = paths
            paths = paths_by_key[key]
            result[profile] = (starts, target, paths)
        output[sample_id] = result
    return output


def add_metrics(c, starts, target, paths):
    c["questions"] += 1
    c["start_present"] += bool(starts)
    c["target_present"] += target is not None
    c["target_absent"] += target is None
    c[status_for(starts, target, paths)] += 1
    c["candidate_paths"] += len(paths)
    c["path_hops_sum"] += sum(len(p)-1 for p in paths)
    c["candidate_genes_sum"] += len({g for p in paths for g in p})


def compare_metrics(c, old, new):
    old_status, new_status = status_for(*old), status_for(*new)
    c["questions"] += 1
    c["changed_start_set"] += set(old[0]) != set(new[0])
    c["changed_target_node"] += old[1] != new[1]
    c["changed_ordered_candidate_paths"] += old[2] != new[2]
    c["changed_candidate_path_set"] += set(old[2]) != set(new[2])
    c["changed_path_set_when_both_nonzero"] += (old_status == new_status == "nonzero_hop" and
                                                set(old[2]) != set(new[2]))
    c["gained_nonzero_hop"] += old_status != "nonzero_hop" and new_status == "nonzero_hop"
    c["lost_nonzero_hop"] += old_status == "nonzero_hop" and new_status != "nonzero_hop"


def report(rows, by_id, profiles):
    stats, delta = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        # Labels are read only here, after candidate paths have been computed.
        source, label, typ = (row[k] for k in ("source", "ground_truth", "intervention_type"))
        strata = [("all", "all"), ("source", source), ("label", label), ("intervention_type", typ),
                  ("source_label", f"{source} | {label}"), ("source_intervention_type", f"{source} | {typ}"),
                  ("source_label_intervention_type", f"{source} | {label} | {typ}")]
        if source == "Tahoe-100M":
            strata.append(("tahoe_drug", row["perturbation"]))
        found = by_id[row["sample_id"]]
        for level, value in strata:
            for profile in profiles:
                add_metrics(stats[level, value, profile], *found[profile])
                if profile != "original" and "original" in found:
                    compare_metrics(delta[level, value, profile], found["original"], found[profile])
    summaries = []
    for (level, value, profile), c in sorted(stats.items()):
        q = c["questions"]
        assert sum(c[s] for s in STATUSES)==q
        summaries.append(dict(stratum=level, value=value, profile=profile,
                              **{s:c[s] for s in STATUSES}, **{k:c[k] for k in
                                  ("questions","start_present","target_present","target_absent","candidate_paths")},
                              start_rate=c["start_present"]/q, target_rate=c["target_present"]/q,
                              nonzero_hop_rate=c["nonzero_hop"]/q, paths_per_question=c["candidate_paths"]/q,
                              mean_hops_per_candidate_path=c["path_hops_sum"]/c["candidate_paths"] if c["candidate_paths"] else None,
                              mean_candidate_genes_per_question=c["candidate_genes_sum"]/q,
                              mean_candidate_genes_when_found=c["candidate_genes_sum"]/(c["nonzero_hop"]+c["zero_hop"])
                              if c["nonzero_hop"]+c["zero_hop"] else None))
    return {"metrics": summaries, "deltas_vs_original":[dict(stratum=a,value=b,profile=c,**counts)
                                                       for (a,b,c),counts in sorted(delta.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--dataset", choices=("full", "development"), default="full")
    parser.add_argument("--limit-states", type=int)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    parser.add_argument("--output", default=ROOT / "results/path_coverage_phase1.json", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.workers < 1 or args.limit_states is not None and args.limit_states < 1:
        parser.error("Workers and optional state limit must be positive")
    started = time.monotonic()
    dev = read_rows(ROOT / "data/subsets/dev_balanced_1512_seed42.jsonl")
    full = read_rows(ROOT / "data/raw/nopath_test_10k.jsonl") if args.dataset == "full" else dev
    states = defaultdict(list)
    for row in full:
        states[row["state_id"]].append(row)
    jobs = []
    chosen = sorted(states)[:args.limit_states]
    for state in chosen:
        group = states[state]
        parameters = {(r["source"], r["modality"], r["perturbation"]) for r in group}
        if len(parameters) != 1:
            raise ValueError(f"Inconsistent graph queries within state {state}")
        source, modality, perturbation = parameters.pop()
        jobs.append((state,source,modality,perturbation,
                     [(r["sample_id"],r["effect_gene"]) for r in group],tuple(args.profiles)))
    by_id = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        for i, state_result in enumerate(pool.map(compute_state, jobs), 1):
            by_id.update(state_result)
            if i%30==0 or i==len(jobs):
                print(f"{i}/{len(jobs)} states, {len(by_id)} queries, {time.monotonic()-started:.1f}s", flush=True)
    dev_ids = {r["sample_id"] for r in dev}
    if args.dataset == "full":
        datasets = {"10k": [r for r in full if r["sample_id"] in by_id],
                    "dev1512": [r for r in full if r["sample_id"] in by_id and r["sample_id"] in dev_ids]}
    else:
        datasets = {"dev1512": [r for r in dev if r["sample_id"] in by_id]}
    output = {name: report(rows,by_id,args.profiles) for name, rows in datasets.items() if rows}
    mapping_versions = {source: read_json(KG / source / "manifest.json")["files"]
                        for source in ("tahoe","parse","gpsadb")}
    output["run"] = {"dataset":args.dataset,"profiles":args.profiles,"states":len(chosen),
                     "observed_questions":len(by_id),"elapsed_seconds":round(time.monotonic()-started,2),
                     "mapping_artifacts":mapping_versions,
                     "target_graph_only_normalization": "GPS HGNC aliases; expression columns unchanged",
                     "mean_hops_definition":"graph edge count, candidate paths including zero-hop, no prefixed chemical edge"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
