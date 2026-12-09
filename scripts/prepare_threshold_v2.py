"""Build versioned OmniPath inputs using pre-only 9K-calibrated thresholds."""
import csv
import importlib.util
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from build_cell_state_prompts import StateProfiler, assemble_prompt
from build_omnipath_cell_state import bfs_order_genes_and_edges, estimate_tau_low_no_gt
from build_mapped_omnipath_prompts import HEADER, graph_block
from calibrate_threshold_v2 import OUT, RUN, PRE, split_rows
from compare_path_coverage import KG, WORKER, init_worker, mapping_inputs, status_for
from prepare_overnight import ROOT, RUN as LEGACY_RUN, SUBSET, read_rows, sha, write_json

ARMS = {"e7a_v2": "e7a", "e7b_v2": "e7b", "pertreason_style_v2": "pertreason"}
FORMATTER = ROOT/"references/papers/author_release/model_prompt.py"
FORBIDDEN = re.compile(r"\b(?:ground[_ -]?truth|post[_ -]?perturbation|triplets_ref|oracle[_ -]?assisted|reference paths?)\b", re.I)


def same_search(expr, tau, jobs, depth):
    graph = WORKER["graph"]
    scores = {}
    paths_by_key = {}
    output = {}
    for sample_id, starts, target in jobs:
        key = (starts,target)
        if key not in paths_by_key:
            paths = ()
            if starts and target is not None:
                if starts not in scores:
                    scores[starts] = graph.compute_cell_weights_and_ppr(expr, tau, list(starts))
                paths = tuple(tuple(path) for path in graph.extract_diverse_paths(
                    list(starts), target, *scores[starts], max_paths=4, max_hops=depth))
            paths_by_key[key] = paths
        output[sample_id] = starts, target, paths_by_key[key]
    return output


def search_state(job):
    state, source, modality, perturbation, low, queries = job
    vals = WORKER["expression"][state]
    expr = dict(zip(WORKER["genes"], vals))
    nodes = [(sid,*mapping_inputs("curated", source, perturbation, target, WORKER)) for sid,target in queries]
    # Hold paths, weights, and stopping rules to phase 1 settings apart from the low cutoff.
    depth = 3 if modality == "chemical" else 4
    old = same_search(expr, estimate_tau_low_no_gt(vals), nodes, depth)
    new = same_search(expr, low, nodes, depth)
    return {sid:(old[sid],new[sid]) for sid, _ in queries}


def official_basal():
    reference=json.loads((FORMATTER.parent/"release_manifest.json").read_text(encoding="utf-8"))
    expected=next(r["sha256"] for r in reference["files"] if r["project_path"]==FORMATTER.relative_to(ROOT).as_posix())
    if sha(FORMATTER)!=expected:
        raise ValueError("Author formatter hash mismatch")
    spec=importlib.util.spec_from_file_location("pertreason_author_formatter", FORMATTER)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._basal_lines


def render_tiers(row, genes, edges, profile, threshold, basal_lines):
    cell, source, state = row["cell_context"], row["source"], row["state_id"]
    numbers = profile.state_expr[state]
    ix = profile.gene_to_idx
    basal = {g:numbers[ix[g]] for g in sorted(genes) if g in ix}
    cutoffs = {"ks_thr": {source: {cell: threshold["low"]}},
               "u_ks_thr": {source: {cell: threshold["high"]}}}
    # graph_block returns (source, relation, target) triples, matching the author's interface.
    lines = basal_lines(dict(input={"cell_type":cell}, basal_context=basal),
                        {"triplets_all":edges}, cutoffs, source)
    values = lines[2:] if lines else []
    rendered = dict(line[2:].split(": ",1) for line in values)
    if set(rendered)!=set(basal):
        raise ValueError("Author tier renderer did not cover the measured candidate set")
    missing = set(genes)-set(basal)
    values.extend(f"- {g}: not measured" for g in sorted(missing))
    rendered.update(dict.fromkeys(missing,"not measured"))
    return "\n".join([HEADER,*values]), rendered


def load_phase1():
    manifest = json.loads((LEGACY_RUN/"prompt_bundle.json").read_text(encoding="utf-8"))
    original = {}
    for arm in (*ARMS.values(),"e1"):
        file = LEGACY_RUN/"prompts"/f"{arm}.jsonl"
        if sha(file) != manifest["prompts"][arm]:
            raise ValueError(f"Original prompt digest mismatch: {arm}")
        original[arm] = {r["sample_id"]:r for r in read_rows(file)}
    return original


def write_jsonl(file, rows):
    with file.open("w",encoding="utf-8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")


def main():
    _, test = split_rows()
    thresholds_path = OUT/"calibrated_thresholds.json"
    calibration = json.loads(thresholds_path.read_text(encoding="utf-8"))
    if calibration["scope"]["pre_sha256"] != sha(PRE) or calibration["scope"]["test_sha256"] != sha(SUBSET):
        raise ValueError("Threshold source digest mismatch")
    thresholds = {r["sample_id"]:r for r in calibration["test_thresholds"]}
    ready = {sid:r for sid,r in thresholds.items() if r["status"] in ("fixed","predicted","regression_fallback")}
    renderable = ready
    by_state = defaultdict(list)
    for row in test:
        if row["sample_id"] in renderable:
            by_state[row["state_id"]].append(row)
    jobs = []
    for state, rows in by_state.items():
        params={(r["source"],r["modality"],r["perturbation"],renderable[r["sample_id"]]["low"]) for r in rows}
        if len(params)!=1:
            raise ValueError(f"Ambiguous state {state}")
        jobs.append((state,*next(iter(params)),[(r["sample_id"],r["effect_gene"]) for r in rows]))
    print(f"Searching {len(renderable)}/{len(test)} offline queries in {len(jobs)} states.",flush=True)
    comparisons = {}
    with ProcessPoolExecutor(max_workers=5, initializer=init_worker) as pool:
        for i,found in enumerate(pool.map(search_state,jobs),1):
            comparisons.update(found)
            if i%100==0:
                print(f"Completed {i}/{len(jobs)} graph states.",flush=True)

    init_worker()
    graph = WORKER["graph"]
    profile = StateProfiler(WORKER["genes"], WORKER["expression"])
    author = official_basal()
    frozen_old = load_phase1()
    prompts={key:[] for key in ARMS}
    differences, samples = [], {}
    counts, changes = defaultdict(Counter), Counter()
    for row in test:
        sid = row["sample_id"]
        threshold = thresholds[sid]
        insert = frozen_old["e1"][sid]["prompt"]
        old_record = frozen_old["e7a"][sid]
        status = counts[row["source"]]
        status["all"] += 1
        status["old_path_all"] += old_record["valid_path"]
        status["blocked"] += sid not in ready
        if sid not in renderable:
            differences.append(dict(sample_id=sid, source=row["source"], threshold_status=threshold["status"],
                                    old_status=old_record["retrieval_status"], new_status="threshold_unavailable"))
            continue
        old, new = comparisons[sid]
        os, ns = status_for(*old), status_for(*new)
        old_genes = bfs_order_genes_and_edges(old[2],old[0],graph)[0] if os=="nonzero_hop" else []
        if os!=old_record["retrieval_status"] or old_genes!=old_record["candidate_genes"]:
            raise ValueError(f"Original path re-render differs from frozen record: {sid}")
        valid = ns=="nonzero_hop"
        tiers, genes, edges = {}, [], []
        text = dict.fromkeys(ARMS,insert)
        if valid:
            a,genes,edges = graph_block(row,new,profile,graph,False)
            b,genes_b,edges_b = graph_block(row,new,profile,graph,True)
            assert (genes_b,edges_b)==(genes,edges) and b.startswith(a+"\n\n")
            tier_section, tiers = render_tiers(row,genes,edges,profile,threshold,author)
            text = {k:assemble_prompt(row,"",data) for k,data in zip(ARMS,(a,b,tier_section))}
        original_tiers = {}
        if os=="nonzero_hop":
            heading = frozen_old["pertreason"][sid]["prompt"].split(HEADER+"\n",1)[1].split("\n\n",1)[0]
            original_tiers = dict(line[2:].split(": ",1) for line in heading.splitlines())
        common = set(original_tiers)&set(tiers)
        flips = sum(original_tiers[g]!=tiers[g] for g in common)
        changes.update((original_tiers[g]+" -> "+tiers[g]) for g in common)
        status["compared"]+=1
        status["old_path_compared"]+=os=="nonzero_hop"
        status["new_path_compared"]+=valid
        status["changed_ordered_paths"]+=old[2]!=new[2]
        status["changed_path_sets"]+=set(old[2])!=set(new[2])
        status["changed_candidate_gene_sets"]+=set(genes)!=set(old_genes)
        status["old_candidate_genes"]+=len(old_genes)
        status["new_candidate_genes"]+=len(genes)
        status["shared_tier_labels"]+=len(common)
        status["changed_tier_labels"]+=flips
        status["gained_path"]+=valid and os!="nonzero_hop"
        status["lost_path"]+=not valid and os=="nonzero_hop"
        targets=set(graph.id_to_node[node] for node in new[0])
        status["old_candidates_include_target_gene"]+=row["effect_gene"] in old_genes
        status["new_candidates_include_target_gene"]+=row["effect_gene"] in genes
        status["old_candidates_include_any_mapped_seed"]+=bool(targets&set(old_genes))
        status["new_candidates_include_any_mapped_seed"]+=bool(targets&set(genes))
        differences.append(dict(sample_id=sid,source=row["source"],threshold_status=threshold["status"],
                                old_status=os,new_status=ns,low=threshold["low"],high=threshold["high"],
                                old_path_count=len(old[2]),new_path_count=len(new[2]),
                                ordered_paths_changed=old[2]!=new[2],path_set_changed=set(old[2])!=set(new[2]),
                                old_candidate_genes=len(old_genes),new_candidate_genes=len(genes),
                                genes_added=";".join(sorted(set(genes)-set(old_genes))),
                                genes_removed=";".join(sorted(set(old_genes)-set(genes))),
                                common_genes=len(common),tier_changes=flips))
        shared=dict(retrieval_status=ns,valid_path=valid,candidate_genes=genes,
                    candidate_paths=[[graph.id_to_node[node] for node in path] for path in new[2]],
                    num_path_genes=len(genes),num_path_edges=len(edges),num_paths=len(new[2]),
                    tau_low=threshold["low"],tau_high=threshold["high"],threshold_origin=threshold["threshold_origin"],
                    threshold_status=threshold["status"])
        for arm,prompt in text.items():
            assert not FORBIDDEN.search(prompt)
            assert prompt.split("## Question",1)[1] == row["prompt"].strip().split("## Question",1)[1]
            prompts[arm].append(dict(sample_id=sid, prompt=prompt, **shared))
        sample_key=(row["source"],valid)
        if sample_key not in samples or (threshold["status"]=="regression_fallback" and samples[sample_key]["threshold_status"]!="regression_fallback"):
            samples[sample_key]=dict(sample_id=sid, source=row["source"], valid_path=valid, threshold_status=threshold["status"],
                                     phase1={key:frozen_old[arm][sid]["prompt"] for key,arm in ARMS.items()},
                                     calibrated=text,thresholds=[threshold["low"],threshold["high"]])

    assert len(differences)==len(test)
    assert all({r["sample_id"] for r in rows}==renderable.keys() for rows in prompts.values())
    assert all({k:v for k,v in a.items() if k!="prompt"}=={k:v for k,v in b.items() if k!="prompt"}=={k:v for k,v in c.items() if k!="prompt"}
               for a,b,c in zip(*prompts.values()))
    directory = RUN/"prompts"
    directory.mkdir(parents=True,exist_ok=True)
    for arm,rows in prompts.items():
        write_jsonl(directory/f"{arm}.jsonl",rows)
    fields = list(dict.fromkeys(k for row in differences for k in row))
    with (OUT/"candidate_differences.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(differences)
    write_jsonl(RUN/"prompt_examples_old_vs_v2.jsonl",samples.values())
    write_json(OUT/"offline_acceptance.json",dict(
        required=len(test), prompt_count_per_arm=len(renderable), eligible_per_arm=len(ready), ready_for_full_run=len(ready)==len(test),
        blocked=[r for r in thresholds.values() if r["sample_id"] not in ready],
        counts_by_source={k:dict(v) for k,v in counts.items()}, tier_transitions=dict(changes)))
    upstream=[PRE,FORMATTER,thresholds_path,SUBSET,KG/"omnipath_edges.tsv.gz",
              KG/"tahoe/drug_targets_omnipath.json",KG/"parse/cytokine_mapping_curated.json",KG/"gpsadb/symbol_mapping.json",
              ROOT/"scripts/calibrate_threshold_v2.py",ROOT/"scripts/prepare_threshold_v2.py",
              ROOT/"scripts/build_omnipath_cell_state.py",ROOT/"scripts/build_cell_state_prompts.py",
              ROOT/"scripts/build_mapped_omnipath_prompts.py",ROOT/"scripts/compare_path_coverage.py"]
    write_json(RUN/"offline_prompt_bundle.json",dict(status="ready" if len(ready)==len(test) else "offline_only_calibration_blocked",
        required=len(test), count_per_arm=len(renderable), eligible_per_arm=len(ready), upstream_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in upstream},
        prompts={arm:sha(directory/f"{arm}.jsonl") for arm in ARMS},
        original_bundle_sha256=sha(LEGACY_RUN/"prompt_bundle.json"),
        graph_settings=dict(beta=10,delta_src=.05,delta_tgt=.5,epsilon_w=1e-9,alpha=.85,max_iter=35,
                            convergence_tol=1e-4,epsilon_c=1e-4,depth_chemical=3,depth_other=4,K=4,penalty_lambda=2)))
    print(f"Frozen {len(renderable)} offline inputs per arm, {len(test)-len(ready)} ineligible for full inference.", flush=True)


if __name__ == "__main__":
    main()
