"""Render E7 for an explicit reviewed mapping, using the shared offline graph core."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from build_cell_state_prompts import StateProfiler, assemble_prompt
from build_omnipath_cell_state import bfs_order_genes_and_edges
from compare_path_coverage import WORKER, compute_state, init_worker, read_rows, status_for


HEADER = "## Basal Expression Context (OmniPath Candidate Pathway Genes, pre-perturbation)"
FALLBACK_NOTE = "\n- Note: No directed candidate pathway connecting perturbation to effect gene was retrieved from OmniPath."


def graph_block(row, found, profile, graph, include_edges):
    starts, _, paths = found
    if not paths:
        return profile.anchor_block(row) + FALLBACK_NOTE, [], []
    genes, edges = bfs_order_genes_and_edges(paths, starts, graph)
    sid = row["state_id"]
    block = HEADER + "\n" + "\n".join("- " + profile.gene_stats_str(sid, g) for g in genes)
    if include_edges:
        visible = []
        if row["modality"] == "chemical":
            used = {node for path in paths for node in path}
            visible.extend(f"- {row['perturbation']} targets {graph.id_to_node[s]}" for s in starts if s in used)
        visible.extend(f"- {a} {rel} {b}" for a, rel, b in edges)
        block += "\n\n## Retrieved Cell-Conditioned Candidate Pathways (OmniPath)"
        if visible:
            block += "\n" + "\n".join(visible)
    return block, genes, edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mapping", required=True, choices=("curated", "curated_parse_receptor"))
    parser.add_argument("--mode", required=True, choices=("path_genes_only", "path_genes_and_edges"))
    args = parser.parse_args()
    init_worker()
    graph = WORKER["graph"]
    profile = StateProfiler(WORKER["genes"], WORKER["expression"])
    by_state = defaultdict(list)
    for row in read_rows(args.input):
        by_state[row["state_id"]].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for sid, rows in sorted(by_state.items()):
            params = {(r["source"], r["modality"], r["perturbation"]) for r in rows}
            if len(params) != 1:
                raise ValueError(f"Inconsistent queries within {sid}")
            source, modality, perturbation = params.pop()
            query = [(r["sample_id"], r["effect_gene"]) for r in rows]
            candidates = compute_state((sid, source, modality, perturbation, query, (args.mapping,)))
            for r in sorted(rows, key=lambda x: x["sample_id"]):
                found = candidates[r["sample_id"]][args.mapping]
                block, genes, edges = graph_block(r, found, profile, graph, args.mode == "path_genes_and_edges")
                starts, target, paths = found
                meta = dict(format="e7_omnipath_" + args.mode, mode=args.mode, mapping=args.mapping,
                            retrieval_status=status_for(*found), omnipath_path_found=bool(paths),
                            start_genes=[graph.id_to_node[g] for g in starts],
                            graph_target=graph.id_to_node[target] if target is not None else None,
                            num_paths=len(paths), num_path_genes=len(genes), num_path_edges=len(edges))
                record = dict(r, prompt=assemble_prompt(r, "", block), format_meta=meta)
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {sum(map(len, by_state.values()))} prompts using {args.mapping}: {args.output}")


if __name__ == "__main__":
    main()
