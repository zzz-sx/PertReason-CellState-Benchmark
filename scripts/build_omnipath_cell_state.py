#!/usr/bin/env python3
"""PertReason-style OmniPath Cell-State Extractor (leakage-free inference-time version).

Implements PertReason paper Appendix A.3.2 & A.3.3 strictly WITHOUT ground-truth sign filtering
(Appendix A.3.4 uses ground-truth labels to build oracle references and MUST NOT be used at test time):

1. Cell-state-conditioned edge weights (A.3.2):
   gamma_src(u) = max(sigmoid(beta * (b_u - tau_low)), delta_src)
   gamma_tgt(v) = delta_tgt + (1 - delta_tgt) * sigmoid(beta * (b_v - tau_low))
   w_cond(u, v) = w_base(u, v) * gamma_src(u) * gamma_tgt(v) + eps_w
   Defaults: beta=10.0, delta_src=0.05, delta_tgt=0.5, eps_w=1e-9.
   tau_low is estimated strictly from pre_perturbation expression (no ground-truth labels).

2. Perturbation-centered Personalized PageRank (A.3.3):
   p = (1 - alpha) * s + alpha * P^T p   (alpha=0.85, max_iter=35, tol=1e-4)

3. Iterative penalty-diversified Dijkstra (A.3.3):
   cost(u, v) = 1 / (w_eff(u, v) * p_u * p_v + eps_c),  eps_c=1e-4
   Extracts up to K=4 diverse paths within max hop depth D_max=4, dividing visited edge weights
   by lambda=2.0 after each extracted path, and pruning duplicate / superset paths.

Output modes (--mode):
  - path_genes_only      (E7a): Feed ONLY the pre-perturbation basal expression of OmniPath
                                participating pathway genes (no edges shown in prompt).
  - path_genes_and_edges (E7b): Feed BOTH participating genes' basal expression AND the
                                candidate cell-conditioned OmniPath edges (PertReason default).
"""

import argparse
from collections import Counter, defaultdict, deque
import gzip
import heapq
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Set, Tuple

from build_cell_state_prompts import StateProfiler, load_pre_expression

EDGE_LABEL_MAP = {1: "activates", -1: "inhibits", 0: "regulates"}


def sigmoid_clamped(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


class OmniPathGraph:
    """Compact integer-indexed directed graph loaded from omnipath_edges.tsv.gz."""

    def __init__(self, edges_path: Path):
        self.node_to_id: Dict[str, int] = {}
        self.id_to_node: List[str] = []
        self.out_edges: List[List[Tuple[int, float, int]]] = []  # u -> [(v, w_base, sign)]
        self.in_nodes: List[List[int]] = []  # v -> [u, ...] for exact backward reachability pruning
        self.edge_base_weight: Dict[Tuple[int, int], float] = {}
        self.edge_sign: Dict[Tuple[int, int], int] = {}

        def get_id(name: str) -> int:
            nid = self.node_to_id.get(name)
            if nid is None:
                nid = len(self.id_to_node)
                self.node_to_id[name] = nid
                self.id_to_node.append(name)
                self.out_edges.append([])
                self.in_nodes.append([])
            return nid

        opener = gzip.open if edges_path.suffix == ".gz" else open
        n_edges = 0
        with opener(edges_path, "rt", encoding="utf-8") as f:
            header = f.readline()
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                u = get_id(parts[0])
                v = get_id(parts[1])
                sign = int(parts[2])
                w_base = float(parts[4])
                self.out_edges[u].append((v, w_base, sign))
                self.in_nodes[v].append(u)
                self.edge_base_weight[(u, v)] = w_base
                self.edge_sign[(u, v)] = sign
                n_edges += 1
        self.num_nodes = len(self.id_to_node)
        self.num_edges = n_edges

    def compute_cell_weights_and_ppr(
        self,
        expr_by_gene: Dict[str, float],
        tau_low: float,
        start_ids: List[int],
        beta: float = 10.0,
        delta_src: float = 0.05,
        delta_tgt: float = 0.5,
        eps_w: float = 1e-9,
        alpha: float = 0.85,
        max_iter: int = 35,
        tol: float = 1e-4,
    ) -> Tuple[List[float], List[float], Dict[int, float]]:
        """Precompute node gates (gamma_src, gamma_tgt) and perturbation-centered PPR scores."""
        n = self.num_nodes
        gamma_src = [delta_src] * n
        gamma_tgt = [delta_tgt] * n
        for nid, gene in enumerate(self.id_to_node):
            b = expr_by_gene.get(gene, 0.0)
            s = sigmoid_clamped(beta * (b - tau_low))
            gamma_src[nid] = s if s > delta_src else delta_src
            gamma_tgt[nid] = delta_tgt + (1.0 - delta_tgt) * s

        # Sparse power iteration for PPR on the cell-conditioned transition matrix
        inv_k = 1.0 / len(start_ids)
        p: Dict[int, float] = {u: inv_k for u in start_ids}
        out_sum_cache: Dict[int, float] = {}

        for _ in range(max_iter):
            new_p: Dict[int, float] = defaultdict(float)
            for u in start_ids:
                new_p[u] += (1.0 - alpha) * inv_k

            for u, pu in p.items():
                if pu < 1e-12:
                    continue
                nbrs = self.out_edges[u]
                if not nbrs:
                    continue
                gs_u = gamma_src[u]
                row_sum = out_sum_cache.get(u)
                if row_sum is None:
                    rs = 0.0
                    for v, wb, _ in nbrs:
                        rs += wb * gs_u * gamma_tgt[v] + eps_w
                    row_sum = rs
                    out_sum_cache[u] = row_sum
                scale = alpha * pu / row_sum
                for v, wb, _ in nbrs:
                    w = wb * gs_u * gamma_tgt[v] + eps_w
                    new_p[v] += scale * w

            # L1 convergence check
            diff = 0.0
            for u, val in new_p.items():
                diff += abs(val - p.get(u, 0.0))
            for u, val in p.items():
                if u not in new_p:
                    diff += abs(val)
            p = dict(new_p)
            if diff < tol:
                break

        return gamma_src, gamma_tgt, p

    def _backward_reachable_layers(self, target_id: int, max_hops: int) -> List[Set[int]]:
        """Exact backward reachability sets: layer[d] = nodes that can reach target_id in <= d hops."""
        layers: List[Set[int]] = [{target_id}]
        frontier = {target_id}
        for _ in range(max_hops):
            nxt = set(layers[-1])
            new_frontier = set()
            for v in frontier:
                for u in self.in_nodes[v]:
                    if u not in nxt:
                        nxt.add(u)
                        new_frontier.add(u)
            layers.append(nxt)
            frontier = new_frontier
            if not frontier:
                break
        while len(layers) <= max_hops:
            layers.append(layers[-1])
        return layers

    def extract_diverse_paths(
        self,
        start_ids: List[int],
        target_id: int,
        gamma_src: List[float],
        gamma_tgt: List[float],
        ppr: Dict[int, float],
        max_paths: int = 4,
        max_hops: int = 4,
        penalty_lambda: float = 2.0,
        eps_w: float = 1e-9,
        eps_c: float = 1e-4,
    ) -> List[List[int]]:
        """Iterative penalty-diversified Dijkstra with exact hop-depth backward pruning (PertReason A.3.3)."""
        if target_id in start_ids:
            return [[target_id]]

        # Exact pruning: only explore nodes that can still reach target_id within remaining hops
        can_reach = self._backward_reachable_layers(target_id, max_hops)
        valid_starts = [s for s in start_ids if s in can_reach[max_hops]]
        if not valid_starts:
            return []

        edge_penalty: Dict[Tuple[int, int], float] = {}
        raw_paths: List[List[int]] = []

        for _ in range(max_paths):
            # Dijkstra over state (node, hops)
            best_cost: Dict[Tuple[int, int], float] = {}
            parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
            pq: List[Tuple[float, int, int]] = []  # (cost, hops, node)

            for s in valid_starts:
                best_cost[(s, 0)] = 0.0
                heapq.heappush(pq, (0.0, 0, s))

            found_state: Optional[Tuple[int, int]] = None
            while pq:
                cost, hops, u = heapq.heappop(pq)
                if cost > best_cost.get((u, hops), float("inf")):
                    continue
                if u == target_id:
                    found_state = (u, hops)
                    break
                if hops >= max_hops:
                    continue

                gs_u = gamma_src[u]
                pu = ppr.get(u, 0.0)
                nh = hops + 1
                rem = max_hops - nh

                if rem == 0:
                    # Only direct edge (u, target_id) can finish in 1 remaining hop
                    wb = self.edge_base_weight.get((u, target_id))
                    if wb is not None:
                        w = wb * gs_u * gamma_tgt[target_id] + eps_w
                        pen = edge_penalty.get((u, target_id), 1.0)
                        w_eff = w / pen
                        pv = ppr.get(target_id, 0.0)
                        nc = cost + 1.0 / (w_eff * pu * pv + eps_c)
                        st = (target_id, nh)
                        if nc < best_cost.get(st, float("inf")):
                            best_cost[st] = nc
                            parent[st] = (u, hops)
                            heapq.heappush(pq, (nc, nh, target_id))
                    continue

                allowed_next = can_reach[rem]
                for v, wb, _ in self.out_edges[u]:
                    if v not in allowed_next:
                        continue
                    w = wb * gs_u * gamma_tgt[v] + eps_w
                    pen = edge_penalty.get((u, v), 1.0)
                    w_eff = w / pen
                    pv = ppr.get(v, 0.0)
                    ec = 1.0 / (w_eff * pu * pv + eps_c)
                    nc = cost + ec
                    st = (v, nh)
                    if nc < best_cost.get(st, float("inf")):
                        best_cost[st] = nc
                        parent[st] = (u, hops)
                        heapq.heappush(pq, (nc, nh, v))

            if found_state is None:
                break

            # Reconstruct path (check simple path)
            path = []
            cur = found_state
            while True:
                path.append(cur[0])
                if cur not in parent:
                    break
                cur = parent[cur]
            path.reverse()

            # Apply multiplicative edge penalty for next iteration
            for a, b in zip(path[:-1], path[1:]):
                edge_penalty[(a, b)] = edge_penalty.get((a, b), 1.0) * penalty_lambda

            raw_paths.append(path)

        # Prune duplicates and complete supersets (edge-set containment), matching PertReason A.3.3
        unique_paths: List[List[int]] = []
        seen = set()
        for p in raw_paths:
            tp = tuple(p)
            if tp not in seen:
                seen.add(tp)
                unique_paths.append(p)

        edge_sets = [set(zip(p[:-1], p[1:])) for p in unique_paths]
        pruned: List[List[int]] = []
        for i, p in enumerate(unique_paths):
            es_i = edge_sets[i]
            is_superset = any(
                i != j and edge_sets[j] and edge_sets[j].issubset(es_i)
                for j in range(len(unique_paths))
            )
            if not is_superset:
                pruned.append(p)
        return pruned


def estimate_tau_low_no_gt(vals: List[float], nonzero_quantile: float = 0.25) -> float:
    """Estimate cell-specific tau_low strictly from pre-perturbation expression (NO GT labels)."""
    nz = sorted(v for v in vals if v > 0.0)
    if not nz:
        return 0.0
    idx = min(len(nz) - 1, max(0, int(len(nz) * nonzero_quantile)))
    return nz[idx]


def resolve_start_genes(
    row: dict,
    graph: OmniPathGraph,
    cytokine_map: Dict[str, List[str]],
    drug_map: Dict[str, List[str]],
) -> List[str]:
    pert = row["perturbation"]
    src = row["source"]
    cands: List[str] = []
    if pert in graph.node_to_id:
        cands.append(pert)
    if src == "Parse-10M-PBMC" or pert in cytokine_map:
        cands.extend(cytokine_map.get(pert, []))
    if src == "Tahoe-100M" or pert in drug_map:
        cands.extend(drug_map.get(pert, []))
    # Deduplicate while preserving order & filtering to OmniPath nodes
    seen = set()
    valid = []
    for g in cands:
        if g in graph.node_to_id and g not in seen:
            seen.add(g)
            valid.append(g)
    return valid


def bfs_order_genes_and_edges(
    paths: List[List[int]],
    start_ids: List[int],
    graph: OmniPathGraph,
) -> Tuple[List[str], List[Tuple[str, str, str]]]:
    """Order participating genes and unique directed edges via BFS from start nodes."""
    adj_sub: Dict[int, List[int]] = defaultdict(list)
    edge_set: Set[Tuple[int, int]] = set()
    for p in paths:
        for a, b in zip(p[:-1], p[1:]):
            if (a, b) not in edge_set:
                edge_set.add((a, b))
                adj_sub[a].append(b)

    visited: Set[int] = set()
    gene_order: List[str] = []
    edge_order: List[Tuple[str, str, str]] = []
    seen_edges: Set[Tuple[int, int]] = set()

    q = deque()
    for s in start_ids:
        if s in adj_sub or any(s in p for p in paths):
            if s not in visited:
                visited.add(s)
                q.append(s)

    while q:
        u = q.popleft()
        gene_order.append(graph.id_to_node[u])
        for v in adj_sub.get(u, []):
            if (u, v) not in seen_edges:
                seen_edges.add((u, v))
                sign = graph.edge_sign.get((u, v), 0)
                rel = EDGE_LABEL_MAP.get(sign, "regulates")
                edge_order.append((graph.id_to_node[u], rel, graph.id_to_node[v]))
            if v not in visited:
                visited.add(v)
                q.append(v)

    return gene_order, edge_order


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/dev_balanced_1512_seed42.jsonl"))
    parser.add_argument("--pre_csv", type=Path, default=Path("data/pre_perturbation_union.csv"))
    parser.add_argument("--omnipath_edges", type=Path, default=Path("data/knowledge_graphs/omnipath_edges.tsv.gz"))
    parser.add_argument("--cytokine_map", type=Path, default=Path("data/knowledge_graphs/cytokine_to_genes.json"))
    parser.add_argument("--drug_map", type=Path, default=Path("data/knowledge_graphs/tahoe_drug_targets_seed.json"))
    parser.add_argument(
        "--mode",
        required=True,
        choices=["path_genes_only", "path_genes_and_edges"],
        help="path_genes_only (E7a) outputs only basal expr of OmniPath pathway genes; "
        "path_genes_and_edges (E7b) also includes candidate cell-conditioned OmniPath edges.",
    )
    parser.add_argument("--max_paths", type=int, default=4, help="K diverse paths (PertReason default: 4)")
    parser.add_argument("--max_hops", type=int, default=4, help="Max hop depth D_max (PertReason default: 4)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=int, default=1)
    args = parser.parse_args()

    t0 = time.time()
    print(f"Loading OmniPath graph from {args.omnipath_edges}...")
    graph = OmniPathGraph(args.omnipath_edges)
    print(f"Loaded OmniPath: {graph.num_nodes} nodes, {graph.num_edges} directed edges ({time.time()-t0:.1f}s)")

    cytokine_map = json.loads(args.cytokine_map.read_text(encoding="utf-8")) if args.cytokine_map.exists() else {}
    drug_map = json.loads(args.drug_map.read_text(encoding="utf-8")) if args.drug_map.exists() else {}

    rows = [json.loads(line) for line in args.input.open("r", encoding="utf-8") if line.strip()]
    genes, state_expr = load_pre_expression(args.pre_csv)
    profiler = StateProfiler(genes, state_expr)

    # Group rows by state_id so PPR is computed ONCE per state_id
    by_state: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_state[r["state_id"]].append(r)

    stats = Counter()
    by_src_found = Counter()
    by_src_total = Counter()
    gene_counts_when_found = []
    char_lens = []

    args.output.parent.mkdir(parents=True, exist_ok=True)
    previewed = 0

    with args.output.open("w", encoding="utf-8") as out_f:
        for sid in sorted(by_state.keys()):
            srows = sorted(by_state[sid], key=lambda x: x["sample_id"])
            vals = state_expr[sid]
            expr_by_gene = dict(zip(genes, vals))
            tau_low = estimate_tau_low_no_gt(vals, nonzero_quantile=0.25)

            # Resolve perturbation start nodes (same for all rows in this state_id)
            start_genes = resolve_start_genes(srows[0], graph, cytokine_map, drug_map)
            start_ids = [graph.node_to_id[g] for g in start_genes]

            if start_ids:
                gamma_src, gamma_tgt, ppr = graph.compute_cell_weights_and_ppr(
                    expr_by_gene=expr_by_gene,
                    tau_low=tau_low,
                    start_ids=start_ids,
                )
            else:
                gamma_src = gamma_tgt = ppr = None

            for r in srows:
                src = r["source"]
                by_src_total[src] += 1
                eg = r["effect_gene"]
                eg_id = graph.node_to_id.get(eg)

                # For chemical perturbations, PertReason uses D_max=3 internally after drug->target edge
                eff_max_hops = max(1, args.max_hops - 1) if r["modality"] == "chemical" else args.max_hops

                paths: List[List[int]] = []
                if start_ids and eg_id is not None and ppr is not None:
                    paths = graph.extract_diverse_paths(
                        start_ids=start_ids,
                        target_id=eg_id,
                        gamma_src=gamma_src,
                        gamma_tgt=gamma_tgt,
                        ppr=ppr,
                        max_paths=args.max_paths,
                        max_hops=eff_max_hops,
                    )

                if paths:
                    stats["path_found"] += 1
                    by_src_found[src] += 1
                    path_genes, path_edges = bfs_order_genes_and_edges(paths, start_ids, graph)
                    # Ensure effect_gene is included
                    if eg not in path_genes:
                        path_genes.append(eg)
                    gene_counts_when_found.append(len(path_genes))

                    basal_lines = [
                        "## Basal Expression Context (OmniPath Candidate Pathway Genes, pre-perturbation)"
                    ]
                    for g in path_genes:
                        basal_lines.append(f"- {profiler.gene_stats_str(sid, g)}")
                    context_block = "\n".join(basal_lines)

                    if args.mode == "path_genes_and_edges":
                        edge_lines = ["\n## Retrieved Cell-Conditioned Candidate Pathways (OmniPath)"]
                        if r["modality"] == "chemical":
                            for sg in start_genes:
                                if any(sg in [graph.id_to_node[n] for n in p] for p in paths):
                                    edge_lines.append(f"- {r['perturbation']} targets {sg}")
                        for u_g, rel, v_g in path_edges:
                            edge_lines.append(f"- {u_g} {rel} {v_g}")
                        context_block += "\n" + "\n".join(edge_lines)
                else:
                    stats["no_path_fallback"] += 1
                    path_genes = []
                    path_edges = []
                    # Fallback cleanly to Query-Anchored Basal Expression
                    context_block = profiler.anchor_block(r) + (
                        "\n- Note: No directed candidate pathway connecting perturbation to effect gene "
                        "was retrieved from OmniPath."
                    )

                base_prompt = r["prompt"].strip()
                marker = "## Question"
                if marker in base_prompt:
                    final_prompt = base_prompt.replace(marker, f"{context_block}\n\n{marker}", 1)
                else:
                    final_prompt = f"{base_prompt}\n\n{context_block}"

                char_lens.append(len(final_prompt))
                rec = {
                    "sample_id": r["sample_id"],
                    "state_id": sid,
                    "source": src,
                    "modality": r["modality"],
                    "intervention_type": r["intervention_type"],
                    "cell_context": r["cell_context"],
                    "perturbation": r["perturbation"],
                    "effect_gene": eg,
                    "ground_truth": r["ground_truth"],
                    "prompt": final_prompt,
                    "format_meta": {
                        "format": f"e7_omnipath_{args.mode}",
                        "mode": args.mode,
                        "max_paths": args.max_paths,
                        "max_hops": args.max_hops,
                        "tau_low_est": round(tau_low, 4),
                        "start_genes": start_genes,
                        "omnipath_path_found": bool(paths),
                        "num_paths": len(paths),
                        "num_path_genes": len(path_genes),
                        "num_path_edges": len(path_edges),
                    },
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                if paths and previewed < args.preview:
                    previewed += 1
                    print(f"\n--- PREVIEW ({r['sample_id']}, gt={r['ground_truth']}) ---")
                    print(final_prompt)

    elapsed = time.time() - t0
    avg_c = sum(char_lens) / len(char_lens)
    avg_g = (sum(gene_counts_when_found) / len(gene_counts_when_found)) if gene_counts_when_found else 0.0
    print(f"\nDone in {elapsed:.1f}s -> {args.output}")
    print(
        f"Path coverage: {stats['path_found']}/{len(rows)} ({100.0*stats['path_found']/len(rows):.1f}%), "
        f"avg path genes when found={avg_g:.1f}, avg prompt={avg_c:.0f} chars (~{avg_c/3.5:.0f} est. tokens)"
    )
    for src in sorted(by_src_total.keys()):
        fnd = by_src_found[src]
        tot = by_src_total[src]
        print(f"  {src:16s}: {fnd:4d}/{tot:4d} ({100.0*fnd/tot:5.1f}%) paths retrieved")


if __name__ == "__main__":
    main()
