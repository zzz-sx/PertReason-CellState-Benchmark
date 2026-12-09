"""Score expansion graphs offline with the frozen OmniPath path search."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from numba import njit

from audit_omnipath_coverage import KEYS, annotation
from build_cell_state_prompts import load_pre_expression
from build_omnipath_cell_state import OmniPathGraph, sigmoid_clamped
from calibrate_threshold_v2 import OUT as CALIBRATION, PRE
from prepare_overnight import ROOT, SOURCE, SUBSET, read_rows

OUT = ROOT / "results/graph_expansion"
GRAPH_DIR = ROOT / "outputs/graph_expansion"
G0_RESULTS = ROOT / "outputs/omnipath_coverage_error/candidate_paths_offline.jsonl.gz"
BASE = ROOT / "data/knowledge_graphs/omnipath_edges.tsv.gz"
GRAPHS = ("G0", "G1", "G2", "G3")
HOPS = (3, 4, 5, 6)
WORK = {}


def write_csv(path, records):
    rows = list(records)
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


@njit(cache=True)
def directed_distances(offsets, edges, seeds):
    n = len(offsets)-1
    out = np.full(n, -1, dtype=np.int32)
    queue = np.empty(n, dtype=np.int32)
    count = len(seeds)
    for j in range(count):
        s = seeds[j]
        out[s] = 0
        queue[j] = s
    index = 0
    while index < count:
        s = queue[index]
        index += 1
        for edge in range(offsets[s], offsets[s+1]):
            target = edges[edge]
            if out[target] < 0:
                out[target] = out[s]+1
                queue[count] = target
                count += 1
    return out


@njit(cache=True)
def ppr_exact(offsets, neighbors, weights, gs, gt, seeds):
    # Arrays keep the original Python insertion order and arithmetic grouping.
    n=len(gs)
    p=np.zeros(n)
    order=np.empty(n,dtype=np.int32)
    m=len(seeds)
    inv=1.0/m
    for i in range(m):
        order[i]=seeds[i]
        p[seeds[i]]=inv
    rs=np.zeros(n)
    for _ in range(35):
        fresh=np.zeros(n)
        touched=np.zeros(n,dtype=np.bool_)
        following=np.empty(n,dtype=np.int32)
        k=len(seeds)
        for j in range(k):
            s=seeds[j]
            touched[s]=True
            following[j]=s
            fresh[s]+=(1.0-0.85)*inv
        for j in range(m):
            s=order[j]
            if p[s]<1e-12 or offsets[s]==offsets[s+1]:
                continue
            if rs[s]==0.0:
                for e in range(offsets[s],offsets[s+1]):
                    rs[s]+=weights[e]*gs[s]*gt[neighbors[e]]+1e-9
            scale=0.85*p[s]/rs[s]
            for e in range(offsets[s],offsets[s+1]):
                t=neighbors[e]
                if not touched[t]:
                    touched[t]=True
                    following[k]=t
                    k+=1
                fresh[t]+=scale*(weights[e]*gs[s]*gt[t]+1e-9)
        diff=0.0
        for j in range(k):
            s=following[j]
            diff+=abs(fresh[s]-p[s])
        for j in range(m):
            s=order[j]
            if not touched[s]:
                diff+=abs(p[s])
        p,order,m=fresh,following,k
        if diff<1e-4:
            break
    return p


def load_graph(version):
    g = OmniPathGraph(BASE if version=="G0" else GRAPH_DIR/f"{version}.tsv.gz")
    offsets = [0]
    neighbors, weights = [], []
    for row in g.out_edges:
        neighbors.extend(x[0] for x in row)
        weights.extend(x[1] for x in row)
        offsets.append(len(neighbors))
    return g, np.array(offsets), np.array(neighbors,dtype=np.int32), np.array(weights)


def initialize(version):
    graph, offsets, nodes, weights = load_graph(version)
    genes, expression = load_pre_expression(PRE)
    graph._backward_reachable_layers = lru_cache(maxsize=24)(graph._backward_reachable_layers)
    WORK.update(graph=graph,offsets=offsets,nodes=nodes,weights=weights,genes=genes,expression=expression)


def scores(expr, low, seeds):
    graph=WORK["graph"]
    logistic=[sigmoid_clamped(10.0*(expr.get(node,0.0)-low)) for node in graph.id_to_node]
    gs=np.array([max(.05,x) for x in logistic])
    gt=np.array([.5+(1.0-.5)*x for x in logistic])
    p=ppr_exact(WORK["offsets"],WORK["nodes"],WORK["weights"],gs,gt,np.array(seeds,dtype=np.int32))
    return gs,gt,{int(i):p[i] for i in np.flatnonzero(p)}


def evaluate(job):
    state, low, rows = job
    graph=WORK["graph"]
    values = dict(zip(WORK["genes"], WORK["expression"][state]))
    by_seed, ranking, cached_paths = {}, {}, {}
    result=[]
    for sid, seed, target, limit in rows:
        ids=tuple(graph.node_to_id[g] for g in seed)
        t=graph.node_to_id.get(target)
        d=None
        paths=[]
        if ids and t is not None:
            if ids not in by_seed:
                by_seed[ids]=directed_distances(WORK["offsets"],WORK["nodes"],np.array(ids,dtype=np.int32))
            d=int(by_seed[ids][t])
            if 0<d<=limit:
                if ids not in ranking:
                    ranking[ids]=scores(values,low,ids)
                key=ids,t,limit
                if key not in cached_paths:
                    cached_paths[key]=graph.extract_diverse_paths(list(ids),t,*ranking[ids],max_paths=4,max_hops=limit)
                paths=[[graph.id_to_node[i] for i in p] for p in cached_paths[key]]
                assert paths
        result.append((sid,seed,target,d,paths))
    return result


def rows_and_baseline():
    with gzip.open(G0_RESULTS, "rt", encoding="utf-8") as f:
        baseline={r["sample_id"]:r["added"] for r in map(json.loads,f)}
    rows={r["sample_id"]:{k:r[k] for k in KEYS} for r in read_rows(SOURCE)}
    assert len(rows)==len(baseline)==10000 and rows.keys()==baseline.keys()
    return rows,baseline


def input_pairs(graph, rows, baseline, drug_map=None):
    nodes=graph.node_to_id
    resolve=annotation(set(nodes))
    aliases={}
    out={}
    for sid,row in rows.items():
        ref=baseline[sid]
        target=ref["target"]
        if target is None:
            gene=row["effect_gene"]
            if gene not in aliases:
                aliases[gene]=resolve(gene)["resolved_node"]
            target=aliases[gene]
        seeds=ref["seeds"]
        if drug_map is not None and row["modality"]=="chemical":
            seeds=[g for g in drug_map[row["perturbation"]] if g in nodes]
        if not seeds and row["source"]=="GPSAdb-2.0":
            name=row["perturbation"]
            if name not in aliases:
                aliases[name]=resolve(name)["resolved_node"]
            if aliases[name]:
                seeds=[aliases[name]]
        out[sid]=seeds,target,3 if row["modality"]=="chemical" else 4
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version",choices=(*GRAPHS,"G4"))
    parser.add_argument("--workers",type=int,default=5)
    from pathlib import Path
    parser.add_argument("--drug-map",type=Path,help="Use the given drug-to-gene mapping")
    parser.add_argument("--output-dir",type=Path,default=GRAPH_DIR)
    args=parser.parse_args()
    version=args.version
    OUT.mkdir(parents=True,exist_ok=True)
    GRAPH_DIR.mkdir(parents=True,exist_ok=True)
    rows,base=rows_and_baseline()
    if version=="G0" and args.drug_map is None:
        # Reuse the exact previously published paths at the formal cap.
        result=[(sid,r["seeds"],r["target"],-1 if r["min_hops"] is None else r["min_hops"],
                 r["default_candidate_paths"] if r["default"][0]=="nonzero_hop" else []) for sid,r in base.items()]
    else:
        graph,_,_,_=load_graph(version)
        overlay=json.loads(args.drug_map.read_text(encoding="utf-8")) if args.drug_map else None
        inputs=input_pairs(graph,rows,base,overlay)
        cut=json.loads((CALIBRATION/"calibrated_thresholds.json").read_text(encoding="utf-8"))
        lows={(r["source"],r["cell_context"]):r["low"] for r in [*cut["calibration_contexts"],*cut["test_thresholds"]]}
        jobs=defaultdict(list)
        for sid,row in rows.items():
            jobs[row["state_id"],lows[row["source"],row["cell_context"]]].append((sid,*inputs[sid]))
        result=[]
        with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(version,)) as pool:
            for i,items in enumerate(pool.map(evaluate,((s,low,r) for (s,low),r in jobs.items())),1):
                result.extend(items)
                if i%75==0:
                    print(version,i,len(jobs),flush=True)
    assert len(result)==10000
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with gzip.open(args.output_dir/f"{version}_candidates.jsonl.gz","wt",encoding="utf-8") as f:
        for sid,seeds,target,d,paths in result:
            f.write(json.dumps(dict(sample_id=sid,seeds=seeds,target=target,directed_distance=d,paths=paths),ensure_ascii=False)+"\n")
    print(version,"completed",sum(bool(r[-1]) for r in result),flush=True)


if __name__=="__main__":
    main()
