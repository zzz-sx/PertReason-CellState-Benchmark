"""Evaluate evidence-backed endpoint additions and hop limits offline."""
import argparse
import csv
import gzip
import json
from collections import Counter,defaultdict,deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import chain

from build_omnipath_cell_state import OmniPathGraph
from compare_path_coverage import ROOT,KG,WORKER,init_worker,mapping_inputs,read_rows,status_for
from prepare_overnight import SOURCE,SUBSET,sha
from prepare_threshold_v2 import RUN as FROZEN
from calibrate_threshold_v2 import OUT as THRESHOLDS

OUT=ROOT/"results/omnipath_coverage_error"
RUN=ROOT/"outputs/omnipath_coverage_error"
HGNC=ROOT/".downloads/hgnc_complete_set.tsv"
DC=ROOT/".downloads/drugcentral_2027.tsv.gz"
GENCODE=ROOT/".downloads/des9525-source/wgEncodeGencodeAttrsV34.txt.gz"
HOPS=(3,4,5,6)
PARENTS={
 "Carbidopa (monohydrate)":"Carbidopa","Citalopram (hydrobromide)":"Citalopram",
 "Esmolol (hydrochloride)":"Esmolol","Goserelin (acetate)":"Goserelin",
 "Imiquimod (hydrochloride)":"Imiquimod","Indacaterol (maleate)":"Indacaterol",
 "Irinotecan (hydrochloride)":"Irinotecan","Mitoxantrone (dihydrochloride)":"Mitoxantrone",
 "Neratinib (maleate)":"Neratinib","Norepinephrine (hydrochloride)":"Norepinephrine",
 "Pitavastatin (Calcium)":"Pitavastatin","Pravastatin (sodium)":"Pravastatin",
 "Rimonabant (Hydrochloride)":"Rimonabant",
}
CONFLICTS={
 "OTS514":"Tahoe MAP3K8 differs from historical PBK attribution, direct cellular attribution insufficient",
 "NVP-BHG712":"Published supplier regioisomer discrepancy; exact vial regioisomer unverified",
 "Mebendazole":"Tubulin class evidence alone does not identify which human paralog to add",
 "Sulfisoxazole":"Reported mammalian receptor attribution needs direct efficacy/engagement reconciliation",
 "Quinidine (15% dihydroquinidine)":"Specified chemical mixture; not collapsed into a single parent",
 "Fostamatinib (disodium hexahydrate)":"Prodrug to active R406; conservative overlay does not collapse metabolite",
}
KEYS=("sample_id","state_id","source","modality","cell_context","perturbation","effect_gene")


def jload(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p,value):
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def save_csv(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def stripped_id(x):
    return x.split(".")[0] if x.startswith("ENSG") else x


def annotation(nodes):
    approved={}
    index=defaultdict(set)
    with HGNC.open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            if row["status"]!="Approved":
                continue
            sym=row["symbol"]
            fields=("hgnc_id","ensembl_gene_id","uniprot_ids","prev_symbol","alias_symbol")
            tokens={sym,*[x for k in fields for x in row[k].split("|") if x]}
            approved[sym]=dict(symbol=sym,hgnc_id=row["hgnc_id"],ensembl=row["ensembl_gene_id"],uniprot=row["uniprot_ids"])
            for token in tokens:
                index[stripped_id(token).casefold()].add(sym)
    def identify(token):
        return {token} if token in approved else index[stripped_id(token).casefold()]
    legacy=defaultdict(set)
    for n in nodes:
        found=identify(n)
        if len(found)==1:
            legacy[next(iter(found))].add(n)
    gencode=defaultdict(set)
    if GENCODE.is_file():
        with gzip.open(GENCODE,"rt",encoding="utf-8") as f:
            for line in f:
                fields=line.split("\t")
                gencode[fields[1]].add(stripped_id(fields[0]))
    def resolve(token):
        names=identify(token)
        via="HGNC exact/alias/ID"
        if not names and len(gencode[token])==1:
            names=set().union(*(index[g.casefold()] for g in gencode[token]))
            via="GENCODE stable ID to HGNC"
        if len(names)==1:
            canonical=next(iter(names))
            matches=({canonical} if canonical in nodes else legacy[canonical])
            record=dict(**approved[canonical], graph_candidates=sorted(matches),resolved_by=via,
                        resolved_node=next(iter(matches)) if len(matches)==1 else None)
            record["annotation_status"]="resolved" if len(matches)==1 else "missing_graph_node" if not matches else "ambiguous_graph_node"
            return record
        return dict(symbol=None,hgnc_id=None,ensembl="|".join(sorted(gencode[token])),uniprot=None,
                    graph_candidates=[],resolved_node=None,
                    annotation_status="ambiguous_hgnc" if names else "annotated_gene_missing_graph_crosswalk" if gencode[token] else "no_unique_annotation")
    return resolve


def drug_overlay(base,resolve,evidence_path=None):
    official=jload(KG/"tahoe/drug_targets_official.json")
    pending={d for d,keys in base.items() if not keys}
    evidence=[]
    evidence_path=evidence_path or OUT/"target_evidence_manual.tsv"
    for row in csv.DictReader(evidence_path.open(encoding="utf-8"),delimiter="\t"):
        for symbol in row.pop("symbols").split("|"):
            evidence.append(dict(row,target=symbol,identity_match="exact named compound or documented parent salt"))
    inverse=defaultdict(list)
    for d,parent in PARENTS.items():
        if d in pending:
            inverse[parent.casefold()].append(d)
    # Source contains MOA plus unrelated assay records. Only use documented human, single-gene MOA rows.
    with gzip.open(DC,"rt",encoding="utf-8") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r["ORGANISM"]!="Homo sapiens" or r["MOA"]!="1" or not r["MOA_SOURCE_URL"] or not r["ACTION_TYPE"]:
                continue
            for d in inverse[r["DRUG_NAME"].strip().casefold()]:
                symbol=r["GENE"].strip()
                if symbol and "|" not in symbol:
                    evidence.append(dict(drug=d,target=symbol,action=r["ACTION_TYPE"],database="DrugCentral 2027 human MOA",
                                         url=r["MOA_SOURCE_URL"],confidence="High",
                                         scope=f"{r['STRUCT_ID']}:{r['ACCESSION']}; {r['DRUG_NAME']}",
                                         identity_match=f"exact parent name, explicitly reviewed salt: {PARENTS[d]}"))
    extra=defaultdict(set)
    for item in evidence:
        assert item["drug"] in pending,item["drug"]
        node=resolve(item["target"])["resolved_node"]
        item["graph_node"]=node
        item["pubchem_cid"]=official[item["drug"]]["pubchem_cid"]
        if node:
            extra[item["drug"]].add(node)
    merged={d:sorted(set(keys)|extra[d]) for d,keys in base.items()}
    reviews=[dict(drug=d,seeds_added="|".join(sorted(extra[d])),status="mapped" if extra[d] else "unresolved",
                  reason=CONFLICTS.get(d,"No accepted human direct or documented pharmacologic mechanism seed") if not extra[d] else "",
                  provider_candidate_symbols="|".join(official[d]["normalized_targets"]),
                  pubchem_cid=official[d]["pubchem_cid"]) for d in sorted(pending)]
    save_csv(OUT/"drug_target_evidence.csv",evidence)
    save_csv(OUT/"unmapped_drug_review.csv",reviews)
    return merged


@lru_cache(maxsize=80)
def distances(starts):
    graph=WORKER["graph"]
    distance={i:0 for i in starts}
    queue=deque(starts)
    while queue:
        v=queue.popleft()
        neighbors=(k for k,_,_ in graph.out_edges[v])
        for w in neighbors:
            if w not in distance:
                distance[w]=distance[v]+1
                queue.append(w)
    return distance


def evaluate(job):
    state,tau,rows=job
    graph=WORKER["graph"]
    expr=dict(zip(WORKER["genes"],WORKER["expression"][state]))
    bench={}
    cache={}
    results=[]
    for base,versions in rows:
        entry=dict(base)
        for tag,(starts,target) in zip(("base","added"),versions):
            start_present=bool(starts)
            min_hops=distances(starts).get(target) if start_present and target is not None else None
            reverse_min=None
            if starts and target is not None and min_hops is None:
                downstream=distances((target,))
                reverse_min=min((downstream[i] for i in starts if i in downstream),default=None)
            max_depth=3 if base["modality"]=="chemical" else 4
            counts={}
            main_paths=()
            for depth in HOPS:
                key=starts,target,depth
                if key not in cache:
                    if min_hops is None or min_hops>depth:
                        paths=()
                    elif min_hops==0:
                        paths=((target,),)
                    else:
                        if starts not in bench:
                            bench[starts]=graph.compute_cell_weights_and_ppr(expr,tau,list(starts))
                        paths=tuple(tuple(p) for p in graph.extract_diverse_paths(
                            list(starts),target,*bench[starts],max_paths=4,max_hops=depth))
                    cache[key]=paths
                paths=cache[key]
                status=status_for(starts,target,paths)
                assert (status=="nonzero_hop")==(min_hops is not None and 0<min_hops<=depth),base["sample_id"]
                counts[depth]=[status,len(paths),len({g for path in paths for g in path})]
                if depth==max_depth:
                    main_paths=paths
            entry[tag]=dict(seeds=[graph.id_to_node[g] for g in starts],
                            target=None if target is None else graph.id_to_node[target],
                            min_hops=min_hops,reverse_min_hops=reverse_min,stats=counts,
                            default=counts[max_depth],
                            default_candidate_paths=[[graph.id_to_node[g] for g in p] for p in main_paths])
        results.append(entry)
    return results


def main():
    global OUT, RUN
    evidence_path=OUT/"target_evidence_manual.tsv"
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse",action="store_true",help="Reuse completed offline candidates where inputs are unchanged")
    parser.add_argument("--output-dir",type=type(OUT),help="Write the offline results and paths to another directory")
    args=parser.parse_args()
    if args.output_dir is not None:
        OUT=RUN=args.output_dir.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    RUN.mkdir(parents=True,exist_ok=True)
    payload=RUN/"candidate_paths_offline.jsonl.gz"
    graph_sha=sha(KG/"omnipath_edges.tsv.gz")
    threshold_sha=sha(THRESHOLDS/"calibrated_thresholds.json")
    reuse={}
    if args.reuse:
        manifest=jload(OUT/"graph_manifest.json")
        assert manifest["graph_sha256"]==graph_sha
        assert manifest["formal_thresholds_sha256"]==threshold_sha
        with gzip.open(payload,"rt",encoding="utf-8") as f:
            reuse={row["sample_id"]:row for row in map(json.loads,f)}
        assert len(reuse)==10000
    unchanged=[]
    graph=OmniPathGraph(KG/"omnipath_edges.tsv.gz")
    resolve=annotation(set(graph.node_to_id))
    drugs=jload(KG/"tahoe/drug_targets_omnipath.json")
    extended=drug_overlay(drugs,resolve,evidence_path)
    save_json(OUT/"drug_targets_augmented.json",extended)
    data=dict(graph=graph,curated_drug=drugs,aliases=jload(KG/"gpsadb/symbol_mapping.json"),
              curated_ligand=jload(KG/"parse/cytokine_mapping_curated.json"))
    ids={r["sample_id"] for r in read_rows(SUBSET)}
    pri={r["sample_id"]:r for r in read_rows(FROZEN/"prompts/e7a_v2.jsonl")}
    cut=jload(THRESHOLDS/"calibrated_thresholds.json")
    lows={(r["source"],r["cell_context"]):r["low"] for r in cut["calibration_contexts"]}
    lows.update({(r["source"],r["cell_context"]):r["low"] for r in cut["test_thresholds"]})
    jobs=defaultdict(list)
    target_audit={}
    added_starts={}
    for rec in read_rows(SOURCE):
        row={k:rec[k] for k in KEYS}
        a,b=mapping_inputs("curated",row["source"],row["perturbation"],row["effect_gene"],data)
        aa=a
        bb=b
        if b is None:
            gene=row["effect_gene"]
            if gene not in target_audit:
                target_audit[gene]=resolve(gene)
            found=target_audit[gene]["resolved_node"]
            if found:
                bb=graph.node_to_id[found]
        if not a and row["source"]=="Tahoe-100M":
            aa=tuple(graph.node_to_id[g] for g in extended[row["perturbation"]])
        elif not a and row["source"]=="GPSAdb-2.0":
            name=row["perturbation"]
            found=resolve(name)["resolved_node"]
            if found:
                aa=(graph.node_to_id[found],)
                added_starts[name]=found
        versions=((a,b),(aa,bb))
        cached=reuse.get(row["sample_id"])
        if cached is not None:
            cached_inputs=tuple((tuple(graph.node_to_id[g] for g in cached[k]["seeds"]),
                                 graph.node_to_id.get(cached[k]["target"])) for k in ("base","added"))
            if cached_inputs==versions and all(cached[k]==row[k] for k in KEYS):
                unchanged.append(cached)
                continue
        jobs[row["state_id"],lows[row["source"],row["cell_context"]]].append((row,versions))
    save_json(OUT/"target_annotation_overlay.json",target_audit)
    save_json(OUT/"genetic_start_overlay.json",added_starts)
    save_json(OUT/"graph_manifest.json",dict(graph=(KG/"omnipath_edges.tsv.gz").relative_to(ROOT).as_posix(),
        graph_sha256=graph_sha,edges_added=0,edges_removed=0,
        hgnc_sha256=sha(HGNC),drugcentral_sha256=sha(DC),formal_thresholds_sha256=threshold_sha,
        manual_evidence_sha256=sha(evidence_path)))
    summary=defaultdict(Counter)
    missing=[]
    temporary_payload=payload.with_suffix(".gz.tmp")
    print(f"{len(unchanged)} questions reused; {len(jobs)} states to evaluate",flush=True)
    with ProcessPoolExecutor(max_workers=6,initializer=init_worker) as pool,gzip.open(temporary_payload,"wt",encoding="utf-8") as f:
        ordering=((state,tau,rows) for (state,tau),rows in jobs.items())
        for n,results in enumerate(chain(pool.map(evaluate,ordering),[unchanged]),1):
            for record in results:
                sid=record["sample_id"]
                source=record["source"]
                for tag in ("base","added"):
                    pair=record[tag]
                    for hop,array in [*pair["stats"].items(),("default",pair["default"])]:
                        for scope in ("10K","1K") if sid in ids else ("10K",):
                            for src in (source,"all"):
                                c=summary[scope,src,tag,hop]
                                c["questions"]+=1
                                status,paths,genes=array
                                c[status]+=1
                                if status=="nonzero_hop":
                                    c["candidate_paths"]+=paths
                                    c["candidate_gene_entries"]+=genes
                if sid in ids:
                    prirow=pri[sid]
                    assert record["base"]["default"][0]==prirow["retrieval_status"]
                    assert record["base"]["default_candidate_paths"]==prirow["candidate_paths"],sid
                    if not prirow["valid_path"]:
                        x,y=record["base"],record["added"]
                        audit_info=target_audit.get(record["effect_gene"],{}) if x["target"] is None else {}
                        missing.append(dict(sample_id=sid,source=source,perturbation=record["perturbation"],
                            effect_gene=record["effect_gene"],old_status=x["default"][0],new_status=y["default"][0],
                            old_seeds="|".join(x["seeds"]),new_seeds="|".join(y["seeds"]),
                            old_target=x["target"],new_target=y["target"],old_shortest_directed=x["min_hops"],
                            old_shortest_reverse=x["reverse_min_hops"],new_shortest_directed=y["min_hops"],
                            **audit_info))
                f.write(json.dumps(record,ensure_ascii=False)+"\n")
            if n%30==0:
                print(f"{n}/{len(jobs)} states",flush=True)
    assert len(missing)==416
    temporary_payload.replace(payload)
    save_csv(OUT/"missing_questions.csv",missing)
    rows=[]
    for (scope,source,tag,hop),counts in summary.items():
        rows.append(dict(scope=scope,source=source,version=tag,hops=hop,**counts,
                         coverage=counts["nonzero_hop"]/counts["questions"]))
    save_csv(OUT/"coverage.csv",rows)
    print("Complete: 10K and 1K coverage, 416 audits.",flush=True)


if __name__=="__main__":
    main()
