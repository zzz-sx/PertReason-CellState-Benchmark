"""Tabulate only the original fixed-hop OmniPath retrieval on G0 through G4."""
import csv
import gzip
import json
from collections import Counter

from evaluate_graph_expansion import BASE, GRAPH_DIR, OUT, ROOT, SOURCE, SUBSET, write_csv
from prepare_overnight import read_rows, sha, write_json

RUN=ROOT/"outputs/graph_fixed_release"
FINAL=OUT/"fixed_release"
VERSIONS=[(f"G{i}",90,GRAPH_DIR) for i in range(4)]+[("G3",104,RUN),("G4",104,RUN)]


def status(row, source):
    path=row["paths"]
    limit=3 if source=="Tahoe-100M" else 4
    if path:
        assert len(path)<=4
        assert all(2<=len(p)<=limit+1 and p[0] in row["seeds"] and p[-1]==row["target"] for p in path)
        return "covered"
    if not row["seeds"]: return "no_start"
    if row["target"] is None: return "no_target"
    distance=row["directed_distance"]
    if distance==0: return "zero_hop"
    if distance is not None and distance>limit: return "beyond_fixed_hops"
    assert distance is None or distance<0
    return "unreachable"


def main():
    FINAL.mkdir(parents=True,exist_ok=True)
    full={r["sample_id"]:r["source"] for r in read_rows(SOURCE)}
    held={r["sample_id"] for r in read_rows(SUBSET)}
    assert len(full)==10000 and len(held)==1000 and held<=full.keys()
    totals=[]
    metadata={}
    for graph,drug_count,location in VERSIONS:
        path=location/f"{graph}_candidates.jsonl.gz"
        with gzip.open(path,"rt",encoding="utf-8") as f:
            loaded=list(map(json.loads,f))
        assert len(loaded)==10000 and {r["sample_id"] for r in loaded}==full.keys()
        metadata[path.relative_to(ROOT).as_posix()]=sha(path)
        for scope in ("1K","10K"):
            groups={src:Counter() for src in ("all",*sorted(set(full.values())))}
            for r in loaded:
                sid=r["sample_id"]
                if scope=="1K" and sid not in held: continue
                src=full[sid]
                result=status(r,src)
                for counter in (groups["all"],groups[src]):
                    counter[result]+=1
            for source,counts in groups.items():
                n=sum(counts.values())
                fields={k:counts[k] for k in ("covered","no_start","no_target","unreachable","beyond_fixed_hops","zero_hop")}
                totals.append(dict(graph=graph,drug_mapping_count=drug_count,scope=scope,source=source,questions=n,
                                   **fields,coverage=counts["covered"]/n))
    write_csv(FINAL/"coverage.csv",totals)
    graphs={name:(BASE if name=="G0" else GRAPH_DIR/f"{name}.tsv.gz") for name in ("G0","G1","G2","G3","G4")}
    for key,path in graphs.items(): metadata[path.relative_to(ROOT).as_posix()]=sha(path)
    for name in ("additional_evidence.tsv.gz","edge_evidence.tsv.gz","potential_regulation.tsv.gz","node_catalog.tsv.gz"):
        path=GRAPH_DIR/name
        metadata[path.relative_to(ROOT).as_posix()]=sha(path)
    write_json(FINAL/"artifact_hashes.json",metadata)
    with (OUT/"graph_sizes.csv").open(encoding="utf-8-sig", newline="") as f:
        sizes=list(csv.DictReader(f))
    with gzip.open(graphs["G4"],"rt",encoding="utf-8") as f:
        signed=sum(r["sign"]!="0" for r in csv.DictReader(f,delimiter="\t"))
    g4=json.loads((OUT/"G4_sources.json").read_text(encoding="utf-8"))
    assert sha(graphs["G4"])==g4["G4_sha256"]
    sizes.append(dict(graph="G4",nodes=g4["nodes"],edges=g4["edges"],new_edges=g4["added_edges"],
                      new_nodes=g4["added_nodes"],signed=signed,conflicting_added_pairs=""))
    write_csv(FINAL/"graph_sizes.csv",sizes)
    for row in totals:
        if row["graph"]=="G4" and row["source"]=="all": print(row)


if __name__=="__main__":
    main()
