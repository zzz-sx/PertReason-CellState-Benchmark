"""Assemble a human evidence-layered G4 from public regulation catalogs."""
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict

from openpyxl import load_workbook

from build_graph_expansion import evidence, identifiers, pmids, resolver
from evaluate_graph_expansion import GRAPH_DIR, write_csv
from prepare_overnight import ROOT, sha

CACHE=ROOT/".downloads/graph_refinement"
RUN=GRAPH_DIR
OUT=ROOT/"results/graph_expansion"
SOURCE_BOOK=GRAPH_DIR/"edge_evidence.tsv.gz"
BIO_SOURCE="https://bio-computing.hrbmu.edu.cn/lncrna2target/download.jsp"
COLLECT_SOURCE="https://zenodo.org/records/19773408"
CURATED={
    "TRRUST":"Regulation","TFactS":"Sign","SIGNOR":"Sign","CytReg":"Activation/Repression",
    "DoRothEA_A":"Effect","GEREDB":"Effect","NTNU Curated":"Sign",
}


def normalized_sign(text):
    words={x.strip().casefold() for x in re.split(r"[|;,]",str(text))}
    pos=bool(words&{"1","+1","+","up","+1.0","1.0","activation","activates","activate","up-regulates","positive"})
    neg=bool(words&{"-1","-","down","-1.0","repression","repress","represses","inhibition","inhibits","down-regulates","negative"})
    return int(pos)-int(neg)


def collectri2(resolve,counts,potential):
    path=CACHE/"collectri2_tsv_gz"
    if hashlib.md5(path.read_bytes()).hexdigest()!="46301e57052b83242252d1d5c7cadef2":
        raise ValueError("CollecTRI2 didn't match the author's Zenodo digest")
    with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
        next(f)
        for r in csv.DictReader((x for x in f if x.strip()),delimiter="\t"):
            a=resolve(r["Transcription Factor (Associated Gene Name)"] or "")
            b=resolve(r["Target Gene (Associated Gene Name)"] or "")
            if not a or not b or a==b:
                continue
            counts["CollecTRI2","identified_pair_rows"]+=1
            for resource,field in CURATED.items():
                text=r.get(f"[{resource}] {field}") or ""
                refs=pmids(r.get(f"[{resource}] PMID") or "")
                if not (r.get(f"[{resource}] present") and refs):
                    continue
                if resource=="TFactS" and "human" not in (r.get("[TFactS] Species") or "").casefold():
                    continue
                if resource=="CytReg" and "human" not in (r.get("[CytReg] species") or "").casefold():
                    continue
                if resource=="DoRothEA_A" and (r.get("[DoRothEA_A] Directed") or "").casefold() not in {"true","1","yes"}:
                    continue
                sign=normalized_sign(text)
                # Do not infer a mode of action for default or ambiguous labels.
                if not sign and resource not in {"TRRUST","SIGNOR","CytReg","NTNU Curated"}:
                    continue
                mechan="curated TF regulation"
                counts[f"CollecTRI2/{resource}","usable_records"]+=1
                data=evidence(a,b,4,resource,"CollecTRI2",sign,"transcription",mechan,refs,
                              "original curated resource with PMID","",(a,b),str(text))
                data["tier"]="signed_causal" if sign else "functional_unsigned"
                yield data
            names=[x for x in ("ExTRI2","HTRI","IntAct") if r.get(f"[{x}] present")]
            for resource in names:
                refs=pmids(r.get(f"[{resource}] PMID") or "")
                potential.writerow((a,b,f"CollecTRI2/{resource}","text mining or binding alone",";".join(refs)))
                counts[f"CollecTRI2/{resource}","hypothesis_rows"]+=1


def lnc_regulation(resolve,counts,potential,known_studies,approved,index):
    with (CACHE/"lnc_low_xlsx").open("rb") as f:
        w=load_workbook(f,read_only=True,data_only=True)
        sheet=iter(w.active.values)
        header=next(sheet)
        for vals in sheet:
            row=dict(zip(header,vals))
            if str(row["Species"])!="9606":
                continue
            counts["LncRNA2Target_low","human_rows"]+=1
            a=resolve(str(row["LncRNA_official_symbol"] or ""),str(row["Entrez_ID"] or ""))
            b=resolve(str(row["Target_official_symbol"] or ""),str(row["Target_entrez_gene_ID"] or ""))
            refs=pmids(str(row["PMID"]))
            if not a or not b or a==b or not refs:
                continue
            accession=str(row["Entrez_ID"] or "")
            candidates=index.get(accession.casefold(),set())
            typed=len(candidates)==1 and approved[next(iter(candidates))]["locus_group"] in {"non-coding RNA","pseudogene"}
            if not typed:
                potential.writerow((a,b,"LncRNA2Target v3","RNA regulator identity or biotype insufficiently corroborated",";".join(refs)))
                counts["LncRNA2Target_low","rna_identity_or_biotype_excluded"]+=1
                continue
            context=(str(row["Description"] or "")+" "+str(row["Reference"] or "")).casefold()
            # Exclude any data-set-level expression evidence even inside the low-throughput export.
            if re.search(r"\bgse\d+|rna[ -]?seq|microarray|transcriptom|genome[ -]wide|micro[- ]?array",context) or set(refs)&known_studies:
                counts["LncRNA2Target_low","omics_or_overlap_excluded"]+=1
                continue
            direct_assay=bool(re.search(r"(luciferase|reporter assay|mrna half[- ]life|mrna stability|mrna decay)",context))
            functional_rna=bool(re.search(r"(q.?rt.?pcr|rt.?q.?pcr|quantitative real.?time pcr|northern blot|mrna half[- ]life|mrna decay|mrna stability)",context))
            if not direct_assay or not functional_rna:
                potential.writerow((a,b,"LncRNA2Target v3","binding, low-throughput unassigned or insufficient pair-level assay",";".join(refs)))
                counts["LncRNA2Target_low","hypothesis_rows"]+=1
                continue
            if re.search(r"mrna (half[- ]life|decay|stability)",context):
                kind="post_transcription"
            elif ("promoter" in context and re.search(r"luciferase|reporter assay",context)):
                kind="transcription"
            else:
                kind="functional_expression"
            data=evidence(a,b,4,"LncRNA2Target","low-throughput functional",0,kind,
                          "low-throughput reporter/stability and transcript assay",refs,
                          "curated assay-pair heuristic; contextual","",(str(row["Entrez_ID"]),str(row["Target_entrez_gene_ID"])),
                          json.dumps({"assays":sorted(set(re.findall(r"luciferase|reporter assay|q.?rt.?pcr|mrna (?:half[- ]life|stability|decay)|northern blot",context))),
                                      "cell_line":row["Cell_Line"],"tissue":row["Tissue_Origin"],"experiment":row["LncRNA_experiment"]}))
            data["tier"]="functional_unsigned"
            counts["LncRNA2Target_low","usable_records"]+=1
            yield data


def regnetwork_hypotheses(resolve,counts,potential):
    unique=set()
    for file in sorted(CACHE.glob("human_core_*.txt")):
        with file.open(encoding="utf-8",newline="") as f:
            for row in csv.reader(f,delimiter="\t"):
                if len(row)<6 or row[4] not in {"TF","lncRNA"}:
                    continue
                a=resolve(row[0],row[1].removeprefix("NCBI:"))
                b=resolve(row[2],row[3].removeprefix("NCBI:"))
                if not a or not b or a==b or (a,b) in unique:
                    continue
                unique.add((a,b))
                potential.writerow((a,b,"RegNetwork 2025 human core","six-field record without pair-level sign/PMID or functional method",""))
                counts["RegNetwork 2025 core","hypothesis_rows"]+=1


def known_paper_ids():
    # No external response tables are imported. This additionally excludes explicit
    # benchmark publications where they are documented in local provenance.
    records=set()
    handoff=ROOT/"data/manifests/source_files.json"
    source=json.loads(handoff.read_text(encoding="utf-8")) if handoff.is_file() else {"files": []}
    for row in source.get("files",[]):
        for match in re.finditer(r"(?i)(?:PMID.?[:= ] ?|pubmed.ncbi.nlm.nih.gov/)(\d{5,9})",json.dumps(row)):
            records.add(match.group(1))
    return records


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    inherited=GRAPH_DIR/"G3.tsv.gz"
    with gzip.open(inherited,"rt",encoding="utf-8",newline="") as f:
        base={(x["source"],x["target"]):x for x in csv.DictReader(f,delimiter="\t")}
    nodes={g for x in base for g in x}
    approved,index,_=identifiers()
    resolve=resolver(approved,index,nodes)
    counts=Counter(); new=defaultdict(list); old=defaultdict(set)
    with gzip.open(SOURCE_BOOK,"rt",encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r["pmids"]:
                old[r["source"],r["target"]].add(int(r["sign"]))
    known=known_paper_ids()
    with gzip.open(RUN/"potential_regulation.tsv.gz","wt",encoding="utf-8",newline="") as hypo, \
         gzip.open(RUN/"additional_evidence.tsv.gz","wt",encoding="utf-8",newline="") as output:
        table=csv.writer(hypo,delimiter="\t")
        table.writerow(("source","target","resource","classification","pmids"))
        writer=None
        seen=set()
        for track in (collectri2(resolve,counts,table),lnc_regulation(resolve,counts,table,known,approved,index)):
            for r in track:
                key=tuple(r.values())
                if key in seen: continue
                seen.add(key)
                if writer is None:
                    writer=csv.DictWriter(output,fieldnames=r,delimiter="\t")
                    writer.writeheader()
                writer.writerow(r)
                new[r["source"],r["target"]].append(r)
        regnetwork_hypotheses(resolve,counts,table)
    added=[]; upgraded=[]; conflicts=[]
    for pair,records in sorted(new.items()):
        incoming={x["sign"] for x in records if x["sign"]}
        combined=incoming|(old[pair]-{0})
        if len(combined)>1:
            conflicts.append(dict(source=pair[0],target=pair[1],signs=";".join(map(str,sorted(combined)))))
        if pair in base:
            existing=base[pair]
            if existing["sign"]=="0" and incoming and len(combined)==1:
                existing["sign"]=str(next(iter(combined)))
                upgraded.append(dict(source=pair[0],target=pair[1],sign=existing["sign"]))
        else:
            chosen=next(iter(combined)) if len(combined)==1 else 0
            kind="|".join(sorted({x["relation"] for x in records}))
            data=dict(source=pair[0],target=pair[1],sign=chosen,type=kind,weight=1.0)
            base[pair]=data
            added.append(dict(**data,resources=";".join(sorted({x["database"] for x in records}))))
    with gzip.open(RUN/"G4.tsv.gz","wt",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=("source","target","sign","type","weight"),delimiter="\t")
        writer.writeheader();writer.writerows(base.values())
    write_csv(OUT/"G4_added_edges.csv",added)
    write_csv(OUT/"G4_upgraded_signs.csv",upgraded)
    write_csv(OUT/"G4_sign_conflicts.csv",conflicts)
    write_csv(OUT/"G4_source_filter_counts.csv",(dict(resource=x,evidence_status=y,count=n) for (x,y),n in sorted(counts.items())))
    final_nodes={g for x in base for g in x}
    manifest=dict(graph="G4",edges=len(base),nodes=len(final_nodes),
                  added_edges=len(added),added_nodes=len(final_nodes-nodes),upgraded_signs=len(upgraded),
                  contradictory_pairs=len(conflicts),G3_sha256=sha(inherited),G4_sha256=sha(RUN/"G4.tsv.gz"),
                  evidence_sha256=sha(RUN/"additional_evidence.tsv.gz"),
                  context_only_sha256=sha(RUN/"potential_regulation.tsv.gz"),
                  overlap_policy="No external response matrices or GEO datasets imported; explicit benchmark PMID exclusions and curated assay-type constraint",
                  explicit_local_benchmark_pmids=sorted(known),sources={
                      "CollecTRI2":{"url":COLLECT_SOURCE,"version":"Zenodo v1","license":"CC BY 4.0 and source terms","sha256":sha(CACHE/"collectri2_tsv_gz")},
                      "LncRNA2Target":{"url":BIO_SOURCE,"version":"v3.0 low-throughput","license":"public download, exact redistribution license unknown","sha256":sha(CACHE/"lnc_low_xlsx")},
                      "RegNetwork":{"url":"https://www.zpliulab.cn/RegNetwork/download","version":"2025 human core","license":"public download; preserve upstream terms","raw_sha256":{p.name:sha(p) for p in CACHE.glob("reg_*.7z")}},
                      "hTFtarget":{"url":"https://guolab.wchscu.cn/hTFtarget/","status":"public query landing page returned captcha; illustrated ChIP-derived evidence also seen in RegNetwork details"},
                      "ENCODE SCREEN":{"url":"https://screen.wenglab.org/downloads","status":"binding/element links do not identify causal TF-gene effects; site returned HTTP 429 to CLI"},
                      "LncReg":{"url":"https://doi.org/10.1093/database/bav083","status":"legacy file host TLS unavailable"},
                      "LncTarD":{"url":"https://doi.org/10.1093/nar/gkac984","status":"official bulk endpoints in this environment returned 403 or TLS certificate error"}
                  })
    (OUT/"G4_sources.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print({k:manifest[k] for k in ("edges","nodes","added_edges","added_nodes","upgraded_signs","contradictory_pairs")},flush=True)


if __name__=="__main__":
    main()
