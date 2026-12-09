"""Build cumulative human regulatory graphs with row-level evidence."""
import csv
import gzip
import json
import lzma
import re
from collections import Counter, defaultdict

from evaluate_graph_expansion import BASE, GRAPH_DIR, OUT, rows_and_baseline, write_csv
from prepare_overnight import ROOT, sha

DOWNLOAD=ROOT/".downloads/graph_expansion"
SNAPSHOT="legacy-interactions-collectri2-separate-20260625T011819Z"
HGNC=ROOT/".downloads/hgnc_complete_set.tsv"
GENCODE=ROOT/".downloads/des9525-source/wgEncodeGencodeAttrsV34.txt.gz"
OMNI_GROUPS={"collectri":1,"dorothea":1,"tf_target":1,"tf_mirna":1,
             "omnipath":2,"pathwayextra":2,"kinaseextra":2,"ligrecextra":2,
             "mirnatarget":3,"lncrna_mrna":3}
TF_CURATED={"TRRUST","SIGNOR","DoRothEA","CollecTRI","HTRI","HTRIdb","TFactS",
            "HOCOMOCO_curated","TRED","ORegAnno","PAZAR","HCompositeDB","TransmiR",
            "TFLink","FANTOM4","NFIRegulomeDB","IntAct","CollecTRI_Literature"}
NOT_CAUSAL={"HPRD","BioGRID","STRING","CORUM","IntAct","DIP","MINT","HIPPIE","PINA",
            "HuRI","HINT","I2D","ComPPI","InnateDB"}
PMID=re.compile(r"^[1-9][0-9]{3,8}$")
MATURE=re.compile(r"^hsa-(?:miR|let)-[A-Za-z0-9-]+$",re.I)


def identifiers():
    by_token=defaultdict(set)
    approved={}
    with HGNC.open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r["status"]!="Approved":
                continue
            symbol=r["symbol"]
            approved[symbol]=r
            for key in ("symbol","hgnc_id","prev_symbol","alias_symbol","ensembl_gene_id","uniprot_ids","entrez_id","mirbase"):
                for k in r[key].split("|"):
                    if k:
                        by_token[k.casefold()].add(symbol)
    gencode=defaultdict(set)
    with gzip.open(GENCODE,"rt",encoding="utf-8") as f:
        for line in f:
            fields=line.split("\t")
            gencode[fields[1]].add((fields[0].split(".")[0],fields[2]))
    return approved,by_token,gencode


def resolver(approved,index,existing):
    legacy=defaultdict(set)
    for node in existing:
        found={node} if node in approved else index[node.casefold()]
        if len(found)==1:
            legacy[next(iter(found))].add(node)
    def resolve(symbol,accession="",entity=""):
        if entity=="mirna":
            return symbol if MATURE.fullmatch(symbol or "") else None
        direct={symbol} if symbol in approved else index.get(symbol.casefold(),set())
        stable=index.get(accession.casefold(),set())
        if stable and direct and not (stable & direct):
            return None
        candidates=(stable & direct) if stable and direct else (stable or direct)
        if len(candidates)!=1:
            return None
        canon=next(iter(candidates))
        if symbol in existing and (symbol==canon or symbol in legacy[canon]):
            return symbol
        if canon in existing:
            return canon
        if len(legacy[canon])==1:
            return next(iter(legacy[canon]))
        return canon if not legacy[canon] else None
    return resolve


def pmids(text):
    return sorted({x for x in re.split(r"[;| ,]+",text or "") if PMID.fullmatch(x)})


def evidence(a,b,stage,resource,dataset,sign,kind,mechanism,refs,confidence,record,accessions,detail):
    return dict(source=a,target=b,stage=stage,database=resource,dataset=dataset,sign=sign,
                relation=kind,mechanism=mechanism,pmids=";".join(refs),confidence=confidence,
                direction="source_to_target",species=9606,record_id=record,
                source_id=accessions[0],target_id=accessions[1],evidence_detail=detail)


def omni(resolve,licenses,counts):
    archive=DOWNLOAD/"omni_archive.tsv.xz"
    with lzma.open(archive,"rt",encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            if (row["ncbi_tax_id_source"],row["ncbi_tax_id_target"])!=("9606","9606"):
                continue
            groups={k for k in OMNI_GROUPS if row[k] in ("True","1")}
            for name in groups:
                counts[name,"raw_human_rows"]+=1
            if not groups or row["is_directed"]!="1":
                continue
            a,b=(resolve(row[f"{side}_genesymbol"],row[side],row[f"entity_type_{side}"]) for side in ("source","target"))
            if not a or not b or a==b:
                continue
            ev=json.loads(row["evidences"] or "{}")
            if ev.get("id_a")!=row["source"] or ev.get("id_b")!=row["target"]:
                counts["omni","orientation_mismatch"]+=1
                continue
            for location,sgn in (("positive",1),("negative",-1),("directed",0)):
                for entry in ev.get(location,[]):
                    group,resource=entry.get("dataset"),entry.get("resource","")
                    if group not in groups:
                        continue
                    refs=pmids(";".join(str(x) for x in entry.get("references",[])))
                    attrs=entry.get("attrs") or {}
                    if not refs or entry.get("via"):
                        counts[group,"no_direct_primary_resource_pmid"]+=1
                        continue
                    info=licenses.get(resource,{}).get("license",{})
                    if info.get("purpose") in {"ignore","composite",None,"no"} and resource not in {"CollecTRI","DoRothEA"}:
                        counts[group,"license_unresolved"]+=1
                        continue
                    stage=OMNI_GROUPS[group]
                    retained_sign=sgn
                    confidence="curated evidence with PMID"
                    if stage==1:
                        if group=="dorothea":
                            grades=set(re.findall(r"[A-E]",str(attrs.get("level",row["dorothea_level"]))))
                            if not grades.intersection({"A","B"}) or row["dorothea_curated"] not in ("True","1"):
                                continue
                            confidence="DoRothEA controlled A/B: "+"/".join(sorted(grades))
                        if group=="tf_target" and resource not in TF_CURATED:
                            continue
                        if not sgn and resource not in {"TRRUST","SIGNOR","TransmiR"}:
                            continue
                        kind="transcription"
                        mech="TF regulation (dataset curated)"
                        if group in ("collectri","tf_mirna") and resource=="CollecTRI":
                            sign_decision=attrs.get("sign_decision")
                            if sign_decision!="PMID" and sign_decision!=["PMID"]:
                                retained_sign=0
                                confidence="curated directional relation; sign not directly supported"
                                counts[group,"sign_not_directly_supported"]+=1
                    elif stage==2:
                        if not sgn or resource in NOT_CAUSAL:
                            continue
                        if row["entity_type_source"]!="protein" or row["entity_type_target"]!="protein":
                            continue
                        kind="protein_activity"
                        mech="signed causal activity flow; exact mechanism unknown"
                        if group=="kinaseextra":
                            kind,mech="ptm","kinase-substrate regulation"
                        if group=="ligrecextra":
                            mech="ligand-receptor regulation"
                    else:
                        # The generic archive mixes binding-only, predictions and functional assays.
                        # Keep RNA edges only if the source record explicitly identifies an expression assay.
                        attr_text=json.dumps(attrs,ensure_ascii=False).casefold()
                        if not any(x in attr_text for x in ("reporter assay","luciferase","mrna decay","mrna stability")):
                            counts[group,"no_functional_rna_assay"]+=1
                            continue
                        if resource not in {"miRTarBase","TarBase","lncRNA2Target","lncRInter"}:
                            continue
                        mrna=any(x in attr_text for x in ("mrna decay","mrna stability","qrt-pcr","northern blot","rt-qpcr"))
                        kind="post_transcription" if mrna else "rna_reporter"
                        mech="functional RNA regulation" if mrna else "functional reporter; mRNA vs translation unresolved"
                    counts[group,"evidence_rows_accepted"]+=1
                    yield evidence(a,b,stage,resource,f"OmniPath/{group}",retained_sign,kind,mech,refs,
                                   confidence,"",(row["source"],row["target"]),json.dumps(attrs,ensure_ascii=False))


def trrust(resolve,counts):
    with (OUT/"evidence_exclusions.tsv").open(encoding="utf-8",newline="") as exclusions:
        excluded={(r["source"],r["target"],r["pmid"]) for r in csv.DictReader(exclusions,delimiter="\t") if r["database"]=="TRRUST"}
    with (DOWNLOAD/"trrust.tsv").open(encoding="utf-8") as f:
        for regulator, target, effect, citations in csv.reader(f,delimiter="\t"):
            counts["TRRUST","raw_human_rows"]+=1
            a,b=resolve(regulator),resolve(target)
            refs=[x for x in pmids(citations) if (regulator,target,x) not in excluded]
            if not refs and any((regulator,target,x) in excluded for x in pmids(citations)):
                counts["TRRUST","excluded_literature_mismatch"]+=1
            if not a or not b or a==b or not refs:
                continue
            counts["TRRUST","evidence_rows_accepted"]+=1
            yield evidence(a,b,1,"TRRUST","TRRUST v2 human",{"Activation":1,"Repression":-1}.get(effect,0),
                           "transcription","literature-curated transcriptional regulation",refs,
                           "curated/PMID","",(regulator,target),effect)


def signor(resolve,counts):
    with (DOWNLOAD/"signor.tsv").open(encoding="utf-8",errors="replace",newline="") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r["TAX_ID"]!="9606":
                continue
            counts["SIGNOR","raw_human_rows"]+=1
            effect=(r["EFFECT"] or "").casefold()
            mech=(r["MECHANISM"] or "").casefold()
            sgn=1 if effect.startswith("up-regulates") else -1 if effect.startswith("down-regulates") else 0
            refs=pmids(r["PMID"])
            if not sgn or not refs or not mech:
                continue
            kinds=(r["TYPEA"],r["TYPEB"])
            if any(k not in ("protein","mirna","rna","ncrna","lncrna") for k in kinds):
                continue
            a,b=(resolve(r[f"ENTITY{k}"],r[f"ID{k}"],r[f"TYPE{k}"]) for k in ("A","B"))
            if not a or not b or a==b:
                continue
            if mech=="transcriptional regulation":
                stage,kind=1,"transcription"
            elif mech in ("post transcriptional regulation","translation regulation"):
                # Translation-only controls amount of protein and is not evidence of mRNA change.
                stage,kind=3,"post_transcription" if mech=="post transcriptional regulation" else "translation"
            elif r["DIRECT"]=="YES" and kinds==("protein","protein"):
                stage=2
                kind="protein_activity" if mech in {"binding","relocalization","guanine nucleotide exchange factor","gtpase-activating protein"} else "ptm"
                if "quantity" in effect:
                    kind="protein_quantity"
            else:
                continue
            counts["SIGNOR","evidence_rows_accepted"]+=1
            detail={k.lower():r[k] for k in ("EFFECT","DIRECT","RESIDUE","CELL_DATA","TISSUE_DATA","SCORE")}
            yield evidence(a,b,stage,"SIGNOR","SIGNOR 3 human",sgn,kind,mech,refs,
                           f"curated; SIGNOR score={r['SCORE'] or 'unknown'}",r["SIGNOR_ID"],
                           (r["IDA"],r["IDB"]),json.dumps(detail,ensure_ascii=False))


def mirtarbase(resolve,counts):
    path=DOWNLOAD/"mirtarbase_reporter.csv"
    if not path.is_file():
        return
    with path.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if (r["Species (miRNA)"],r["Species (Target Gene)"])!=("hsa","hsa"):
                continue
            counts["miRTarBase v11","raw_human_rows"]+=1
            assay=r["Experiments"]
            refs=pmids(r["References (PMID)"].replace("//",";"))
            if not refs or r["Reporter assay"]!="1" or "luciferase" not in assay.casefold():
                continue
            a=resolve(r["miRNA"],entity="mirna")
            b=resolve(r["Target Gene"],r["Target Gene (Entrez ID)"])
            if not a or not b or a==b:
                continue
            # Publication and assay lists are aggregated at the MTI level;
            # neither the sign nor mRNA abundance can be assigned just from a reporter.
            counts["miRTarBase v11","evidence_rows_accepted"]+=1
            yield evidence(a,b,3,"miRTarBase","miRTarBase v11 reporter",0,"rna_reporter",
                           "human MTI reporter assay",refs,"functional; sign unknown",r["miRTarBase ID"],
                           (r["miRNA"],r["Target Gene (Entrez ID)"]),assay)


def pathway_commons(resolve,counts):
    path=DOWNLOAD/"pc14_detailed.tsv.gz"
    if not path.is_file():
        return
    with gzip.open(path,"rt",encoding="utf-8",errors="replace") as f:
        for line in f:
            cols=line.rstrip("\n").split("\t")
            if len(cols)<7 or cols[1] not in {"controls-expression-of","controls-phosphorylation-of"}:
                continue
            counts["Pathway Commons","explicit_control_rows"]+=1
            # Use only the Reactome-only branch, so that provenance and literature
            # are not distributed across unrelated sources by the SIF projection.
            if cols[3].casefold()!="reactome":
                continue
            refs=pmids(re.sub(r"(?i)pubmed:","",cols[4]))
            if not refs:
                continue
            a,b=resolve(cols[0]),resolve(cols[2])
            if not a or not b or a==b:
                continue
            kind="transcription" if cols[1]=="controls-expression-of" else "ptm"
            counts["Pathway Commons","evidence_rows_accepted"]+=1
            yield evidence(a,b,3,"Reactome","Pathway Commons v14/Reactome",0,kind,cols[1],refs,
                           "BioPAX inferred controller; sign unknown","",(cols[0],cols[2]),json.dumps(cols[3:]))


def classify_targets(rows,baseline,approved,index,gencode,graph_nodes):
    missing=defaultdict(list)
    for sid,row in rows.items():
        if not baseline[sid]["target"]:
            missing[row["effect_gene"]].append(row)
    for symbol,questions in sorted(missing.items()):
        known={symbol} if symbol in approved else index.get(symbol.casefold(),set())
        ann=gencode.get(symbol,set())
        if not known and len({x[0] for x in ann})==1:
            known=index.get(next(iter(ann))[0].casefold(),set())
        canonical=next(iter(known)) if len(known)==1 else ""
        data=approved.get(canonical,{})
        raw_type=data.get("locus_type") or "/".join(sorted({x[1] for x in ann})) or "unknown"
        lower=raw_type.casefold()
        biotype="pseudogene" if "pseudo" in lower else "miRNA" if "mirna" in lower or "micro" in lower else "lncRNA" if "lnc" in lower or "long non" in lower else "protein_coding" if "protein" in lower else "unknown" if lower=="unknown" else "other"
        yield dict(input=symbol,canonical=canonical,hgnc=data.get("hgnc_id",""),
                   ensembl=data.get("ensembl_gene_id",""),gencode=";".join(sorted({x[0] for x in ann})),
                   raw_biotype=raw_type,biotype=biotype,questions=len(questions),
                   first_graph=next((v for v,nodes in graph_nodes.items() if (canonical or symbol) in nodes),"not_indexed"),
                   source_questions=json.dumps(Counter(r["source"] for r in questions),ensure_ascii=False))


def main():
    csv.field_size_limit(100_000_000)
    OUT.mkdir(parents=True,exist_ok=True)
    GRAPH_DIR.mkdir(parents=True,exist_ok=True)
    with gzip.open(BASE,"rt",encoding="utf-8",newline="") as f:
        original={(r["source"],r["target"]):r for r in csv.DictReader(f,delimiter="\t")}
    existing={x for pair in original for x in pair}
    approved,index,gencode=identifiers()
    resolve=resolver(approved,index,existing)
    license_file=DOWNLOAD/"omni_resources.json"
    licenses=json.loads(license_file.read_text(encoding="utf-8"))
    counts=Counter()
    grouped=defaultdict(list)
    seen=set()
    path=GRAPH_DIR/"edge_evidence.tsv.gz"
    with gzip.open(path,"wt",encoding="utf-8",newline="") as f:
        writer=None
        streams=(trrust(resolve,counts),signor(resolve,counts),omni(resolve,licenses,counts),mirtarbase(resolve,counts),pathway_commons(resolve,counts))
        for stream in streams:
            for record in stream:
                key=tuple(record.values())
                if key in seen:
                    continue
                seen.add(key)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=record,delimiter="\t")
                    writer.writeheader()
                writer.writerow(record)
                pair=record["source"],record["target"]
                grouped[pair].append({k:record[k] for k in ("stage","database","dataset","relation","sign","pmids")})
    del seen
    print("Normalized evidence:",len(grouped),"unique directed pairs",flush=True)
    nodes={"G0":existing}
    contributions=[]
    base_types=Counter(r["type"] for r in original.values())
    summary=[dict(graph="G0",nodes=len(existing),edges=len(original),new_edges=0,new_nodes=0,
                  signed=sum(r["sign"]!="0" for r in original.values()),conflicting_added_pairs=0)]
    for version in (1,2,3):
        g=f"G{version}"
        earlier=nodes[f"G{version-1}"]
        node_set=set(existing)
        total_signed=summary[0]["signed"]
        n_new, conflict=0,0
        with gzip.open(GRAPH_DIR/f"{g}.tsv.gz","wt",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=("source","target","sign","type","weight"),delimiter="\t")
            writer.writeheader()
            writer.writerows(original.values())
            for pair,items in sorted(grouped.items()):
                if pair in original:
                    continue
                accepted=[r for r in items if r["stage"]<=version]
                if not accepted:
                    continue
                # Freeze pair sign once first added, retaining cumulative topology.
                first=min(x["stage"] for x in accepted)
                first_items=[x for x in accepted if x["stage"]==first]
                signs={r["sign"] for r in first_items if r["sign"]}
                kinds=sorted({r["relation"] for r in first_items})
                chosen=next(iter(signs)) if len(signs)==1 else 0
                conflict+=len(signs)>1
                writer.writerow(dict(source=pair[0],target=pair[1],sign=chosen,type="|".join(kinds),weight=1.0))
                n_new+=1
                node_set.update(pair)
                total_signed+=bool(chosen)
                if first==version:
                    labels=sorted({x["dataset"] for x in first_items})
                    contributions.append(dict(graph=g,source=pair[0],target=pair[1],datasets=";".join(labels),
                                              original_resources=";".join(sorted({x["database"] for x in first_items})),
                                              first_sign=chosen))
        nodes[g]=node_set
        summary.append(dict(graph=g,nodes=len(node_set),edges=len(original)+n_new,
                            new_edges=len(original)+n_new-summary[-1]["edges"],new_nodes=len(node_set-earlier),
                            signed=total_signed,conflicting_added_pairs=conflict))
    write_csv(OUT/"graph_sizes.csv",summary)
    write_csv(OUT/"edge_dataset_contributions.csv",contributions)
    write_csv(OUT/"source_filters.csv",(dict(source=s,check=k,count=n) for (s,k),n in sorted(counts.items())))
    rows,baseline=rows_and_baseline()
    write_csv(OUT/"missing_target_biotypes.csv",classify_targets(rows,baseline,approved,index,gencode,nodes))
    sources={
      "omni_archive.tsv.xz":f"https://archive.omnipathdb.org/{SNAPSHOT}/omnipath_webservice_interactions.tsv.xz",
      "omni_resources.json":"https://omnipathdb.org/resources",
      "trrust.tsv":"https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv",
      "signor.tsv":"https://signor.uniroma2.it/download_entity.php?organism=human&format=csv&submit=Download",
      "pc14_detailed.tsv.gz":"https://download.baderlab.org/PathwayCommons/PC2/v14/pc-hgnc.txt.gz",
      "mirtarbase_reporter.csv":"https://awi.cuhk.edu.cn/miRTarBase/downloads/files/11.0/miRTarBase_SE_R.csv",
      "mirtarbase_license.txt":"https://awi.cuhk.edu.cn/miRTarBase/downloads/files/LICENSE"
    }
    manifest={name:dict(url=url,sha256=sha(DOWNLOAD/name) if (DOWNLOAD/name).is_file() else None) for name,url in sources.items()}
    manifest.update(base_graph_sha256=sha(BASE),base_edge_types=base_types,base_release="unknown",
                    hgnc_sha256=sha(HGNC),gencode_sha256=sha(GENCODE),
                    evidence_exclusions_sha256=sha(OUT/"evidence_exclusions.tsv"),
                    resource_licenses={key:value.get("license",{}) for key,value in licenses.items()})
    (OUT/"sources.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(summary,flush=True)


if __name__=="__main__":
    main()
