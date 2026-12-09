"""Maintain an evidence-led Tahoe action registry without changing the G0 mapping."""
import csv
import sqlite3
import json
from collections import defaultdict
from prepare_overnight import ROOT
from evaluate_graph_expansion import OUT, write_csv
from build_graph_expansion import identifiers

BASE = ROOT/"results/omnipath_coverage_error"
TAHOE=ROOT/"data/knowledge_graphs/tahoe"


def read(path,delimiter=","):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f,delimiter=delimiter))


def action_direction(value):
    text=value.casefold().replace("_"," ")
    if any(word in text for word in ("antagonis","inhibi","block","degrad","poison")):
        return -1
    if any(word in text for word in ("agonis","activat","stabiliz","positive allosteric modulator")):
        return 1
    return 0


def chembl_mechanisms(structures,index):
    path=ROOT/".downloads/graph_expansion/chembl_api_subset.sqlite"
    if not path.is_file():
        return []
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as db:
        molecules={r["molecule_chembl_id"]:r for r in (json.loads(x[0]) for x in db.execute("SELECT payload FROM molecules"))}
        targets={r["target_chembl_id"]:r for r in (json.loads(x[0]) for x in db.execute("SELECT payload FROM targets"))}
        mechanisms=[json.loads(x[0]) for x in db.execute("SELECT payload FROM mechanisms")]
    by_key=defaultdict(list)
    for drug,key in structures.items():
        if key:
            by_key[key].append(drug)
    selected=[]
    for r in mechanisms:
        mol=molecules[r["molecule_chembl_id"]]
        key=(mol["molecule_structures"] or {}).get("standard_inchi_key")
        target=targets.get(r["target_chembl_id"],{})
        components=target.get("target_components",[])
        refs=[x["ref_url"] for x in r["mechanism_refs"] if x.get("ref_url") and x["ref_type"]!="Wikipedia"]
        human_single=(target.get("organism")=="Homo sapiens" and target.get("target_type")=="SINGLE PROTEIN"
                      and len(components)==1)
        genes=index.get((components[0].get("accession") or "").casefold(),set()) if human_single else set()
        scope="yes" if len(genes)==1 and r["direct_interaction"] and refs and not r.get("variant_sequence") else "qualified"
        for drug in by_key.get(key,[]):
            selected.append(dict(drug=drug,target=next(iter(genes)) if len(genes)==1 else "",
               action=r["action_type"],resource="ChEMBL 37 exact full InChIKey",
               url=";".join(refs) or f"https://www.ebi.ac.uk/chembl/compound/inspect/{r['molecule_chembl_id']}",
               assay_or_context=f"{r['mec_id']}; {r['mechanism_of_action']}; {target.get('organism')}; {target.get('target_type')}",
               chembl_compound=r["molecule_chembl_id"],chembl_target=r["target_chembl_id"],inchi_key=key,
               entry_policy=scope))
    return selected


def main():
    base=json.loads((BASE/"drug_targets_augmented.json").read_text(encoding="utf-8"))
    official=json.loads((TAHOE/"drug_targets_official.json").read_text(encoding="utf-8"))
    chembl=json.loads((ROOT/".downloads/chembl_evidence.json").read_text(encoding="utf-8"))
    previous=read(BASE/"drug_target_evidence.csv")
    proposed=read(OUT/"drug_actions_manual.tsv","\t")
    approved,index,_=identifiers()
    structures={drug:chembl["cid_to_key"].get(str(record["pubchem_cid"])) for drug,record in official.items()}
    chembl_rows=chembl_mechanisms(structures,index)
    write_csv(OUT/"chembl_exact_evidence.csv",chembl_rows)
    # New compounds require independent biological review. ChEMBL matches qualify
    # action annotations for an already adopted target, and remain review evidence elsewhere.
    for x in chembl_rows:
        if x["target"] not in base[x["drug"]]:
            x["entry_policy"]="qualified"
    proposed.extend(chembl_rows)
    collected=defaultdict(list)
    for d in previous:
        collected[d["drug"],d["graph_node"]].append((d["action"],d["database"],d["url"],d["scope"],"yes"))
    for d in read(TAHOE/"drug_targets_provenance.tsv","\t"):
        if d["action"] and d["evidence_url"] and (d["graph_node"] in base[d["drug"]]):
            collected[d["drug"],d["graph_node"]].append((d["action"],d["database"],d["evidence_url"],d["identity_match"],"yes"))
    overlay={drug:list(targets) for drug,targets in base.items()}
    for x in proposed:
        drug=x["drug"]
        for node in x["target"].split("|"):
            collected[drug,node].append((x["action"],x["resource"],x["url"],x["assay_or_context"],x["entry_policy"]))
            if x["entry_policy"]=="yes" and not base[drug] and node in approved:
                overlay[drug].append(node)
    registry=[]
    for drug in overlay:
        all_targeted=set(overlay[drug])|{g for d,g in collected if d==drug}
        label=official[drug]
        for target in sorted(all_targeted or {""}):
            candidates=collected[drug,target]
            directions={action_direction(a) for a,_,_,_,kind in candidates if kind=="yes"}-{0}
            if len(directions)>1:
                status="conflict"
            elif directions:
                status="supported"
            else:
                status="qualified" if candidates else "unknown"
            registry.append(dict(drug=drug,target=target,in_G0=int(target in base[drug]),in_followup=int(target in overlay[drug]),
                                 action_status=status,sign=next(iter(directions)) if len(directions)==1 else 0,
                                 species="Homo sapiens" if status=="supported" else "see evidence",
                                 action=";".join(sorted({x[0] for x in candidates})) or "unknown",
                                 pubchem_cid=label["pubchem_cid"],inchi_key=structures[drug] or "",
                                 official_form=label["official_name"],uniprot=approved.get(target,{}).get("uniprot_ids",""),
                                 provider_annotation=label["moa_fine"],sources=json.dumps(candidates,ensure_ascii=False)))
    (OUT/"drug_targets_followup.json").write_text(json.dumps({k:sorted(set(v)) if not base[k] else v for k,v in overlay.items()},
                                                            ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    write_csv(OUT/"drug_target_actions.csv",registry)
    first=read(BASE/"unmapped_drug_review.csv")
    write_csv(OUT/"remaining_drug_review.csv",(dict(drug=r["drug"],status="supported_followup" if overlay[r["drug"]] else "unresolved",
        pubchem_cid=r["pubchem_cid"],provider_candidates=r["provider_candidate_symbols"],previous_reason=r["reason"],
        review="See separate qualified evidence if present; exact human action unresolved for any empty entry" if not overlay[r["drug"]] else "New evidence independent of outcomes",
        accepted_targets=";".join(overlay[r["drug"]])) for r in first if r["status"]=="unresolved"))
    print("Drug records:",len(registry),"mapped",sum(bool(x) for x in overlay.values()),flush=True)


if __name__=="__main__":
    main()
