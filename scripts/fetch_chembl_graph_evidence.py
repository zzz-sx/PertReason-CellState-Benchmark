"""Cache official ChEMBL JSON evidence in SQLite for exact-structure joins."""
import json
import sqlite3
from pathlib import Path
from subprocess import run
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/".downloads/graph_expansion"
API="https://www.ebi.ac.uk/chembl/api/data/"


def fetch(resource,**query):
    url=API+resource+".json?"+urlencode(query)
    process=run(["curl.exe","-fLsS","--connect-timeout","10","--max-time","25",url],capture_output=True)
    if process.returncode!=0:
        print(resource,"query failed",process.returncode,flush=True)
        return []
    data=json.loads(process.stdout)
    if data.get("page_meta",{}).get("next"):
        raise ValueError(f"Unexpected pagination in {resource} snapshot")
    return data[resource+"s"]


def main():
    old=json.loads((ROOT/".downloads/chembl_evidence.json").read_text(encoding="utf-8"))
    molecules={x["molecule_chembl_id"]:x for x in old["molecules"]}
    ids=sorted(molecules)
    mechanisms=[]
    for offset in range(0,len(ids),12):
        mechanisms.extend(fetch("mechanism",molecule_chembl_id__in=",".join(ids[offset:offset+12]),limit=1000))
    targets={}
    names=sorted({x["target_chembl_id"] for x in mechanisms if x["target_chembl_id"]})
    for offset in range(0,len(names),15):
        targets.update({x["target_chembl_id"]:x for x in fetch("target",target_chembl_id__in=",".join(names[offset:offset+15]),limit=1000)})
    with sqlite3.connect(DATA/"chembl_api_subset.sqlite") as db:
        for name,records in (("molecules",molecules.values()),("mechanisms",mechanisms),("targets",targets.values())):
            db.execute(f"CREATE TABLE IF NOT EXISTS {name} (payload TEXT NOT NULL)")
            db.execute(f"DELETE FROM {name}")
            db.executemany(f"INSERT INTO {name} VALUES (?)",[(json.dumps(x),) for x in records])
    print("ChEMBL subset:",len(molecules),len(mechanisms),len(targets),flush=True)


if __name__=="__main__":
    main()
