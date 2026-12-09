"""Run only the separately frozen three-arm threshold experiment."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
import sqlite3
import time
from collections import Counter
from pathlib import Path

import run_overnight as phase1
from prepare_threshold_v2 import ARMS, RUN, SUBSET, FORBIDDEN, ROOT, read_rows, sha


def load_bundle():
    path = RUN/"offline_prompt_bundle.json"
    bundle=json.loads(path.read_text(encoding="utf-8"))
    if any(sha(ROOT/name)!=digest for name,digest in bundle["upstream_sha256"].items()):
        raise ValueError("Upstream fingerprint mismatch")
    if sha(phase1.RUN/"prompt_bundle.json")!=bundle["original_bundle_sha256"]:
        raise ValueError("Original bundle changed")
    subset={r["sample_id"]: r["cell_context"] for r in read_rows(SUBSET)}
    if len(subset)!=1000 or sum(c=="DES9525" for c in subset.values())!=4:
        raise ValueError("Unexpected test sample IDs")
    count = bundle["eligible_per_arm"]
    if count not in (996,1000) or bundle["count_per_arm"]!=count:
        raise ValueError("Unexpected run scope")
    ids=[sid for sid,c in subset.items() if count==1000 or c!="DES9525"]
    prompts={}
    for arm in ARMS:
        file=RUN/"prompts"/f"{arm}.jsonl"
        rows=read_rows(file)
        if sha(file)!=bundle["prompts"][arm] or [r["sample_id"] for r in rows]!=ids:
            raise ValueError(f"Invalid frozen IDs or hash for {arm}")
        for r in rows:
            if FORBIDDEN.search(r["prompt"]) or "ground_truth" in r:
                raise ValueError("Forbidden field in frozen inputs")
            if r["threshold_status"] not in {"fixed","predicted","regression_fallback"}:
                raise ValueError("Unapproved threshold status")
        prompts[arm]={r["sample_id"]:r["prompt"] for r in rows}
    return path,ids,prompts


def atomic_json(file,payload):
    temporary=file.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    temporary.replace(file)


def run(workers):
    bundle,ids,prompts=load_bundle()
    key=phase1.configured_key()
    expected=len(ids)*len(prompts)
    version=dict(endpoint=phase1.URL, parameters=phase1.PARAMS,
                 frozen_bundle_sha256=sha(bundle), runner_sha256=sha(Path(__file__)),
                 original_transport_sha256=sha(Path(phase1.__file__)), requests=expected)
    identity=hashlib.sha256(json.dumps(version,sort_keys=True).encode()).hexdigest()
    phase1.RUN=RUN                 # Reuse only the existing lock; source file is unchanged.
    with phase1.single_runner(), sqlite3.connect(RUN/"ledger.sqlite") as db:
        db.executescript("""PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS config (fingerprint TEXT PRIMARY KEY, started REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS attempts
          (arm TEXT, sid TEXT, started REAL, result TEXT, PRIMARY KEY(arm,sid));""")
        row=db.execute("SELECT fingerprint,started FROM config").fetchone()
        if row and row[0]!=identity:
            raise ValueError("Refusing to resume a different frozen run")
        start=row[1] if row else time.time()
        if not row:
            with db:
                db.execute("INSERT INTO config VALUES (?,?)",(identity,start))
        atomic_json(RUN/"run_config.json",dict(version,fingerprint=identity,started=start))
        with db:
            db.execute("UPDATE attempts SET result=? WHERE result IS NULL",
                       (json.dumps({"status":"interrupted_uncertain","prediction":None}),))
        done={(a,s):json.loads(raw) for a,s,raw in db.execute("SELECT arm,sid,result FROM attempts")}
        statuses=Counter(r["status"] for r in done.values())
        ordered=[(a,s) for s in ids for a in prompts]
        todo=iter(pair for pair in ordered if pair not in done)
        cursor=next(todo,None)
        state="running"
        stop_submission=False
        deadline=start+phase1.WINDOW_SECONDS
        fast_starts=len(done)==0
        max_initial=9
        pending={}
        def progress(current):
            atomic_json(RUN/"progress.json",dict(status=current, completed=sum(statuses.values()), planned=expected,
                                                reserved=sum(statuses.values())+len(pending), outcomes=dict(statuses),
                                                updated=time.time()))
        progress(state)
        consecutive_rate_limits=0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while pending or (cursor is not None and not stop_submission):
                if time.time()>=deadline:
                    stop_submission=True
                    state="window_expired"
                concurrency=min(3,workers) if fast_starts and sum(statuses.values())<max_initial else workers
                while cursor is not None and not stop_submission and len(pending)<concurrency:
                    a,s=cursor
                    if fast_starts and sum(statuses.values())+len(pending)>=max_initial and sum(statuses.values())<max_initial:
                        break
                    with db:
                        db.execute("INSERT INTO attempts VALUES (?,?,?,NULL)",(a,s,time.time()))
                    pending[pool.submit(phase1.send,prompts[a][s],key)]=(a,s)
                    cursor=next(todo,None)
                if not pending:
                    break
                completed,_=wait(pending,return_when=FIRST_COMPLETED)
                for task in completed:
                    a,s=pending.pop(task)
                    try:
                        result=task.result()
                    except Exception as error:
                        result={"status":"transport_uncertain","error_class":type(error).__name__,
                                "prediction":None}
                    with db:
                        db.execute("UPDATE attempts SET result=? WHERE arm=? AND sid=?",(json.dumps(result),a,s))
                    statuses[result["status"]]+=1
                    if result.get("fatal"):
                        stop_submission=True
                        state=f"provider_stop_{result.get('http',result['status'])}"
                    consecutive_rate_limits=consecutive_rate_limits+1 if result.get("http")==429 else 0
                    if consecutive_rate_limits>=12 and not stop_submission:
                        stop_submission=True
                        state="provider_rate_limit"
                terminal=sum(statuses.values())
                if terminal==max_initial and fast_starts and statuses["valid"]==0 and not stop_submission:
                    stop_submission=True
                    state="pilot_no_valid_response"
                if terminal%20<len(completed) or terminal==max_initial or stop_submission:
                    progress(state)
                    print(f"{terminal}/{expected} {state}; {dict(statuses)}",flush=True)
        if sum(statuses.values())==expected:
            state="completed"
        elif state=="running":
            state="incomplete"
        progress(state)
        print(f"Run {state}. {sum(statuses.values())}/{expected} terminal.",flush=True)
        return int(state!="completed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=range(1,17),default=16)
    args=parser.parse_args()
    raise SystemExit(run(args.workers))
