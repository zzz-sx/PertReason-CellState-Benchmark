"""Run the frozen AutoDL Art 1K benchmark with a durable request ledger."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from prepare_overnight import ARMS, ROOT, RUN, SUBSET, read_rows, sha


URL = "https://www.autodl.art/api/v1/responses"
PARAMS = {"model":"gpt-5.6-sol", "reasoning":{"effort":"medium"}, "max_output_tokens":2048, "store":False}
LIMIT = 11000
WINDOW_SECONDS = 8*3600
ANSWER = re.compile(r"<answer>\s*(up|down|unchanged)\s*</answer>\s*$", re.I)
ANSWER_TAG = re.compile(r"<answer\b", re.I)
RETRY_HTTP = {429, 500, 502, 503, 504}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def configured_key():
    key = os.getenv("AUTODL_ART_API_KEY","").strip()
    if not key and (ROOT/".env").is_file():
        for line in (ROOT/".env").read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"^\s*(?:export\s+)?AUTODL_ART_API_KEY\s*=\s*(.*)$", line)
            if m:
                key = m[1].strip().strip('"\x27')
                break
    if not key:
        raise SystemExit("AUTODL_ART_API_KEY is missing")
    return key


def safe_number(d, name):
    value = d.get(name) if isinstance(d, dict) else None
    return value if type(value) is int and value >= 0 else None


def response_record(z):
    items = [entry for x in z.get("output", []) if x.get("type")=="message"
             for entry in (x.get("content") or [])]
    text = z.get("output_text") or "".join(
        t.get("text") or "" for t in items if t.get("type")=="output_text")
    refusal = any(t.get("type")=="refusal" for t in items)
    details = z.get("incomplete_details") or {}
    state = z.get("status")
    model = z.get("model")
    effective_reasoning = (z.get("reasoning") or {}).get("effort")
    usage = z.get("usage") or {}
    inp, out = usage.get("input_tokens_details"), usage.get("output_tokens_details")
    num = {k:safe_number(usage,k) for k in ("input_tokens","output_tokens","total_tokens")}
    num.update(cached_tokens=safe_number(inp,"cached_tokens"), reasoning_tokens=safe_number(out,"reasoning_tokens"),
               cache_write_tokens=safe_number(inp,"cache_write_tokens"))
    m = ANSWER.search(text)
    if (model and model != PARAMS["model"]) or effective_reasoning not in (None, PARAMS["reasoning"]["effort"]):
        status = "wrong_model_or_effort"
    elif state == "incomplete":
        status = "truncated" if details.get("reason") in {"max_output_tokens", "length"} else "incomplete"
    elif state != "completed":
        status = "api_error"
    elif refusal:
        status = "refusal"
    elif not text.strip():
        status = "empty"
    elif not m or len(ANSWER_TAG.findall(text)) != 1 or text.lower().count("<thinking>") > text.lower().count("</thinking>"):
        status = "parse_failure"
    else:
        status = "valid"
    return dict(status=status, prediction=m[1].lower() if status=="valid" else None, response_text=text,
                usage=num, response_id=z.get("id"), response_model=model, response_status=state,
                reasoning_effort=effective_reasoning, incomplete_reason=details.get("reason"),
                retryable=False, fatal=status=="wrong_model_or_effort")


def send(prompt, key):
    start = time.monotonic()
    encoded = json.dumps({**PARAMS,"input":prompt},ensure_ascii=False).encode("utf-8")
    request = Request(URL,data=encoded,method="POST",
                      headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    try:
        with build_opener(NoRedirect).open(request,timeout=150) as resp:
            result = response_record(json.load(resp))
            result["http"] = resp.status
    except HTTPError as e:
        raw = e.read(16000).decode("utf-8","replace").lower()
        fatal = (e.code not in RETRY_HTTP or any(flag in raw for flag in
                 ("insufficient_quota","insufficient balance","insufficient_quota","余额不足","model_not_found","model unavailable")))
        retry_after = e.headers.get("Retry-After","") if e.headers else ""
        result = {"status":"api_error","http":e.code,"fatal":fatal,"retryable":not fatal,
                  "retry_after_s":min(90,int(retry_after)) if retry_after.isascii() and retry_after.isdecimal() else 0}
    except (OSError, ValueError, TypeError, AttributeError) as e:
        # A timeout or broken response may already have been billed.
        is_timeout = isinstance(e, TimeoutError) or isinstance(getattr(e,"reason",None), TimeoutError)
        result={"status":"timeout_uncertain" if is_timeout else "transport_uncertain",
                "error_class":type(e).__name__,"fatal":False,"retryable":False}
    result["latency_s"] = round(time.monotonic()-start,4)
    return result


@contextmanager
def single_runner():
    lock = (RUN/"worker.lock").open("a+b")
    if lock.tell()==0:
        lock.write(b"x")
        lock.flush()
    lock.seek(0)
    try:
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally:
        lock.close()


def open_run():
    probe = read_rows(RUN/"connection.jsonl")
    accepted = [r for r in probe if r["type"]=="connect_result" and r.get("model")==PARAMS["model"]
                and r.get("http")==200 and r.get("exact_ok") and r.get("endpoint")==URL]
    if not accepted:
        raise ValueError("An accepted, matching connection record is required")
    attempts = [r for r in probe if r["type"]=="connect"]
    started_at = min(r["started_at"] for r in attempts)
    probe_n = sum(r["attempts_reserved"] for r in attempts)
    bundle=json.loads((RUN/"prompt_bundle.json").read_text(encoding="utf-8"))
    expected_rows = read_rows(SUBSET)
    expected = {r["sample_id"] for r in expected_rows}
    assert tuple(bundle["arms"])==ARMS and len(expected)==len(expected_rows)==1000
    assert sha(SUBSET)==bundle["subset_sha256"]
    prompt_rows = {}
    for arm in ARMS:
        p=RUN/"prompts"/f"{arm}.jsonl"
        rows=read_rows(p)
        if sha(p)!=bundle["prompts"][arm] or len(rows)!=1000 or {r["sample_id"] for r in rows}!=expected:
            raise ValueError(f"Prompt bundle mismatch: {arm}")
        prompt_rows[arm] = {r["sample_id"]:r["prompt"] for r in rows}
    fingerprint = hashlib.sha256(json.dumps(dict(endpoint=URL,params=PARAMS,
        inputs=bundle["prompts"],subset=bundle["subset_sha256"],runner=sha(Path(__file__)),
        started_at=started_at,probe_n=probe_n),sort_keys=True).encode()).hexdigest()
    db=sqlite3.connect(RUN/"ledger.sqlite")
    db.executescript("""PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS config (fingerprint TEXT);
        CREATE TABLE IF NOT EXISTS attempt (id INTEGER PRIMARY KEY, arm TEXT, sid TEXT, started REAL, result TEXT);
        CREATE TABLE IF NOT EXISTS terminal (arm TEXT, sid TEXT, result TEXT, PRIMARY KEY(arm,sid));""")
    prior=db.execute("SELECT fingerprint FROM config").fetchone()
    if prior and prior[0]!=fingerprint:
        raise SystemExit("Run fingerprint differs; will not send requests against this ledger")
    if not prior:
        with db:
            db.execute("INSERT INTO config VALUES (?)",(fingerprint,))
    receipt=RUN/"run_config.json"
    if not receipt.exists():
        receipt.write_text(json.dumps(dict(endpoint=URL,request_parameters=PARAMS,
            prompt_bundle_sha256=sha(RUN/"prompt_bundle.json"), fingerprint=fingerprint,
            request_cap=LIMIT,deadline_unix=started_at+WINDOW_SECONDS),indent=2)+"\n",encoding="utf-8")
    with db:
        pending=db.execute("SELECT id,arm,sid FROM attempt WHERE result IS NULL").fetchall()
        for aid,arm,sid in pending:
            unknown=json.dumps(dict(status="interrupted_uncertain",retryable=False,fatal=False))
            db.execute("UPDATE attempt SET result=? WHERE id=?",(unknown,aid))
            db.execute("INSERT OR IGNORE INTO terminal VALUES (?,?,?)",(arm,sid,unknown))
    return db, bundle, expected_rows, prompt_rows, started_at, probe_n


def state_file(reason,total,attempts,workers,deadline):
    path=RUN/"progress.json"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(status=reason,completed=total,planned=10000,requests_reserved=attempts,
                                  workers=workers,deadline_unix=deadline,updated_unix=time.time()),
                              ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, choices=range(1,17), metavar="1..16")
    args=parser.parse_args()
    key=configured_key()
    with single_runner():
        db,bundle,rows,prompts,started,probe_n=open_run()
        deadline=started+WINDOW_SECONDS
        pilot_ids=set(bundle["pilot_sample_ids"])
        pilot=[(arm,sid) for sid in bundle["pilot_sample_ids"] for arm in ARMS]
        remainder=[(arm,r["sample_id"]) for r in rows if r["sample_id"] not in pilot_ids for arm in ARMS]
        done={(a,s):json.loads(v) for a,s,v in db.execute("SELECT arm,sid,result FROM terminal")}
        known = dict(((a,s),n) for a,s,n in db.execute("SELECT arm,sid,count(*) FROM attempt GROUP BY arm,sid"))
        used = probe_n + sum(known.values())
        workers = args.workers
        reason = None
        backoff_until = 0.0
        backoffs = 0
        clean_streak = 0
        last_print = 0
        state_file("running",len(done),used,workers,deadline)
        with ThreadPoolExecutor(max_workers=16) as pool:
            for batch in (pilot,remainder):
                queue=iter(pair for pair in batch if pair not in done)
                queued_retries=[]
                pending={}
                exhausted=False
                while pending or not exhausted or queued_retries:
                    while not reason and len(pending)<workers and time.monotonic()>=backoff_until:
                        if time.time()>=deadline or used>=LIMIT:
                            reason="window_expired" if time.time()>=deadline else "request_cap"
                            break
                        if queued_retries:
                            pair=queued_retries.pop(0)
                        elif not exhausted:
                            pair=next(queue,None)
                            if pair is None:
                                exhausted=True
                                break
                        else:
                            break
                        arm,sid=pair
                        if pair in done or known.get(pair,0)>=2:
                            continue
                        with db:
                            aid=db.execute("INSERT INTO attempt(arm,sid,started) VALUES (?,?,?)",
                                           (arm,sid,time.time())).lastrowid
                        used+=1
                        known[pair]=known.get(pair,0)+1
                        pending[pool.submit(send,prompts[arm][sid],key)]=(pair,aid)
                    if not pending:
                        if reason or (exhausted and not queued_retries):
                            break
                        time.sleep(max(.1,min(1,backoff_until-time.monotonic())))
                        continue
                    completed,_=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                    for future in completed:
                        pair,aid=pending.pop(future)
                        result=future.result()
                        arm,sid=pair
                        if result.get("fatal"):
                            reason=f"system_stop_{result.get('http',result['status'])}"
                        if result.get("retryable"):
                            backoffs+=1
                            clean_streak=0
                            if backoffs>=3:
                                workers=max(2,workers//2)
                                backoff_until=max(backoff_until,time.monotonic()+max(min(60,2**min(backoffs-1,6)),
                                                                                     result.get("retry_after_s",0)))
                            else:
                                backoff_until=max(backoff_until,time.monotonic()+max(2,result.get("retry_after_s",0)))
                            if backoffs>=10:
                                reason="repeated_limits_or_server_errors"
                        elif result["status"]=="valid":
                            clean_streak+=1
                            if clean_streak>=60:
                                backoffs=0
                            if batch is remainder and clean_streak%250==0:
                                workers=min(16,workers+2)
                        else:
                            clean_streak=0
                        retry=(result.get("retryable") and known[pair]<2 and not reason)
                        with db:
                            payload=json.dumps(result,ensure_ascii=False)
                            db.execute("UPDATE attempt SET result=? WHERE id=?",(payload,aid))
                            if retry:
                                queued_retries.append(pair)
                            else:
                                db.execute("INSERT INTO terminal VALUES (?,?,?)",(arm,sid,payload))
                                done[pair]=result
                    if len(done)-last_print>=25:
                        last_print=len(done)
                        print(f"{len(done)}/10000 terminal, {used} reserved HTTP requests, concurrency {workers}",flush=True)
                        state_file(reason or "running",len(done),used,workers,deadline)
                if reason:
                    break
                if batch is pilot:
                    bad=[p for p in pilot if p not in done or done[p]["status"]!="valid"]
                    if bad:
                        reason="pilot_validation_failed"
                        counts={}
                        for p in bad:
                            tag=done.get(p,{}).get("status","missing")
                            counts[tag]=counts.get(tag,0)+1
                        print(f"Pilot terminal validation failures: {counts}",flush=True)
                        break
                    print("Pilot verified: 30/30 valid responses, continuing frozen run.",flush=True)
        reason=reason or ("completed" if len(done)==10000 else "unfinished")
        state_file(reason,len(done),used,workers,deadline)
        print(f"Run state {reason}; {len(done)}/10000 terminal, {used}/{LIMIT} HTTP reservations.",flush=True)
        return 0 if reason=="completed" else 2


if __name__=="__main__":
    raise SystemExit(run())
