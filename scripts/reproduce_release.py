"""Check, rebuild or rerun the published final 1K prompts independently of old runs."""
import argparse
import csv
import io
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from build_cell_state_prompts import StateProfiler, assemble_prompt
from build_mapped_omnipath_prompts import graph_block
from calibrate_threshold_v2 import OUT
from compare_path_coverage import WORKER, init_worker, mapping_inputs, status_for
from prepare_overnight import PLAIN, ROOT, SUBSET, freeze_data, read_rows, sha
from prepare_threshold_v2 import official_basal, render_tiers, same_search
from run_overnight import configured_key, send
from verify_final_stage import ARMS, FINAL, FINAL_METRICS, LABELS, indexed, score_rows

SETTINGS = {
    "e2a": ("e2a_raw_cellsentence", 300, 50),
    "e2b": ("e2b_denoised_cellsentence", 300, 50),
    "e3a": ("e3a_rankvalue_cellsentence", 300, 50),
    "e3b": ("e3b_zscore_signature", 100, 50),
}


def graph_search(job):
    state, low, batch = job
    values = dict(zip(WORKER["genes"], WORKER["expression"][state]))
    rows = [(r["sample_id"], *mapping_inputs("curated", r["source"], r["perturbation"],
                                            r["effect_gene"], WORKER)) for r in batch]
    return same_search(values, low, rows, 3 if batch[0]["source"] == "Tahoe-100M" else 4)


def rebuild(destination, workers):
    rows, _ = freeze_data()
    thresholds = indexed(json.loads((OUT / "calibrated_thresholds.json").read_text(encoding="utf-8"))["test_thresholds"])
    groups = defaultdict(list)
    for original in rows:
        row = {k: v for k, v in original.items() if k != "ground_truth"}
        groups[row["state_id"], thresholds[row["sample_id"]]["low"]].append(row)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        paths = {k: v for part in pool.map(graph_search, ((s, t, b) for (s, t), b in groups.items()))
                 for k, v in part.items()}
    init_worker()
    profile = StateProfiler(WORKER["genes"], WORKER["expression"])
    graph = WORKER["graph"]
    author = official_basal()
    prompts = {arm: [] for arm in ARMS}
    frozen = {arm: indexed(read_rows(FINAL / "prompts" / f"{arm}.jsonl")) for arm in ARMS}
    for original in rows:
        row = {k: v for k, v in original.items() if k != "ground_truth"}
        sid, state = row["sample_id"], row["state_id"]
        anchor = profile.anchor_block(row)
        blocks = {arm: "" for arm in PLAIN}
        for arm, (fmt, high, low) in SETTINGS.items():
            blocks[arm] = profile.global_state_block(state, row["cell_context"], fmt, high, low, False)
        blocks["e2a_plus"] = blocks["e2a"]
        text = {arm: assemble_prompt(row, blocks[arm], "" if arm in {"e0", "e2a"} else anchor)
                for arm in PLAIN}
        found = paths[sid]
        if status_for(*found) == "nonzero_hop":
            a, genes, edges = graph_block(row, found, profile, graph, False)
            b, _, _ = graph_block(row, found, profile, graph, True)
            tier, _ = render_tiers(row, genes, edges, profile, thresholds[sid], author)
            text.update({k: assemble_prompt(row, "", block)
                         for k, block in zip(("e7a", "e7b", "pertreason_style"), (a, b, tier))})
        else:
            text.update(dict.fromkeys(("e7a", "e7b", "pertreason_style"), text["e1"]))
        for arm, prompt in text.items():
            if prompt != frozen[arm][sid]["prompt"]:
                raise ValueError(f"Rebuilt request text differs: {arm}/{sid}")
            prompts[arm].append({"sample_id": sid, "prompt": prompt})
    destination.mkdir(parents=True, exist_ok=True)
    for arm, records in prompts.items():
        file = destination / f"{arm}.jsonl"
        with file.open("x", encoding="utf-8", newline="\n") as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("Rebuilt and matched all 10,000 request texts.")


def verify(predictions, published):
    manifest = json.loads((FINAL_METRICS.parent / "manifest.json").read_text(encoding="utf-8"))
    scores = []
    common = None
    for arm in ARMS:
        prompt = FINAL / "prompts" / f"{arm}.jsonl"
        pred = predictions / f"{arm}.jsonl"
        if sha(prompt) != manifest["arms"][arm]["prompt"]["sha256"]:
            raise ValueError(f"Prompt digest mismatch: {arm}")
        if published and sha(pred) != manifest["arms"][arm]["prediction"]["sha256"]:
            raise ValueError(f"Prediction digest mismatch: {arm}")
        prompts = indexed(read_rows(prompt))
        rows = indexed(read_rows(pred))
        labels = {sid: tuple(row[k] for k in ("source", "state_id", "ground_truth")) for sid, row in rows.items()}
        if prompts.keys() != rows.keys() or len(rows) != 1000 or any(x[2] not in LABELS for x in labels.values()):
            raise ValueError(f"Invalid sample alignment: {arm}")
        if common is None:
            common = labels
        elif labels != common:
            raise ValueError(f"Ground truth alignment differs: {arm}")
        scores.extend(score_rows(arm, list(rows.values())))
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=scores[0])
    w.writeheader()
    w.writerows(scores)
    if published:
        if out.getvalue().encode("utf-8-sig") != FINAL_METRICS.read_bytes():
            raise ValueError("Metric comparison failed")
        print("10,000 predictions verified; 40 overall and source metric rows reproduced.")
    else:
        dest = predictions / "metrics.csv"
        dest.write_bytes(out.getvalue().encode("utf-8-sig"))
        print(dest)


def infer(arm, limit, destination):
    expected = indexed(read_rows(SUBSET))
    rows = read_rows(FINAL / "prompts" / f"{arm}.jsonl")[:limit]
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / f"{arm}.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        key = configured_key()
        for row in rows:
            sid = row["sample_id"]
            result = send(row["prompt"], key)
            result.update({x: expected[sid][x] for x in ("sample_id", "source", "state_id", "ground_truth")})
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            if result["status"] != "valid":
                raise SystemExit(f"Stopped at {sid}: {result['status']}; inspect the saved response before retrying.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(required=True, dest="action")
    verify_args = mode.add_parser("verify")
    verify_args.add_argument("--predictions", type=Path)
    rebuild_args = mode.add_parser("rebuild-prompts")
    rebuild_args.add_argument("--output", type=Path, required=True)
    rebuild_args.add_argument("--workers", type=int, default=5)
    infer_args = mode.add_parser("infer")
    infer_args.add_argument("--arm", choices=ARMS, required=True)
    infer_args.add_argument("--limit", type=int, choices=range(1, 1001), required=True, metavar="1..1000")
    infer_args.add_argument("--output", type=Path, required=True)
    infer_args.add_argument("--confirm-paid-api", action="store_true", required=True)
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.predictions or FINAL / "predictions", args.predictions is None)
    elif args.action == "rebuild-prompts":
        rebuild(args.output, args.workers)
    else:
        infer(args.arm, args.limit, args.output)


if __name__ == "__main__":
    main()
