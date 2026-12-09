"""Verify or publish the saved final 1K benchmark without model requests or fitting."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import io
import json
import math
import pickle
import shutil
import tempfile

import numpy as np
import sklearn

import audit_omnipath_coverage as audit
from build_cell_state_prompts import load_pre_expression
from calibrate_threshold_v2 import HGNC, OUT, PRE, RUN, SOURCE, split_rows
from prepare_overnight import PLAIN, ROOT, RUN as LEGACY, SUBSET, read_rows, sha
from prepare_threshold_v2 import official_basal
from run_threshold_v2 import load_bundle
from summarize_overnight import metrics


RETRY = ROOT / "outputs/phase1_invalid_retry_seed42/retry_responses.jsonl"
FINAL = ROOT / "outputs/final_1k"
FINAL_METRICS = ROOT / "results/final_1k/metrics.csv"
ARMS = dict.fromkeys(PLAIN, None) | {
    "e7a": "e7a_v2", "e7b": "e7b_v2", "pertreason_style": "pertreason_style_v2",
}
LABELS = ("up", "down", "unchanged")


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def indexed(rows):
    answer = {row["sample_id"]: row for row in rows}
    check(len(answer) == len(rows), "Duplicate sample_id")
    return answer


def completed_inputs():
    bundle = json.loads((LEGACY / "prompt_bundle.json").read_text(encoding="utf-8"))
    v2_path, _, _ = load_bundle()
    v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    subset = indexed(read_rows(SUBSET))
    pending = {(r["arm"], r["sample_id"]): r for r in read_rows(RETRY)}
    check(len(pending) == 11, "Expected eleven distinct authorized replacements")
    for arm, current in ARMS.items():
        run = RUN if current else LEGACY
        name = current or arm
        prompt = run / "prompts" / f"{name}.jsonl"
        prediction = run / "predictions" / f"{name}.jsonl"
        expected_hash = (v2 if current else bundle)["prompts"][name]
        check(sha(prompt) == expected_hash, f"Prompt digest: {arm}")
        original = indexed(read_rows(prediction))
        check(indexed(read_rows(prompt)).keys() == original.keys() == subset.keys(), f"Sample alignment: {arm}")
        effective = []
        for sample_id, q in subset.items():
            record = original[sample_id]
            replacement = pending.pop((arm, sample_id), None)
            if replacement:
                check(record["status"] != "valid" and replacement["status"] == "valid", f"Retry eligibility: {arm}/{sample_id}")
                record = record | {k: v for k, v in replacement.items() if k != "arm"}
            check(record["status"] == "valid" and record["prediction"] in LABELS
                  and all(record[k] == q[k] for k in ("ground_truth", "source", "state_id")),
                  f"Effective prediction: {arm}/{sample_id}")
            effective.append(record)
        yield arm, prompt, prediction, effective
    check(not pending, "An authorized replacement was not used")


def score_rows(arm, records):
    groups = {"all": records}
    groups.update({src: [r for r in records if r["source"] == src] for src in sorted({r["source"] for r in records})})
    for group, members in groups.items():
        m = metrics(members)
        predictions = Counter(r["prediction"] for r in members)
        confusion = Counter((r["ground_truth"], r["prediction"]) for r in members)
        yield dict(arm=arm, source=group, n=len(members),
                   **{key: m[key] for key in ("accuracy", "balanced_accuracy", "macro_f1")},
                   **{f"{label}_recall": m["per_class"][label]["recall"] for label in LABELS},
                   **{f"pred_{k}": predictions[k] for k in LABELS},
                   **{f"true_{t}_pred_{p}": confusion[t, p] for t in LABELS for p in LABELS})


def check_thresholds():
    train, test = split_rows()
    path = OUT / "training_sample_ids.txt"
    expected_ids = {r["sample_id"] for r in train}
    check(set(path.read_text(encoding="utf-8").splitlines()) == expected_ids, "9K complement")
    frozen = json.loads((OUT / "calibrated_thresholds.json").read_text(encoding="utf-8"))
    check(sha(path) == frozen["scope"]["training_sample_ids_sha256"] and sha(HGNC) == frozen["hgnc_sha256"],
          "Threshold source digests")
    decisions = indexed(frozen["test_thresholds"])
    check(decisions.keys() == indexed(test).keys(), "1K threshold decision IDs")
    check(Counter(r["status"] for r in decisions.values()) == {"fixed": 996, "regression_fallback": 4}, "Threshold status")
    contexts = {(r["source"], r["cell_context"]): r for r in frozen["calibration_contexts"]}
    for decision in decisions.values():
        if decision["status"] == "fixed":
            saved = contexts[decision["source"], decision["cell_context"]]
            check(all(saved[k] == decision[k] for k in ("low", "high", "expression_sha256")), "Fixed threshold replay")
    _, expression = load_pre_expression(PRE)
    for cutoff in ("low", "high"):
        with (RUN / f"threshold_model_{cutoff}.pkl").open("rb") as f:
            saved = pickle.load(f)
        check(saved["sklearn"] == sklearn.__version__ and len(saved["models"]) == 3, f"{cutoff} model version")
        for model in saved["models"].values():
            check(model.n_features_in_ == 101 and len(model.estimators_) == 500, f"{cutoff} model shape")
        for item in test:
            expected = decisions[item["sample_id"]]
            if expected["status"] == "regression_fallback":
                x = np.percentile(expression[item["state_id"]], np.arange(101)).reshape(1, -1)
                actual = saved["models"][item["source"]].predict(x)[0]
                check(math.isclose(actual, expected[cutoff], abs_tol=1e-12), f"Replay {cutoff} for {item['sample_id']}")
    check(callable(official_basal()), "Frozen author formatter")
    print("Verified 9K complement, 996 fixed threshold pairs, and replayed 4 fallback pairs with both stored models.")


def check_coverage():
    expected = indexed(read_rows(SOURCE))
    held = set(indexed(read_rows(SUBSET)))
    frozen = indexed(read_rows(RUN / "prompts/e7a_v2.jsonl"))
    summary = defaultdict(Counter)
    path = audit.RUN / "candidate_paths_offline.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as file:
        candidates = indexed([json.loads(line) for line in file])
    check(candidates.keys() == expected.keys(), "Coverage candidate IDs")
    for identifier, row in candidates.items():
        check(all(row[k] == expected[identifier][k] for k in audit.KEYS), f"Coverage metadata: {identifier}")
        if identifier in held:
            check(row["base"]["default_candidate_paths"] == frozen[identifier]["candidate_paths"], f"Formal paths: {identifier}")
        for version in ("base", "added"):
            value = row[version]
            for hops, (status, paths, genes) in [*value["stats"].items(), ("default", value["default"])]:
                for scope in (("10K", "1K") if identifier in held else ("10K",)):
                    for source in ("all", row["source"]):
                        c = summary[scope, source, version, hops]
                        c["questions"] += 1
                        c[status] += 1
                        if status == "nonzero_hop":
                            c["candidate_paths"] += paths
                            c["candidate_gene_entries"] += genes
    measured = set()
    with (audit.OUT / "coverage.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ("scope", "source", "version", "hops"))
            check(key not in measured, f"Duplicate coverage cell: {key}")
            measured.add(key)
            c = summary[key]
            check(all(int(v or 0) == c[k] for k, v in row.items()
                      if k not in ("scope", "source", "version", "hops", "coverage"))
                  and math.isclose(float(row["coverage"]), c["nonzero_hop"] / c["questions"]), f"Coverage: {key}")
    check(len(summary) == len(measured) == 80, "Coverage strata")
    graph = audit.OmniPathGraph(audit.KG / "omnipath_edges.tsv.gz")
    manifest = audit.jload(audit.OUT / "graph_manifest.json")
    check(sha(audit.KG / "omnipath_edges.tsv.gz") == manifest["graph_sha256"]
          and sha(audit.OUT / "target_evidence_manual.tsv") == manifest["manual_evidence_sha256"]
          and sha(audit.DC) == manifest["drugcentral_sha256"]
          and sha(audit.HGNC) == manifest["hgnc_sha256"], "Offline graph and evidence hashes")
    original = audit.OUT
    with tempfile.TemporaryDirectory() as directory:
        scratch = type(original)(directory)
        shutil.copyfile(original / "target_evidence_manual.tsv", scratch / "target_evidence_manual.tsv")
        try:
            audit.OUT = scratch
            resolved = audit.drug_overlay(audit.jload(audit.KG / "tahoe/drug_targets_omnipath.json"),
                                          audit.annotation(set(graph.node_to_id)))
        finally:
            audit.OUT = original
    check(resolved == audit.jload(original / "drug_targets_augmented.json"), "Rebuild drug overlay")
    check((len(resolved), sum(bool(nodes) for nodes in resolved.values())) == (122, 90), "Drug entry totals")
    with (audit.OUT / "missing_questions.csv").open(encoding="utf-8-sig") as file:
        missing = list(csv.DictReader(file))
    check({r["sample_id"] for r in missing} == {i for i in held if not frozen[i]["valid_path"]}
          and len(missing) == 416, "Individual missing-path review")
    print("Reproduced all 80 coverage aggregates from 10K saved candidates and rebuilt the 90-entry drug overlay.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Create the consolidated final 1K files")
    args = parser.parse_args()
    outputs = list(completed_inputs())
    if args.publish:
        for d in (FINAL / "prompts", FINAL / "predictions", FINAL_METRICS.parent):
            d.mkdir(parents=True, exist_ok=True)
    scores = []
    manifest = {}
    for arm, prompt, prediction, records in outputs:
        dest_prompt = FINAL / "prompts" / f"{arm}.jsonl"
        dest_pred = FINAL / "predictions" / f"{arm}.jsonl"
        if args.publish:
            shutil.copyfile(prompt, dest_prompt)
            with dest_pred.open("w", encoding="utf-8", newline="\n") as f:
                for row in records:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        check(sha(dest_prompt) == sha(prompt), f"Consolidated prompt: {arm}")
        check(read_rows(dest_pred) == records, f"Consolidated predictions: {arm}")
        manifest[arm] = {name: {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}
                         for name, path in (("frozen_prompt", prompt), ("raw_prediction", prediction),
                                            ("prompt", dest_prompt), ("prediction", dest_pred))}
        scores.extend(score_rows(arm, records))
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=scores[0])
    writer.writeheader()
    writer.writerows(scores)
    if args.publish:
        FINAL_METRICS.write_bytes(csv_buffer.getvalue().encode("utf-8-sig"))
        manifest_path = FINAL_METRICS.parent / "manifest.json"
        manifest_path.write_text(json.dumps(dict(arms=manifest, replaced_invalid=11,
            retry_file=RETRY.relative_to(ROOT).as_posix(), retry_sha256=sha(RETRY),
            metrics_sha256=sha(FINAL_METRICS)), indent=2) + "\n", encoding="utf-8")
    check(FINAL_METRICS.read_bytes() == csv_buffer.getvalue().encode("utf-8-sig"), "Consolidated metrics")
    print("Verified 10 frozen prompts and 10,000 effective predictions; reproduced 40 metric rows.")
    check_thresholds()
    check_coverage()


if __name__ == "__main__":
    main()
