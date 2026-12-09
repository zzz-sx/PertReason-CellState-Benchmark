#!/usr/bin/env python3
"""Standardized evaluator for Cell-State ablation experiments on PertReason 10k / fast dev subset.

Metrics reported (no sample dropping on parse failure; all invalid outputs remain in denominator):
- Accuracy
- Balanced Accuracy (macro-average of up / unchanged / down recall)
- Macro-F1
- Per-class Precision / Recall / F1 and predicted distribution
- Confusion matrix
- Per-source breakdown (Tahoe-100M / GPSAdb-2.0 / Parse-10M-PBMC)
- Parse failure rate, truncation rate, and average prompt/completion token stats (if logged)
- Optional paired comparison against a baseline prediction file (McNemar-style flip counts)
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

LABELS = ("up", "unchanged", "down")
ANSWER_TAG_RE = re.compile(r"<answer>\s*(up|down|unchanged)\s*</answer>", re.IGNORECASE)


def parse_prediction(text: Optional[str], allow_json: bool = True) -> Tuple[Optional[str], str]:
    """Strictly parse final label from <answer>...</answer> (or explicit JSON prediction field).

    Does NOT search free-form reasoning text for label keywords.
    """
    if not text or not isinstance(text, str):
        return None, "empty"

    matches = ANSWER_TAG_RE.findall(text)
    if matches:
        return matches[-1].strip().lower(), "xml_answer"

    if allow_json:
        # Try parsing strict JSON object (optionally fenced in ```json ... ```)
        cleaned = text.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
        candidates = [fenced.group(1)] if fenced else [cleaned]
        for cand in candidates:
            try:
                obj = json.loads(cand)
                if isinstance(obj, dict):
                    val = obj.get("prediction", obj.get("answer"))
                    if isinstance(val, str) and val.strip().lower() in LABELS:
                        return val.strip().lower(), "json_field"
            except json.JSONDecodeError:
                pass

    return None, "parse_failed"


def compute_metrics(records: List[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}

    correct = 0
    invalid = 0
    truncated = 0
    api_error = 0
    cm = {g: {p: 0 for p in (*LABELS, "invalid")} for g in LABELS}
    pred_dist = Counter()
    gt_dist = Counter()

    prompt_tokens = []
    completion_tokens = []

    for r in records:
        gt = r["ground_truth"]
        pred = r["parsed_prediction"]
        gt_dist[gt] += 1
        if r.get("error"):
            api_error += 1
        if r.get("finish_reason") == "length":
            truncated += 1
        if pred not in LABELS:
            invalid += 1
            cm[gt]["invalid"] += 1
            pred_dist["invalid"] += 1
        else:
            cm[gt][pred] += 1
            pred_dist[pred] += 1
            if pred == gt:
                correct += 1

        usage = r.get("usage") or {}
        if isinstance(usage.get("prompt_tokens"), (int, float)):
            prompt_tokens.append(usage["prompt_tokens"])
        if isinstance(usage.get("completion_tokens"), (int, float)):
            completion_tokens.append(usage["completion_tokens"])

    per_class = {}
    recalls = []
    f1s = []
    for lbl in LABELS:
        tp = cm[lbl][lbl]
        fn = gt_dist[lbl] - tp
        fp = sum(cm[g][lbl] for g in LABELS if g != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "support": gt_dist[lbl],
            "predicted": pred_dist[lbl],
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
        if gt_dist[lbl] > 0:
            recalls.append(rec)
            f1s.append(f1)

    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "invalid_count": invalid,
        "invalid_rate": invalid / n,
        "truncated_count": truncated,
        "truncated_rate": truncated / n,
        "api_error_count": api_error,
        "avg_prompt_tokens": (sum(prompt_tokens) / len(prompt_tokens)) if prompt_tokens else None,
        "avg_completion_tokens": (sum(completion_tokens) / len(completion_tokens)) if completion_tokens else None,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def load_predictions(path: Path, allow_json: bool) -> Dict[str, dict]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sid = r["sample_id"]
            if sid in out:
                raise ValueError(f"Duplicate sample_id in {path}: {sid}")
            gt = r["ground_truth"].strip().lower()
            if gt not in LABELS:
                raise ValueError(f"Invalid ground_truth {gt} for {sid}")
            raw_text = r.get("response_text", r.get("prediction_raw", r.get("output_text", "")))
            pred, parse_mode = parse_prediction(raw_text, allow_json=allow_json)
            r["ground_truth"] = gt
            r["parsed_prediction"] = pred
            r["parse_mode"] = parse_mode
            out[sid] = r
    return out


def paired_compare(cur: Dict[str, dict], base: Dict[str, dict]) -> dict:
    shared_ids = sorted(set(cur.keys()) & set(base.keys()))
    if not shared_ids:
        return {"shared": 0}
    both_correct = 0
    both_wrong = 0
    wrong_to_right = 0
    right_to_wrong = 0
    label_changed = 0
    by_gt_net = Counter()

    for sid in shared_ids:
        a = base[sid]
        b = cur[sid]
        gt = b["ground_truth"]
        a_ok = a["parsed_prediction"] == gt
        b_ok = b["parsed_prediction"] == gt
        if a["parsed_prediction"] != b["parsed_prediction"]:
            label_changed += 1
        if a_ok and b_ok:
            both_correct += 1
        elif (not a_ok) and (not b_ok):
            both_wrong += 1
        elif (not a_ok) and b_ok:
            wrong_to_right += 1
            by_gt_net[gt] += 1
        else:
            right_to_wrong += 1
            by_gt_net[gt] -= 1

    discordant = wrong_to_right + right_to_wrong
    # Continuity-corrected McNemar chi2
    mcnemar_chi2 = (
        ((abs(wrong_to_right - right_to_wrong) - 1) ** 2) / discordant if discordant > 0 else 0.0
    )
    # Two-sided normal approx p-value via erfc(sqrt(chi2/2))
    p_approx = math.erfc(math.sqrt(mcnemar_chi2 / 2.0)) if discordant > 0 else 1.0

    return {
        "shared": len(shared_ids),
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "wrong_to_right": wrong_to_right,
        "right_to_wrong": right_to_wrong,
        "net_gain_samples": wrong_to_right - right_to_wrong,
        "net_gain_pp": 100.0 * (wrong_to_right - right_to_wrong) / len(shared_ids),
        "label_changed": label_changed,
        "net_gain_by_ground_truth": dict(by_gt_net),
        "mcnemar_chi2": mcnemar_chi2,
        "mcnemar_p_approx": p_approx,
    }


def fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def print_summary(report: dict) -> None:
    ov = report["overall"]
    print("=" * 72)
    print(f"File: {report['predictions_file']}  (N={ov['n']})")
    print(
        f"Accuracy: {fmt_pct(ov['accuracy'])} ({ov['correct']}/{ov['n']}) | "
        f"Balanced Acc: {fmt_pct(ov['balanced_accuracy'])} | "
        f"Macro-F1: {fmt_pct(ov['macro_f1'])}"
    )
    print(
        f"Invalid: {ov['invalid_count']} ({fmt_pct(ov['invalid_rate'])}) | "
        f"Truncated: {ov['truncated_count']} ({fmt_pct(ov['truncated_rate'])}) | "
        f"API Errors: {ov['api_error_count']}"
    )
    if ov["avg_prompt_tokens"] is not None:
        print(
            f"Avg tokens -> prompt: {ov['avg_prompt_tokens']:.1f}, "
            f"completion: {ov['avg_completion_tokens']:.1f}"
        )
    print("\nPer-class metrics:")
    for lbl in LABELS:
        c = ov["per_class"][lbl]
        print(
            f"  {lbl:10s}: Recall={fmt_pct(c['recall']):>7s}  "
            f"Prec={fmt_pct(c['precision']):>7s}  F1={fmt_pct(c['f1']):>7s}  "
            f"(pred={c['predicted']}, gt={c['support']})"
        )
    print("\nPer-source breakdown:")
    for src, m in report["by_source"].items():
        r_up = m["per_class"]["up"]["recall"]
        r_un = m["per_class"]["unchanged"]["recall"]
        r_dn = m["per_class"]["down"]["recall"]
        print(
            f"  {src:16s} (N={m['n']:4d}): Acc={fmt_pct(m['accuracy']):>7s}  "
            f"BA={fmt_pct(m['balanced_accuracy']):>7s}  F1={fmt_pct(m['macro_f1']):>7s}  "
            f"[up={fmt_pct(r_up)}, unch={fmt_pct(r_un)}, down={fmt_pct(r_dn)}]"
        )
    if "paired_vs_baseline" in report:
        pc = report["paired_vs_baseline"]
        print("\nPaired comparison vs baseline:")
        print(
            f"  Shared={pc['shared']} | W->R={pc['wrong_to_right']} | R->W={pc['right_to_wrong']} | "
            f"Net={pc['net_gain_samples']:+d} ({pc['net_gain_pp']:+.2f} pp) | "
            f"McNemar p≈{pc['mcnemar_p_approx']:.4g}"
        )
        print(f"  Net gain by GT class: {pc['net_gain_by_ground_truth']}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Predictions JSONL")
    parser.add_argument("--baseline", type=Path, default=None, help="Optional baseline JSONL for paired diff")
    parser.add_argument("--output_json", type=Path, default=None, help="Optional path to save report JSON")
    parser.add_argument("--strict_xml_only", action="store_true", help="Disable JSON fallback parsing")
    args = parser.parse_args()

    allow_json = not args.strict_xml_only
    preds = load_predictions(args.predictions, allow_json=allow_json)
    records = list(preds.values())

    by_source = defaultdict(list)
    for r in records:
        by_source[r.get("source", "UNKNOWN")].append(r)

    report = {
        "predictions_file": str(args.predictions),
        "strict_xml_only": args.strict_xml_only,
        "overall": compute_metrics(records),
        "by_source": {src: compute_metrics(by_source[src]) for src in sorted(by_source.keys())},
    }

    if args.baseline:
        base_preds = load_predictions(args.baseline, allow_json=allow_json)
        report["baseline_file"] = str(args.baseline)
        report["paired_vs_baseline"] = paired_compare(preds, base_preds)

    print_summary(report)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved report JSON to {args.output_json}")


if __name__ == "__main__":
    main()
