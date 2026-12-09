#!/usr/bin/env python3
"""Build Cell-State ablation prompts strictly from pre_perturbation_union.csv (ZERO post leakage).

Key design features:
1. Enforces pre-perturbation-only input (refuses any CSV with 'post' in its filename).
2. Groups outputs by `state_id` and places shared Global Cell State at the TOP of the prompt
   so vLLM / API prefix caching is maximized (~18x reuse per state_id).
3. Explicitly distinguishes `not measured in expression panel` from `0.000 (not expressed)`.
4. Supports both pure gene-name CellSentence and value/tier-annotated variants, with or without
   the Query-Anchored Basal State block (perturbation + effect_gene).

Built-in formats (--format):
  - e0_nopath                 : Original nopath prompt (baseline, no expression profile)
  - e1_anchor_only            : Query-anchored basal expression only (perturbation + effect_gene)
  - e2a_raw_cellsentence      : CellGemma-style raw Top-K expressed genes (+ optional anchor)
  - e2b_denoised_cellsentence : Denoised Top-K (removes MT/ribosomal/housekeeping) (+ optional anchor)
  - e3a_rankvalue_cellsentence: Geneformer-style (expr / pan-cell nonzero median) Top-K (+ optional anchor)
  - e3b_zscore_signature      : Cell-specific Z-score Top-K high & Bottom-M low (+ optional anchor)
"""

import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

HOUSEKEEPING_EXACT = {
    "MALAT1", "NEAT1", "ACTB", "ACTG1", "GAPDH", "B2M", "EEF1A1", "EEF2",
    "EEF1G", "TMSB4X", "TMSB10", "FTL", "FTH1", "TPT1", "UBB", "UBC",
    "UBA52", "FAU", "PPIA", "RACK1", "HSP90AA1", "HSP90AB1", "HSPA5",
    "HSPA8", "HSP90B1", "OAZ1", "ACTN1", "TALAM1",
}
HOUSEKEEPING_PREFIXES = ("MT-", "RPL", "RPS", "MRPL", "MRPS")


def is_housekeeping_or_mt_ribo(gene: str) -> bool:
    g = gene.upper()
    if g in HOUSEKEEPING_EXACT:
        return True
    return g.startswith(HOUSEKEEPING_PREFIXES)


def load_pre_expression(csv_path: Path) -> Tuple[List[str], Dict[str, List[float]]]:
    """Load pre_perturbation_union.csv -> (gene_names, {state_id: [float, ...]})."""
    if "post" in csv_path.name.lower():
        raise ValueError(
            f"Refusing to load {csv_path}: post-perturbation data must NEVER be used as model input!"
        )
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[0] != "cell_context" or header[-1] != "state_id":
            raise ValueError(f"Unexpected CSV header layout: first={header[0]}, last={header[-1]}")
        genes = header[1:-1]
        state_expr: Dict[str, List[float]] = {}
        for row in reader:
            sid = row[-1]
            vals = [float(v) for v in row[1:-1]]
            state_expr[sid] = vals
    return genes, state_expr


def compute_pan_cell_stats(
    genes: List[str], state_expr: Dict[str, List[float]]
) -> Tuple[List[float], List[float], List[float]]:
    """Compute per-gene mean, std, and nonzero median across available pre states.

    NOTE: On the standalone 10k benchmark exploration, this uses the 540 pre states.
    When scaling to 0.8B training/eval, these statistics MUST be computed ONLY on the
    training split and frozen before evaluating held-out cells.
    """
    n_states = len(state_expr)
    n_genes = len(genes)
    matrix = list(state_expr.values())

    means = [0.0] * n_genes
    stds = [1.0] * n_genes
    nz_medians = [1.0] * n_genes

    for j in range(n_genes):
        col = [row[j] for row in matrix]
        m = sum(col) / n_states
        var = sum((x - m) ** 2 for x in col) / max(n_states - 1, 1)
        means[j] = m
        stds[j] = math.sqrt(var) if var > 1e-12 else 0.0
        nz = sorted(x for x in col if x > 0.0)
        if nz:
            mid = len(nz) // 2
            nz_medians[j] = nz[mid] if len(nz) % 2 == 1 else 0.5 * (nz[mid - 1] + nz[mid])
        else:
            nz_medians[j] = 0.0

    return means, stds, nz_medians


def expression_tier(val: float, pct: float) -> str:
    if val <= 1e-6:
        return "silent"
    if pct < 35.0:
        return "low"
    if pct < 80.0:
        return "medium"
    return "high"


class StateProfiler:
    """Caches per-state expression summaries so 18+ queries per state share identical prefix."""

    def __init__(self, genes: List[str], state_expr: Dict[str, List[float]]):
        self.genes = genes
        self.gene_to_idx = {g: i for i, g in enumerate(genes)}
        self.state_expr = state_expr
        self.means, self.stds, self.nz_medians = compute_pan_cell_stats(genes, state_expr)
        self._sorted_vals_cache: Dict[str, List[float]] = {}
        self._global_block_cache: Dict[Tuple, str] = {}

    def _sorted_vals(self, sid: str) -> List[float]:
        if sid not in self._sorted_vals_cache:
            self._sorted_vals_cache[sid] = sorted(self.state_expr[sid])
        return self._sorted_vals_cache[sid]

    def gene_stats_str(self, sid: str, gene: str) -> str:
        idx = self.gene_to_idx.get(gene)
        if idx is None:
            return f"{gene}: not measured in expression panel"
        val = self.state_expr[sid][idx]
        svals = self._sorted_vals(sid)
        rank = bisect_left(svals, val)
        pct = 100.0 * rank / len(svals)
        tier = expression_tier(val, pct)
        sd = self.stds[idx]
        z = (val - self.means[idx]) / sd if sd > 1e-8 else 0.0
        return f"{gene}: {val:.3f} (within-cell p{pct:.0f}, {tier}, {z:+.2f}σ vs pan-cell)"

    def global_state_block(
        self,
        sid: str,
        cell_context: str,
        fmt: str,
        top_k: int,
        bottom_k: int,
        with_values: bool,
    ) -> str:
        cache_key = (sid, fmt, top_k, bottom_k, with_values)
        if cache_key in self._global_block_cache:
            return self._global_block_cache[cache_key]

        vals = self.state_expr[sid]
        block = ""

        if fmt in ("e0_nopath", "e1_anchor_only"):
            block = ""
        elif fmt == "e2a_raw_cellsentence":
            ranked = sorted(
                ((vals[i], i) for i in range(len(self.genes)) if vals[i] > 0.0),
                reverse=True,
            )[:top_k]
            if with_values:
                seq = ", ".join(f"{self.genes[i]}:{v:.2f}" for v, i in ranked)
                desc = f"Top {len(ranked)} highest-expressed genes (descending, gene:log_expr)"
            else:
                seq = " ".join(self.genes[i] for _, i in ranked)
                desc = f"Top {len(ranked)} highest-expressed genes ranked descending (CellSentence)"
            block = (
                f"## Baseline Cell State ({cell_context}, pre-perturbation)\n"
                f"{desc}:\n{seq}"
            )
        elif fmt == "e2b_denoised_cellsentence":
            ranked = sorted(
                (
                    (vals[i], i)
                    for i in range(len(self.genes))
                    if vals[i] > 0.0 and not is_housekeeping_or_mt_ribo(self.genes[i])
                ),
                reverse=True,
            )[:top_k]
            if with_values:
                seq = ", ".join(f"{self.genes[i]}:{v:.2f}" for v, i in ranked)
                desc = (
                    f"Top {len(ranked)} non-housekeeping expressed genes "
                    f"(excluding MT/ribosomal/housekeeping, gene:log_expr)"
                )
            else:
                seq = " ".join(self.genes[i] for _, i in ranked)
                desc = (
                    f"Top {len(ranked)} non-housekeeping expressed genes ranked descending "
                    f"(excluding MT/ribosomal/housekeeping)"
                )
            block = (
                f"## Baseline Cell State ({cell_context}, pre-perturbation)\n"
                f"{desc}:\n{seq}"
            )
        elif fmt == "e3a_rankvalue_cellsentence":
            # Geneformer-style rank-value: expr / pan-cell nonzero median (only expressed genes)
            scored = []
            for i in range(len(self.genes)):
                v = vals[i]
                med = self.nz_medians[i]
                if v > 0.0 and med > 0.1 and not is_housekeeping_or_mt_ribo(self.genes[i]):
                    scored.append((v / med, v, i))
            scored.sort(reverse=True)
            top = scored[:top_k]
            if with_values:
                seq = ", ".join(f"{self.genes[i]}:{v:.2f}({ratio:.1f}x)" for ratio, v, i in top)
            else:
                seq = " ".join(self.genes[i] for _, _, i in top)
            block = (
                f"## Baseline Cell State ({cell_context}, pre-perturbation)\n"
                f"Top {len(top)} cell-enriched genes ranked by expression relative to pan-cell median "
                f"(Geneformer-style rank-value):\n{seq}"
            )
        elif fmt == "e3b_zscore_signature":
            scored = []
            for i in range(len(self.genes)):
                sd = self.stds[i]
                # Skip ultra-sparse / constant genes so z-score reflects real biological variation
                if sd >= 0.25 and not is_housekeeping_or_mt_ribo(self.genes[i]):
                    z = (vals[i] - self.means[i]) / sd
                    scored.append((z, vals[i], i))
            scored.sort(reverse=True)
            highs = scored[:top_k]
            lows = list(reversed(scored[-bottom_k:])) if bottom_k > 0 else []
            if with_values:
                hi_str = ", ".join(f"{self.genes[i]}:{v:.2f}({z:+.1f}σ)" for z, v, i in highs)
                lo_str = ", ".join(f"{self.genes[i]}:{v:.2f}({z:+.1f}σ)" for z, v, i in lows)
            else:
                hi_str = " ".join(self.genes[i] for _, _, i in highs)
                lo_str = " ".join(self.genes[i] for _, _, i in lows)
            lines = [
                f"## Baseline Cell State ({cell_context}, pre-perturbation)",
                f"Top {len(highs)} cell-specifically HIGH genes (highest z-score vs pan-cell):\n{hi_str}",
            ]
            if lows:
                lines.append(
                    f"Top {len(lows)} cell-specifically LOW/SILENT genes (lowest z-score vs pan-cell):\n{lo_str}"
                )
            block = "\n\n".join(lines)
        else:
            raise ValueError(f"Unknown format: {fmt}")

        self._global_block_cache[cache_key] = block
        return block

    def anchor_block(self, row: dict) -> str:
        sid = row["state_id"]
        lines = ["## Query-Anchored Pre-Perturbation Basal Expression"]
        pert = row["perturbation"]
        if pert in self.gene_to_idx:
            lines.append(f"- Perturbed / Stimulus Gene — {self.gene_stats_str(sid, pert)}")
        else:
            lines.append(
                f"- Perturbation ({row['modality']} / {row['intervention_type']}): "
                f"{pert} (non-gene or not in expression panel)"
            )
        lines.append(f"- Target Effect Gene — {self.gene_stats_str(sid, row['effect_gene'])}")
        return "\n".join(lines)


def assemble_prompt(
    row: dict,
    global_block: str,
    anchor_block: str,
    prefix_cache_first: bool = True,
) -> str:
    """Assemble final prompt.

    When `prefix_cache_first=True` (recommended), the shared `global_block` is placed at the
    very top of the prompt so all ~18 questions sharing the same `state_id` share an identical
    token prefix (maximizing vLLM / API KV-cache hits).
    """
    base_prompt = row["prompt"].strip()
    if not global_block and not anchor_block:
        return base_prompt

    # Insert anchor_block right before "## Question"
    if anchor_block:
        marker = "## Question"
        if marker in base_prompt:
            base_with_anchor = base_prompt.replace(marker, f"{anchor_block}\n\n{marker}", 1)
        else:
            base_with_anchor = f"{base_prompt}\n\n{anchor_block}"
    else:
        base_with_anchor = base_prompt

    if not global_block:
        return base_with_anchor

    if prefix_cache_first:
        return f"{global_block}\n\n---\n\n{base_with_anchor}"

    marker = "## Question"
    if marker in base_with_anchor:
        return base_with_anchor.replace(marker, f"{global_block}\n\n{marker}", 1)
    return f"{base_with_anchor}\n\n{global_block}"


def approx_tokens(text: str) -> int:
    # Rough proxy for mixed English + gene-symbol BPE (~3.5 chars/token)
    return max(1, int(round(len(text) / 3.5)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/dev_balanced_1512_seed42.jsonl"))
    parser.add_argument("--pre_csv", type=Path, default=Path("data/pre_perturbation_union.csv"))
    parser.add_argument(
        "--format",
        required=True,
        choices=[
            "e0_nopath",
            "e1_anchor_only",
            "e2a_raw_cellsentence",
            "e2b_denoised_cellsentence",
            "e3a_rankvalue_cellsentence",
            "e3b_zscore_signature",
        ],
    )
    parser.add_argument("--top_k", type=int, default=300, help="Top-K genes for cell sentence / high z-score")
    parser.add_argument("--bottom_k", type=int, default=50, help="Bottom-K genes for z-score signature")
    parser.add_argument("--with_values", action="store_true", help="Include numeric expression values")
    parser.add_argument(
        "--no_anchor",
        action="store_true",
        help="Omit Query-Anchored Basal State block (for e2/e3 pure ablation)",
    )
    parser.add_argument(
        "--no_prefix_first",
        action="store_true",
        help="Place global cell state before ## Question instead of top of prompt",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--preview", type=int, default=1, help="Print first N generated prompts")
    args = parser.parse_args()

    rows = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    # Group strictly by state_id (deterministic) to maximize prefix KV-cache reuse
    rows.sort(key=lambda r: (r["state_id"], r["sample_id"]))

    genes, state_expr = load_pre_expression(args.pre_csv)
    profiler = StateProfiler(genes, state_expr)

    use_anchor = (args.format != "e0_nopath") and (not args.no_anchor)
    if args.format == "e1_anchor_only":
        use_anchor = True

    args.output.parent.mkdir(parents=True, exist_ok=True)
    char_lens = []
    est_tok_lens = []

    with args.output.open("w", encoding="utf-8") as out_f:
        for idx, r in enumerate(rows):
            sid = r["state_id"]
            if sid not in state_expr:
                raise KeyError(f"state_id {sid} not found in {args.pre_csv}")
            gblock = profiler.global_state_block(
                sid=sid,
                cell_context=r["cell_context"],
                fmt=args.format,
                top_k=args.top_k,
                bottom_k=args.bottom_k,
                with_values=args.with_values,
            )
            ablock = profiler.anchor_block(r) if use_anchor else ""
            final_prompt = assemble_prompt(
                row=r,
                global_block=gblock,
                anchor_block=ablock,
                prefix_cache_first=not args.no_prefix_first,
            )
            char_lens.append(len(final_prompt))
            est_tok_lens.append(approx_tokens(final_prompt))

            out_rec = {
                "sample_id": r["sample_id"],
                "state_id": sid,
                "source": r["source"],
                "modality": r["modality"],
                "intervention_type": r["intervention_type"],
                "cell_context": r["cell_context"],
                "perturbation": r["perturbation"],
                "effect_gene": r["effect_gene"],
                "ground_truth": r["ground_truth"],
                "prompt": final_prompt,
                "format_meta": {
                    "format": args.format,
                    "top_k": args.top_k,
                    "bottom_k": args.bottom_k,
                    "with_values": args.with_values,
                    "use_anchor": use_anchor,
                    "prefix_cache_first": not args.no_prefix_first,
                },
            }
            out_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

            if idx < args.preview:
                print(f"\n--- PREVIEW [{idx}] {r['sample_id']} (gt={r['ground_truth']}) ---")
                print(final_prompt[:1800] + ("\n...[truncated preview]..." if len(final_prompt) > 1800 else ""))

    avg_c = sum(char_lens) / len(char_lens)
    avg_t = sum(est_tok_lens) / len(est_tok_lens)
    print(
        f"\nBuilt {len(rows)} prompts -> {args.output}\n"
        f"Format={args.format} (top_k={args.top_k}, bottom_k={args.bottom_k}, "
        f"with_values={args.with_values}, anchor={use_anchor})\n"
        f"Prompt length: avg={avg_c:.0f} chars (~{avg_t:.0f} est. tokens), "
        f"min={min(char_lens)} chars, max={max(char_lens)} chars"
    )


if __name__ == "__main__":
    main()
