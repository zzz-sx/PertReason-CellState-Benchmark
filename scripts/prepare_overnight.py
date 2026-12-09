"""Freeze the seed-42 1K and build all ten prompts with one graph search per query."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random

import yaml

from build_cell_state_prompts import StateProfiler, assemble_prompt, is_housekeeping_or_mt_ribo
from build_mapped_omnipath_prompts import HEADER, graph_block
from compare_path_coverage import ROOT, WORKER, compute_state, init_worker, read_rows, status_for


RUN = ROOT / "archive/2026-12-08-stage/history/outputs/overnight_seed42"
SUBSET = ROOT / "data/subsets/overnight_1k_seed42.jsonl"
SOURCE = ROOT / "data/raw/nopath_test_10k.jsonl"
MANIFEST = ROOT / "data/manifests/overnight_1k_seed42.json"
LABELS = ("up", "down", "unchanged")
SOURCES = ("GPSAdb-2.0", "Parse-10M-PBMC", "Tahoe-100M")
PLAIN = ("e0", "e1", "e2a", "e2a_plus", "e2b", "e3a", "e3b")
ARMS = (*PLAIN, "e7a", "e7b", "pertreason")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def freeze_data():
    buckets = defaultdict(list)
    full = read_rows(SOURCE)
    if len(full) != len({r["sample_id"] for r in full}) or len(full) != 10000:
        raise ValueError("Expected the original 10,000 unique questions")
    for r in full:
        buckets[r["source"], r["ground_truth"]].append(r)
    rng = random.Random(42)
    selected = []
    for source in SOURCES:
        for label in LABELS:
            count = 112 if (source, label) == ("Tahoe-100M", "up") else 111
            selected.extend(rng.sample(sorted(buckets[source, label], key=lambda r: r["sample_id"]), count))
    selected.sort(key=lambda r: (r["state_id"], r["sample_id"]))
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected)
    blob = text.encode("utf-8")
    if SUBSET.exists() and SUBSET.read_bytes() != blob:
        raise ValueError("Existing frozen subset differs from the requested deterministic draw")
    SUBSET.write_bytes(blob)
    info = dict(seed=42, method="random.Random.sample without replacement; sorted IDs within stratum; "
                "sources GPSAdb, Parse, Tahoe; label order up/down/unchanged",
                source=SOURCE.relative_to(ROOT).as_posix(), source_sha256=sha(SOURCE),
                subset=SUBSET.relative_to(ROOT).as_posix(), subset_sha256=sha(SUBSET), count=len(selected),
                source_label={f"{s} | {l}":sum(r["source"]==s and r["ground_truth"]==l for r in selected)
                              for s in SOURCES for l in LABELS},
                state_id_counts=dict(Counter(r["state_id"] for r in selected)),
                sample_ids_file=MANIFEST.with_name("overnight_1k_seed42.sample_ids.txt").name)
    write_json(MANIFEST, info)
    MANIFEST.with_name(info["sample_ids_file"]).write_bytes(
        "".join(r["sample_id"]+"\n" for r in selected).encode("utf-8"))
    return selected, info


def positive_quantile(values, q):
    if not values:
        return 0.0
    pos = (len(values)-1)*q
    lo = int(pos)
    hi = min(lo+1, len(values)-1)
    return float(values[lo] + (pos-lo)*(values[hi]-values[lo]))


def tier_block(profile, state, genes, cutoffs):
    lo, hi = cutoffs
    vals = profile.state_expr[state]
    idx = profile.gene_to_idx
    ordered = sorted(genes, key=lambda g: (-vals[idx[g]], g) if g in idx else (float("inf"), g))
    lines = [HEADER]
    for gene in ordered:
        if gene not in idx:
            tier = "not measured"
        elif vals[idx[gene]] <= lo:
            tier = "low"
        elif vals[idx[gene]] >= hi:
            tier = "high"
        else:
            tier = "medium"
        lines.append(f"- {gene}: {tier}")
    return "\n".join(lines)


def candidates(rows):
    states = defaultdict(list)
    for r in rows:
        states[r["state_id"]].append(r)
    jobs = []
    for sid, rs in states.items():
        conditions = {(r["source"], r["modality"], r["perturbation"]) for r in rs}
        if len(conditions) != 1:
            raise ValueError(f"State mismatch: {sid}")
        source, modality, perturbation = conditions.pop()
        jobs.append((sid, source, modality, perturbation, [(r["sample_id"], r["effect_gene"]) for r in rs], ("curated",)))
    by_id = {}
    with ProcessPoolExecutor(max_workers=5, initializer=init_worker) as pool:
        for found in pool.map(compute_state, jobs):
            by_id.update(found)
    return by_id


def main():
    if (RUN / "prompt_bundle.json").exists():
        raise SystemExit("Frozen prompt bundle already exists; reuse it for inference.")
    rows, subset = freeze_data()
    print(f"Frozen {len(rows)} queries / {len(subset['state_id_counts'])} states", flush=True)
    by_id = candidates(rows)
    init_worker()
    graph = WORKER["graph"]
    profile = StateProfiler(WORKER["genes"], WORKER["expression"])
    if len(profile.state_expr) != 540:
        raise ValueError("Reference statistics require all 540 pre states")
    cuts = {}
    records = {arm: [] for arm in ARMS}
    path_counts = Counter()
    for original in rows:
        # The original renderer receives biological inputs only. Labels remain in the subset.
        row = {k: v for k, v in original.items() if k != "ground_truth"}
        sample_id, sid = row["sample_id"], row["state_id"]
        anchor = profile.anchor_block(row)
        blocks = {arm: "" for arm in PLAIN}
        settings = {
            "e2a": ("e2a_raw_cellsentence", 300, 50),
            "e2b": ("e2b_denoised_cellsentence", 300, 50),
            "e3a": ("e3a_rankvalue_cellsentence", 300, 50),
            "e3b": ("e3b_zscore_signature", 100, 50),
        }
        for arm, (fmt, top, bottom) in settings.items():
            blocks[arm] = profile.global_state_block(sid, row["cell_context"], fmt, top, bottom, False)
        blocks["e2a_plus"] = blocks["e2a"]
        assert len(blocks["e2a"].splitlines()[-1].split()) == 300
        denoised = blocks["e2b"].splitlines()[-1].split()
        assert len(denoised)==300 and not any(map(is_housekeeping_or_mt_ribo, denoised))
        signatures = blocks["e3b"].split("\n\n")[1:]
        assert [len(block.splitlines()[-1].split()) for block in signatures] == [100, 50]
        plain = {arm: assemble_prompt(row, blocks[arm], "" if arm in {"e0","e2a"} else anchor) for arm in PLAIN}
        assert plain["e2a_plus"] == plain["e2a"].replace("## Question", anchor+"\n\n## Question", 1)
        found = by_id[sample_id]["curated"]
        status = status_for(*found)
        path_counts[row["source"], status] += 1
        valid = status == "nonzero_hop"
        keys = {"retrieval_status": status, "valid_path": valid, "candidate_genes": [],
                "num_path_genes":0, "num_path_edges":0, "num_paths":0}
        graph_prompts = dict.fromkeys(ARMS[-3:], plain["e1"])
        if valid:
            a, genes, edges = graph_block(row, found, profile, graph, False)
            b, genes_b, edges_b = graph_block(row, found, profile, graph, True)
            assert genes == genes_b and edges == edges_b and b.startswith(a+"\n\n")
            if sid not in cuts:
                v = sorted(x for x in profile.state_expr[sid] if x > 0)
                cuts[sid] = (positive_quantile(v, .25), positive_quantile(v, .75))
            tiers = tier_block(profile, sid, genes, cuts[sid])
            graph_prompts = {k: assemble_prompt(row, "", block)
                             for k, block in zip(ARMS[-3:], (a,b,tiers))}
            keys.update(candidate_genes=genes, num_paths=len(found[2]), num_path_genes=len(genes), num_path_edges=len(edges),
                        tier_q25=cuts[sid][0], tier_q75=cuts[sid][1])
        for arm, prompt in {**plain, **graph_prompts}.items():
            assert prompt.split("## Question",1)[1] == row["prompt"].strip().split("## Question",1)[1]
            records[arm].append(dict(sample_id=sample_id, prompt=prompt, **(keys if arm in graph_prompts else {})))
    dest = RUN / "prompts"
    dest.mkdir(parents=True, exist_ok=True)
    prompt_hash = {}
    for arm, items in records.items():
        assert [r["sample_id"] for r in items] == [r["sample_id"] for r in rows]
        p = dest / f"{arm}.jsonl"
        p.write_bytes("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in items).encode("utf-8"))
        prompt_hash[arm]=sha(p)
    smoke = []
    for src,wants_path in zip(SOURCES,(True,True,False)):
        i = next(i for i,r in enumerate(rows) if r["source"]==src and records["e7a"][i]["valid_path"]==wants_path)
        smoke.append(rows[i]["sample_id"])
    data = yaml.safe_load((ROOT/"configs/dataset.yaml").read_text(encoding="utf-8"))
    files = [data["pre"], data["graph"], *data["graph_mappings"]["curated"].values(),
             "scripts/prepare_overnight.py", "scripts/build_cell_state_prompts.py", "scripts/compare_path_coverage.py",
             "scripts/build_mapped_omnipath_prompts.py", "scripts/build_omnipath_cell_state.py"]
    write_json(RUN/"prompt_bundle.json", dict(arms=ARMS, prompts=prompt_hash, subset_sha256=subset["subset_sha256"],
        pilot_sample_ids=smoke, path_counts={f"{s} | {k}":n for (s,k),n in sorted(path_counts.items())},
        upstream_sha256={f:sha(ROOT/f) for f in files}, settings=settings, mapping="curated / Parse ligand A",
        fallback="byte-identical E1 for missing or zero-hop", tier_rule="positive linear Q25/Q75; <=Q25 low, >=Q75 high, low precedence",
        reference_states=540, sample_count=len(rows)))
    print(f"Built {len(records)*len(rows)} prompts. Valid paths {sum(n for (s,k),n in path_counts.items() if k=='nonzero_hop')}.", flush=True)


if __name__=="__main__":
    main()
