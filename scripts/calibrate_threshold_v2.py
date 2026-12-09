"""Calibrate PertReason A.3.1 cutoffs from the frozen 9K complement."""
import csv
import hashlib
import pickle
from collections import Counter, defaultdict

import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

from build_cell_state_prompts import load_pre_expression
from prepare_overnight import ROOT, SOURCE, SUBSET, MANIFEST, read_rows, sha, write_json

OUT = ROOT / "results/threshold_v2_formal"
RUN = ROOT / "outputs/threshold_v2_formal_seed42"
PRE = ROOT / "data/raw/pre_perturbation_union.csv"
CONTEXT = ("source", "cell_context")
HGNC = ROOT / ".downloads/hgnc_complete_set.tsv"
PUBLIC_COMMIT = "076b94497871719ec3bf9ce717a57b8800a6d8a4"
DES = ("GPSAdb-2.0", "DES9525")
MODEL_PARAMS = dict(n_estimators=500, learning_rate=.05, random_state=42)


def context(row):
    return tuple(row[k] for k in CONTEXT)


def vector_digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def split_rows():
    # Selection reads IDs, never uses labels from held-out rows.
    import json
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    frozen_ids = (MANIFEST.parent / manifest["sample_ids_file"]).read_text(encoding="utf-8").splitlines()
    if sha(SUBSET) != manifest["subset_sha256"] or sha(SOURCE) != manifest["source_sha256"]:
        raise ValueError("Frozen split hashes differ")
    ids = set(frozen_ids)
    if len(ids) != len(frozen_ids) or len(ids) != 1000:
        raise ValueError("Expected 1000 unique holdout IDs")
    by_id = {}
    train = []
    seen = set()
    for row in read_rows(SOURCE):
        sid = row["sample_id"]
        if sid in seen:
            raise ValueError(f"Duplicated question ID: {sid}")
        seen.add(sid)
        if sid in ids:
            by_id[sid] = {k: v for k, v in row.items() if k != "ground_truth"}
        else:
            train.append(row)
    if len(train) != 9000 or ids != by_id.keys():
        raise ValueError("Unexpected 9K complement")
    # Reject semantic duplicates across splits even if IDs differ.
    def key(r):
        return tuple(" ".join(r[k].casefold().split()) for k in ("source", "cell_context", "perturbation", "effect_gene"))
    if {key(r) for r in train} & {key(r) for r in by_id.values()}:
        raise ValueError("Question identity overlap between training and holdout")
    return train, [by_id[sid] for sid in frozen_ids]


def cutoff_pair(unchanged, changed, pre):
    record = dict(low=None, high=None, signed_ks=None, active_range=None, high_ks=None, status=None)
    if not unchanged or not changed:
        return dict(record, status="missing_label_group")
    u, c = np.sort(unchanged), np.sort(changed)
    pts = np.union1d(u, c)
    # A common integer denominator preserves exact ties.
    delta = c.size * np.searchsorted(u, pts, side="right") - u.size * np.searchsorted(c, pts, side="right")
    i = int(delta.argmax())
    low = float(pts[i])
    record.update(low=low, signed_ks=float(delta[i] / (u.size * c.size)))
    active = np.sort(pre[pre > low])
    if active.size < 2 or active[-1] <= active[0]:
        return dict(record, status="degenerate_active_range")
    left, right = float(active[0]), float(active[-1])
    x, counts = np.unique(active, return_counts=True)
    z = (x - left) / (right - left)
    cdf = np.cumsum(counts) / active.size
    # The jump locations give the one-sided ECDF values needed for the KS supremum.
    diff = np.maximum(cdf - z, z - (cdf - counts / active.size))
    j = int(diff.argmax())
    high = float(x[j])   # Inverse of the rescaling, without additional rounding.
    record.update(high=high, active_range=[left, right], high_ks=float(diff[j]))
    valid = np.isfinite([low, high]).all() and high > low
    state = "invalid_order" if not valid else "no_signed_separation" if delta[i] == 0 else "fixed"
    return dict(record, status=state)


def verified_aliases(genes):
    """Match exact historical HGNC symbols to unique approved genes measured in the export."""
    panel = set(genes)
    candidates = defaultdict(set)
    with HGNC.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["status"] != "Approved":
                continue
            canonical = (row["symbol"], row["hgnc_id"])
            for field in ("alias_symbol", "prev_symbol"):
                for old in row[field].split("|"):
                    if old and old not in panel:
                        candidates[old].add(canonical)
    return {old:next(iter(values)) for old,values in candidates.items()
            if len(values)==1 and next(iter(values))[0] in panel}


def calibrate(train, test, genes, expression):
    idx = {g:i for i,g in enumerate(genes)}
    aliases = verified_aliases(genes)
    arr = {s: np.asarray(rows, dtype="<f8") for s, rows in expression.items()}
    if any(not np.isfinite(a).all() or (a < 0).any() for a in arr.values()):
        raise ValueError("Invalid export values; verify scale before continuing")
    hashes = {s:vector_digest(a) for s,a in arr.items()}
    grouped = defaultdict(list)
    held = Counter()
    for row in train:
        grouped[context(row)].append(row)
    for row in test:
        held[context(row)] += 1
    cohorts = {}
    model_samples = defaultdict(dict)
    for (source, cell), rows in sorted(grouped.items()):
        states = {r["state_id"] for r in rows}
        controls = {hashes[s]:arr[s] for s in sorted(states)}
        labels = Counter(r["ground_truth"] for r in rows)
        if not set(labels).issubset({"up", "down", "unchanged"}):
            raise ValueError("Unexpected label")
        observations = defaultdict(list)
        per_gene = defaultdict(set)
        measured_gene_label = defaultdict(set)
        profile_counts = Counter(hashes[r["state_id"]] for r in rows)
        missing = Counter()
        alias_uses = Counter()
        for r in rows:
            gene, label, state = r["effect_gene"], r["ground_truth"], r["state_id"]
            if gene in aliases:
                approved, hgnc_id = aliases[gene]
                alias_uses[gene,approved,hgnc_id] += 1
                gene = approved
            per_gene[gene].add(label)
            if gene not in idx:
                missing[label] += 1
                continue
            measured_gene_label[hashes[state], gene].add(label)
            observations[label == "unchanged"].append(arr[state][idx[gene]])
        result = dict(source=source, cell_context=cell, n_train=len(rows), n_test=held[source, cell],
                      n_training_states=len(states), label_counts=dict(labels), missing_expression_by_label=dict(missing),
                      changed_measured=len(observations[False]), unchanged_measured=len(observations[True]),
                      calibration_aliases=[dict(input=old,panel_symbol=approved,hgnc_id=hgnc_id,n=n)
                                           for (old,approved,hgnc_id),n in sorted(alias_uses.items())],
                      mixed_label_genes=sum(len(v)>1 for v in per_gene.values()),
                      measured_mixed_binary_gene_profiles=sum("unchanged" in v and len(v)>1 for v in measured_gene_label.values()),
                      train_items_by_expression_sha256=dict(profile_counts))
        if len(controls) != 1:
            result.update(status="multiple_control_profiles", low=None, high=None)
        else:
            digest, pre = next(iter(controls.items()))
            result.update(cutoff_pair(observations[True], observations[False], pre))
            result["expression_sha256"] = digest
            if result["status"] == "fixed" and min(result["changed_measured"],result["unchanged_measured"]) == 1:
                # A singleton group makes the signed cutoff uncheckable by leave-one-out.
                result["status"] = "single_measured_observation"
            if result["status"] == "fixed" and (source, cell) != DES:
                population = model_samples[source]
                if digest in population:
                    other = population[digest]
                    if (other[1], other[2]) != (result["low"], result["high"]):
                        # Keep distinct context calibrations, but a duplicated feature vector
                        # with different targets is ambiguous for learning on new contexts.
                        population[digest] = (None, None, None)
                else:
                    population[digest] = (np.percentile(pre, np.arange(101)), result["low"], result["high"])
        cohorts[source, cell] = result
    models = {cut: {} for cut in ("low","high")}
    fitted = {}
    for source, samples in model_samples.items():
        usable = [row for row in samples.values() if row[0] is not None]
        # The paper fitted from eight independent control contexts. The regressors remain
        # supplementary; we neither impute a failed seen-context calibration nor pool scales.
        if len(usable) >= 8:
            values = np.array([row[0] for row in usable])
            for j,cut in enumerate(models, 1):
                reg = GradientBoostingRegressor(**MODEL_PARAMS)
                models[cut][source] = reg.fit(values, [row[j] for row in usable])
        fitted[source] = dict(n_contexts=len(usable), ambiguous_feature_vectors=len(samples)-len(usable),
                              fitted=source in models["low"])
    decisions = []
    for row in test:
        k = context(row)
        digest = hashes[row["state_id"]]
        fitted_record = cohorts.get(k)
        if k == DES and fitted_record["status"] != "fixed":
            x = [np.percentile(arr[row["state_id"]], np.arange(101))]
            low, high = (float(models[cut][k[0]].predict(x)[0]) for cut in ("low","high"))
            comparable = [c for pair,c in cohorts.items() if pair[0]==k[0] and pair!=DES and c["status"]=="fixed"]
            bounds = {name: [min(c[name] for c in comparable),max(c[name] for c in comparable)] for name in ("low","high")}
            finite_ordered = bool(np.isfinite([low, high]).all() and x[0][0] <= low < high <= x[0][-1])
            in_training_support = bounds["low"][0] <= low <= bounds["low"][1] and bounds["high"][0] <= high <= bounds["high"][1]
            result = dict(low=low, high=high, status="regression_fallback" if finite_ordered and in_training_support else "invalid_prediction",
                          fallback_checks=dict(finite_ordered_within_control_range=finite_ordered,
                                               in_same_source_training_threshold_range=in_training_support,
                                               training_threshold_bounds=bounds, controls_used=len(comparable),
                                               excluded_context=DES[1],
                                               des_control_range=[float(x[0][0]),float(x[0][-1])],
                                               nearest_source_profile_rms=float(np.min([
                                                   np.sqrt(np.mean((feature-x[0])**2)) for feature,_,_ in model_samples[k[0]].values()
                                                   if feature is not None]))))
            origin = "regression_fallback"
        elif fitted_record is not None:
            result = {key:fitted_record[key] for key in ("status","low","high")}
            if digest != fitted_record.get("expression_sha256"):
                result["status"] = "seen_context_control_mismatch"
            origin = "seen_context_training_9k"
        elif k[0] in models["low"]:
            x = [np.percentile(arr[row["state_id"]], np.arange(101))]
            low,high = (float(models[cut][k[0]].predict(x)[0]) for cut in ("low","high"))
            result = dict(low=low, high=high, status="predicted" if np.isfinite([low,high]).all() and high>low else "invalid_prediction")
            origin = "unseen_context_source_regressors"
        else:
            result = dict(status="no_unseen_context_model", low=None, high=None)
            origin = "unseen_context"
        decisions.append(dict(sample_id=row["sample_id"], source=k[0], cell_context=k[1],
                              expression_sha256=digest, threshold_origin=origin, **result))
    return list(cohorts.values()), models, fitted, decisions


def main():
    train, test = split_rows()
    genes, expression = load_pre_expression(PRE)
    cohorts, models, fitted, decisions = calibrate(train, test, genes, expression)
    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    (OUT/"training_sample_ids.txt").write_text("".join(r["sample_id"]+"\n" for r in train),encoding="utf-8")
    for cutoff, per_source in models.items():
        if per_source:
            with (RUN/f"threshold_model_{cutoff}.pkl").open("wb") as f:
                pickle.dump(dict(models=per_source,params=MODEL_PARAMS,sklearn=sklearn.__version__), f)
    ids = OUT/"training_sample_ids.txt"
    write_json(OUT/"calibrated_thresholds.json", dict(
        scope=dict(training_n=len(train),test_n=len(test),sample_id_overlap=0,
                   semantic_key_overlap=0, training_sample_ids_sha256=sha(ids),
                   source_sha256=sha(SOURCE), test_sha256=sha(SUBSET), pre_sha256=sha(PRE)),
        official_commit=PUBLIC_COMMIT, hgnc_sha256=sha(HGNC), calibration_contexts=cohorts, regression=fitted, model_params=GradientBoostingRegressor(**MODEL_PARAMS).get_params(), sklearn_version=sklearn.__version__,
        features="percentiles 0 to 100 inclusive, linear; one original export control vector per eligible context",
        test_thresholds=decisions, status_counts=dict(Counter(r["status"] for r in decisions))))
    print("Contexts:",len(cohorts), "models:",fitted, "test:",Counter(r["status"] for r in decisions),flush=True)


if __name__ == "__main__":
    main()
