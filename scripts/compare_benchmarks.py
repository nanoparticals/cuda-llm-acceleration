#!/usr/bin/env python3
"""Compare compatible latency samples; no significance or correctness certification."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

CONTEXT_FIELDS = ("hardware", "software", "workload", "precision", "timing_scope", "cache_policy", "sampling_policy")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def load(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        data = json.load(stream, object_pairs_hook=unique_object, parse_constant=reject_constant)
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError(f"{path}: schema_version must be integer 1")
    if not isinstance(data.get("label"), str) or not data["label"].strip():
        raise ValueError(f"{path}: label must be a nonempty string")
    context = data.get("context")
    if not isinstance(context, dict):
        raise ValueError(f"{path}: context must be an object")
    for field in CONTEXT_FIELDS:
        if not isinstance(context.get(field), str) or not context[field].strip():
            raise ValueError(f"{path}: context.{field} must be a nonempty string")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path}: cases must be a nonempty array")
    indexed = {}
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"].strip():
            raise ValueError(f"{path}: each case requires a nonempty id")
        identity = case["id"]
        if identity in indexed:
            raise ValueError(f"{path}: duplicate case id {identity}")
        if not isinstance(case.get("contract"), dict) or not case["contract"]:
            raise ValueError(f"{identity}: nonempty contract is required")
        correctness = case.get("correctness")
        if not isinstance(correctness, dict) or correctness.get("status") != "pass":
            raise ValueError(f"{identity}: correctness must be explicitly pass; refusing speedup report")
        if not isinstance(correctness.get("evidence"), str) or not correctness["evidence"].strip():
            raise ValueError(f"{identity}: correctness evidence reference is required")
        samples = case.get("samples_ms")
        if not isinstance(samples, list) or len(samples) < 2:
            raise ValueError(f"{identity}: need at least two latency samples in milliseconds")
        for sample in samples:
            if type(sample) not in (int, float) or not math.isfinite(sample) or sample <= 0:
                raise ValueError(f"{identity}: latency samples must be finite positive numbers")
        indexed[identity] = case
    return data, indexed


def quantile(values, probability):
    ordered = sorted(values)
    position = (len(ordered)-1) * probability
    left = math.floor(position)
    right = math.ceil(position)
    return ordered[left] + (ordered[right]-ordered[left]) * (position-left)


def summary(samples):
    median = statistics.median(samples)
    iqr = quantile(samples, 0.75) - quantile(samples, 0.25)
    return {"n": len(samples), "median_ms": median, "iqr_ms": iqr, "iqr_over_median": iqr/median}


def canonical(value):
    # JSON equality retains distinctions such as boolean versus number.
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def compare(baseline_path, candidate_path):
    baseline, base_cases = load(baseline_path)
    candidate, candidate_cases = load(candidate_path)
    if canonical(baseline["context"]) != canonical(candidate["context"]):
        differing = sorted(k for k in baseline["context"].keys() | candidate["context"].keys()
                           if canonical(baseline["context"].get(k)) != canonical(candidate["context"].get(k)))
        raise ValueError(f"Incompatible context: {differing}; use a separately documented experiment for changed conditions")
    if base_cases.keys() != candidate_cases.keys():
        raise ValueError("Case sets differ; refusing to hide missing/regressed cases")
    rows = []
    for identity, base in base_cases.items():
        cand = candidate_cases[identity]
        if canonical(base["contract"]) != canonical(cand["contract"]):
            raise ValueError(f"{identity}: incompatible case contract")
        b, c = summary(base["samples_ms"]), summary(cand["samples_ms"])
        warnings = []
        if min(b["n"], c["n"]) < 20:
            warnings.append("Few samples: do not infer tail latency or statistical confidence")
        if max(b["iqr_over_median"], c["iqr_over_median"]) > 0.1:
            warnings.append("High relative IQR: investigate noise or workload variation")
        rows.append({"id": identity, "baseline": b, "candidate": c,
                     "median_speedup": b["median_ms"]/c["median_ms"],
                     "median_latency_change_percent": 100*(c["median_ms"]/b["median_ms"]-1),
                     "correctness_evidence": {"baseline": base["correctness"]["evidence"],
                                              "candidate": cand["correctness"]["evidence"]},
                     "warnings": warnings})
    return {"baseline": baseline["label"], "candidate": candidate["label"],
            "context": baseline["context"], "cases": rows,
            "limitations": ["Descriptive latency statistics only; no significance test or performance pass gate.",
                            "Correctness evidence references were not independently verified.",
                            "No cross-case speedup aggregation; measure end-to-end or weight actual elapsed work."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--output")
    args = parser.parse_args()
    try:
        result = compare(args.baseline, args.candidate)
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            Path(args.output).write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
