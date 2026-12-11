"""Compute fixed-denominator preference and verifiable-defect metrics."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean, stdev

from evaluate import benchmark, config, jsonl, preference_from_delta, request_groups
from protocols import MATCHED


def index_predictions(paths, requested_repeats):
    rows = {}
    settings = config()["protocols"]
    identities = defaultdict(set)
    expected_repeats = {}
    for path in paths:
        for row in jsonl(path):
            protocol = row["protocol"]
            if protocol not in settings:
                raise ValueError(f"Unknown protocol: {protocol}")
            schema = row.get("schema")
            identities[protocol].add((row.get("model"), schema))
            key = (protocol, row["sample_id"], row["repeat"], row["order"])
            if key in rows:
                raise ValueError(f"Duplicate prediction: {key}")
            repeats = requested_repeats or (1 if schema == "v3" else settings[protocol]["repeats"])
            if type(row["repeat"]) is not int or not 0 <= row["repeat"] < repeats:
                raise ValueError(f"Unexpected repeat index: {key}")
            expected_repeats[protocol] = repeats
            rows[key] = row
    if not rows:
        raise ValueError("No predictions were supplied")
    if any(len(v) > 1 for v in identities.values()):
        raise ValueError("Use a separate analysis for each model and schema within a protocol.")
    return rows, expected_repeats


def expected_predictions(rows, protocol, repeats, cases, order=None):
    """Use the released population as the denominator, even if output is missing."""
    for sample in cases:
        sample_id = sample["sample_id"]
        for repeat in range(repeats):
            for position in request_groups(protocol, sample_id, repeat, order):
                yield sample, repeat, position, rows.get((protocol, sample_id, repeat, position), {})


def make_preference_rows(rows, protocol, repeats, cases, order=None):
    threshold = config()["default_threshold"]
    matched = protocol in MATCHED
    result = []
    for case, repeat, position, row in expected_predictions(rows, protocol, repeats, cases, order):
        gold = case["reference_label"]
        delta = row.get("delta")
        if delta is not None:
            delta = Fraction(delta) if matched else float(delta)
            prediction = preference_from_delta(delta, 0 if matched else threshold)
        else:
            prediction = row.get("prediction", "error")
        if prediction not in {"A", "B", "tie", "error"}:
            raise ValueError(f"Invalid preference for {case['sample_id']}")
        credit = 0.5 if matched and prediction == "tie" else float(prediction == gold)
        result.append({
            "sample_id": case["sample_id"], "series_id": case["series_id"], "repeat": repeat,
            "order": position, "gold": gold, "prediction": prediction, "credit": credit, "delta": delta,
        })
    return result


def fleiss_kappa(ratings):
    if not ratings or len(ratings[0]) < 2 or any(len(row) != len(ratings[0]) for row in ratings):
        raise ValueError("Fleiss kappa requires a nonempty rectangular rating matrix with at least two columns.")
    n_raters = len(ratings[0])
    counts = [Counter(row) for row in ratings]
    totals = Counter(vote for row in ratings for vote in row)
    observed = fmean(sum(n * (n - 1) for n in row.values()) / (n_raters * (n_raters - 1)) for row in counts)
    expected = sum((n / (len(ratings) * n_raters)) ** 2 for n in totals.values())
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def preference_metrics(calls):
    return {
        "expected": len(calls), "accuracy": fmean(row["credit"] for row in calls),
        "ties": sum(row["prediction"] == "tie" for row in calls),
        "failures": sum(row["prediction"] == "error" for row in calls),
    }


def preference_summary(calls, protocol):
    by_repeat = defaultdict(list)
    for row in calls:
        by_repeat[row["repeat"]].append(row)
    per_repeat = {index: preference_metrics(values) for index, values in sorted(by_repeat.items())}
    accuracies = [r["accuracy"] for r in per_repeat.values()]
    summary = {"by_repeat": per_repeat, "mean_accuracy": fmean(accuracies),
               "accuracy_range": [min(accuracies), max(accuracies)]}
    if len(by_repeat) == 1:
        return summary
    summary["accuracy_sd"] = stdev(accuracies)
    paired_orders = protocol in {"joint_score", "joint_choice"}
    by_pair = defaultdict(list)
    for row in calls:
        group = row["order"] if paired_orders else "all"
        by_pair[group, row["sample_id"]].append(row)
    ratings = defaultdict(list)
    for (order, _), pair_calls in by_pair.items():
        ratings[order].append((pair_calls[0]["gold"], [row["prediction"] for row in pair_calls]))
    repeatability = {}
    for order, data in ratings.items():
        all_labels = [labels for _, labels in data]
        valid = [labels for labels in all_labels if "error" not in labels]
        supported = 0
        for gold, labels in data:
            biggest = Counter(labels).most_common(1)[0]
            supported += biggest[0] == gold and biggest[1] > len(labels) / 2
        repeatability[order] = {
            "expected_pairs": len(data), "valid_in_every_repeat": len(valid),
            "all_repeat_agreement": fmean(len(set(labels)) == 1 for labels in all_labels),
            "all_repeat_agreement_among_valid": fmean(len(set(labels)) == 1 for labels in valid) if valid else None,
            "majority_vote_accuracy": supported / len(data),
            "fleiss_kappa": fleiss_kappa(all_labels),
        }
    summary["repeatability"] = repeatability
    return summary


def tau_sweep(calls, thresholds, matched=False):
    if not any(row["delta"] is not None for row in calls):
        return []
    results = []
    for tau in thresholds:
        boundary = Fraction(str(tau)) if matched else tau
        predictions = ["error" if row["delta"] is None else preference_from_delta(row["delta"], boundary)
                       for row in calls]
        classified = sum(p in ("A", "B") for p in predictions)
        correct = sum(p == row["gold"] for p, row in zip(predictions, calls))
        results.append({"tau": tau, "fixed_denominator_accuracy": correct / len(calls),
                        "tie_rate": predictions.count("tie") / len(calls), "coverage": classified / len(calls),
                        "selective_accuracy": correct / classified if classified else None})
    return results


def flag_available(judgment):
    return isinstance(judgment, dict) and type(judgment.get("fatal")) is bool


def make_constraint_rows(rows, protocol, repeats, cases, order=None):
    result = []
    for case, repeat, _, row in expected_predictions(rows, protocol, repeats, cases, order):
        clean, edited = row.get("clean"), row.get("edited")
        clean_available, edited_available = flag_available(clean), flag_available(edited)
        clean_fatal = clean["fatal"] if clean_available else True
        edited_fatal = edited["fatal"] if edited_available else False
        detection = edited_fatal and not clean_fatal
        episode = edited.get("episode_no") if edited_available else None
        result.append({
            "sample_id": case["sample_id"], "series_id": case["series_id"], "repeat": repeat,
            "intervention_type": case["intervention_type"],
            "clean_available": clean_available, "edited_available": edited_available,
            "clean_fatal": clean_fatal, "edited_fatal": edited_fatal, "strict_detection": detection,
            "detect_and_locate": detection and type(episode) is int and episode in case["modified_episodes"],
        })
    return result


def constraint_rates(rows):
    positives = sum(row["edited_fatal"] for row in rows)
    false_alarms = sum(row["clean_fatal"] for row in rows)
    n = len(rows)
    sensitivity, specificity = positives / n, (n - false_alarms) / n
    return {"sensitivity": sensitivity, "specificity": specificity,
            "balanced_accuracy": (sensitivity + specificity) / 2,
            "false_positive_rate": false_alarms / n, "f1": 2 * positives / (n + positives + false_alarms),
            "strict_detection": fmean(row["strict_detection"] for row in rows),
            "detect_and_locate": fmean(row["detect_and_locate"] for row in rows)}


def constraint_metrics(rows):
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["intervention_type"]].append(row)
    by_type = {key: constraint_rates(values) for key, values in sorted(by_type.items())}
    return {"n_pairs": len(rows), **constraint_rates(rows),
            "macro_f1": fmean(rates["f1"] for rates in by_type.values()) if len(by_type) == 2 else None,
            "by_intervention": by_type,
            "clean_available": sum(row["clean_available"] for row in rows),
            "edited_available": sum(row["edited_available"] for row in rows)}


def constraint_repeatability(by_repeat):
    vectors = {}
    for repeat, rows in by_repeat.items():
        vectors[repeat] = [row[field] for row in sorted(rows, key=lambda x: x["sample_id"])
                           for field in ("clean_fatal", "edited_fatal")]
    comparisons = []
    for left, right in combinations(sorted(vectors), 2):
        a, b = vectors[left], vectors[right]
        n = len(a)
        agree = sum(x == y for x, y in zip(a, b)) / n
        p_a, p_b = sum(a) / n, sum(b) / n
        expected = p_a * p_b + (1 - p_a) * (1 - p_b)
        positive_total = sum(a) + sum(b)
        negative_total = 2 * n - positive_total
        comparisons.append({
            "repeats": [left, right], "cohen_kappa": (agree - expected) / (1 - expected) if expected < 1 else 1.0,
            "observed_agreement": agree, "pabak": 2 * agree - 1,
            "positive_specific_agreement": 2 * sum(x and y for x, y in zip(a, b)) / positive_total
            if positive_total else 1.0,
            "negative_specific_agreement": 2 * sum(not x and not y for x, y in zip(a, b)) / negative_total
            if negative_total else 1.0,
        })
    return comparisons


def constraint_summary(calls):
    by_repeat = defaultdict(list)
    for row in calls:
        by_repeat[row["repeat"]].append(row)
    profiles = {repeat: constraint_metrics(rows) for repeat, rows in sorted(by_repeat.items())}
    comparisons = constraint_repeatability(by_repeat)
    averages = {metric: fmean(p[metric] for p in profiles.values()) for metric in
                ("sensitivity", "specificity", "balanced_accuracy", "macro_f1", "false_positive_rate",
                 "strict_detection", "detect_and_locate")}
    return {
        "by_repeat": profiles, "across_repeat_mean": averages, "reliability": comparisons,
        "light_mean_kappa": fmean(p["cohen_kappa"] for p in comparisons) if comparisons else None,
    }


def analyze(files, track, repeats=None, order=None):
    rows, protocols = index_predictions(files, repeats)
    cases = benchmark(track)
    available = {case["sample_id"] for case in cases}
    thresholds = config()["thresholds"]
    selected = {}
    for protocol, n_repeats in sorted(protocols.items()):
        if not any(key[0] == protocol and key[1] in available for key in rows):
            continue
        if track == "verifiable":
            complete = make_constraint_rows(rows, protocol, n_repeats, cases, order)
            selected[protocol] = constraint_summary(complete)
        else:
            complete = make_preference_rows(rows, protocol, n_repeats, cases, order)
            summary = preference_summary(complete, protocol)
            summary["tie_threshold_sweep"] = tau_sweep(complete, thresholds, protocol in MATCHED)
            selected[protocol] = summary
    if not selected:
        raise ValueError(f"No supplied predictions belong to the {track} track.")
    return {"track": track, "pairs": len(cases), "protocols": selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--track", choices=("supermajority", "verifiable"), default="supermajority")
    parser.add_argument("--repeats", type=int, help="Expected repeats if different from the protocol configuration")
    parser.add_argument("--order", choices=("AB", "BA"), help="Use the same fixed order as generation")
    args = parser.parse_args()
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be positive")
    try:
        print(json.dumps(analyze(args.predictions, args.track, args.repeats, args.order), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()

