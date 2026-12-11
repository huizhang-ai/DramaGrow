"""Estimate series-clustered intervals and evaluate disagreement recognition."""

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import fmean

import numpy as np

from evaluate import benchmark, config
from metrics import constraint_metrics, index_predictions, make_constraint_rows, make_preference_rows


ABSOLUTE_ORDER = ("zs", "flat", "struct")
ARMS = ("independent_score", "joint_score", "joint_choice")
CONTRASTS = (("joint_score", "independent_score"), ("joint_choice", "joint_score"))
CONSTRAINT_METRICS = ("macro_f1", "detect_and_locate", "false_positive_rate", "balanced_accuracy")


def interval(values, alpha=.05):
    if not len(values):
        return None
    return [float(value) for value in np.quantile(values, [alpha / 2, 1 - alpha / 2])]


def by_series(cases):
    groups = defaultdict(list)
    for row in cases:
        groups[row["series_id"]].append(row["sample_id"])
    return dict(sorted(groups.items()))


def holm_adjust(p_values):
    result, running = {}, 0.0
    for rank, (label, probability) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, probability * (len(p_values) - rank)))
        result[label] = running
    return result


def repeated_bootstrap(rows, repeats, track, draws, seed):
    cases = benchmark(track)
    groups = by_series(cases)
    clusters = list(groups.values())
    protocols = [p for p in ABSOLUTE_ORDER if p in repeats]
    if not protocols:
        raise ValueError("Use ZS, Flat, or Struct predictions for the repeated-call bootstrap.")
    make_rows = make_constraint_rows if track == "verifiable" else make_preference_rows
    calls = {protocol: make_rows(rows, protocol, repeats[protocol], cases) for protocol in protocols}
    index = {protocol: {(row["sample_id"], row["repeat"]): row for row in items}
             for protocol, items in calls.items()}
    metric_names = CONSTRAINT_METRICS if track == "verifiable" else ("accuracy",)

    def summarize(items):
        if track == "verifiable":
            stats = constraint_metrics(items)
            return {metric: stats[metric] for metric in metric_names}
        return {"accuracy": fmean(row["credit"] for row in items)}

    rng = random.Random(seed)
    samples = {protocol: defaultdict(list) for protocol in protocols}
    deltas = {(left, right): defaultdict(list) for left, right in combinations(protocols, 2)}
    for _ in range(draws):
        drawn_clusters = [rng.choice(clusters) for _ in clusters]
        sampled_ids = [sample for cluster in drawn_clusters for sample in cluster]
        # Draw a call separately within each sampled item and each protocol.
        effects = {}
        for protocol in protocols:
            chosen = [index[protocol][sample_id, rng.randrange(repeats[protocol])] for sample_id in sampled_ids]
            effects[protocol] = summarize(chosen)
            for metric, value in effects[protocol].items():
                if value is not None:
                    samples[protocol][metric].append(value)
        for (left, right), contrasts in deltas.items():
            for metric in metric_names:
                a, b = effects[left][metric], effects[right][metric]
                if a is not None and b is not None:
                    contrasts[metric].append(a - b)

    estimates = {}
    for protocol in protocols:
        estimate = summarize(calls[protocol])
        if track == "verifiable":
            # For non-linear F1, summarize the expected single-call distribution.
            estimate = {metric: fmean(values) for metric, values in samples[protocol].items() if values}
        estimates[protocol] = {
            metric: {"estimate": estimate[metric], "ci95": interval(values), "valid_draws": len(values)}
            for metric, values in samples[protocol].items()
        }
    pairwise = {}
    for (left, right), contrasts in deltas.items():
        pairwise[f"{left}_minus_{right}"] = {
            metric: {
                "estimate": fmean(values), "ci95": interval(values), "valid_draws": len(values),
                "p_raw": min(1.0, 2 * min(sum(x <= 0 for x in values), sum(x >= 0 for x in values)) / len(values)),
            } for metric, values in contrasts.items() if values
        }
    for metric in metric_names:
        family = {key: results[metric]["p_raw"] for key, results in pairwise.items() if metric in results}
        for key, adjusted in holm_adjust(family).items():
            pairwise[key][metric]["p_holm"] = adjusted
    return {"pairs": len(cases), "series": len(groups), "bootstrap_draws": draws, "seed": seed,
            "expected_single_call": estimates, "contrasts": pairwise}


def cluster_stat(values, cases, draws, seed, alpha=.05):
    clusters = by_series(cases)
    sums = np.array([sum(values[sid] for sid in group) for group in clusters.values()])
    counts = np.array([len(group) for group in clusters.values()])
    sampled = np.random.default_rng(seed).integers(0, len(clusters), (draws, len(clusters)))
    boot = sums[sampled].sum(1) / counts[sampled].sum(1)
    return {"mean": fmean(values.values()), "ci": interval(boot, alpha), "confidence": 1 - alpha,
            "pairs": len(cases), "series": len(clusters), "bootstrap_draws": draws}


def matched_bootstrap(rows, repeats, draws, seed, family_size):
    cases = benchmark("supermajority")
    if not set(ARMS) <= repeats.keys():
        raise ValueError("Matched inference requires independent_score, joint_score and joint_choice files.")
    if len({repeats[arm] for arm in ARMS}) != 1:
        raise ValueError("The matched arms must have the same planned repeat count.")
    identities = {(row.get("model"), row.get("schema")) for key, row in rows.items() if key[0] in ARMS}
    if len(identities) != 1:
        raise ValueError("Analyze the three matched arms from the same model and schema.")
    per_arm = {}
    for arm in ARMS:
        pair_values = defaultdict(list)
        for row in make_preference_rows(rows, arm, repeats[arm], cases):
            pair_values[row["sample_id"]].append(row["credit"])
        per_arm[arm] = {sample: fmean(credits) for sample, credits in pair_values.items()}
    contrasts = {}
    for left, right in CONTRASTS:
        delta = {sample: value - per_arm[right][sample] for sample, value in per_arm[left].items()}
        contrasts[f"{left}_minus_{right}"] = {
            "unadjusted": cluster_stat(delta, cases, draws, seed),
            "bonferroni": cluster_stat(delta, cases, draws, seed, .05 / family_size),
        }
    return {
        "arms": {arm: cluster_stat(values, cases, draws, seed) for arm, values in per_arm.items()},
        "contrasts": contrasts, "seed": seed, "planned_contrasts": family_size,
    }


def auc(labels, scores):
    scores = np.asarray(scores)
    labels = np.asarray(labels, dtype=bool)
    pos, neg = scores[labels], scores[~labels]
    if not len(pos) or not len(neg):
        return None
    return float(np.mean((pos[:, None] > neg) + .5 * (pos[:, None] == neg)))


def gap_recognition(rows, draws, seed):
    cases = benchmark("supermajority") + benchmark("disagreement")
    common = []
    for case in cases:
        sid = case["sample_id"]
        data = [rows.get((arm, sid, 0, order), {}).get("delta") for arm, order in
                (("independent_score", "single"), ("joint_score", "AB"), ("joint_score", "BA"))]
        if any(value is None for value in data):
            continue
        independent, ab, ba = (-abs(float(Fraction(value))) for value in data)
        common.append((case["series_id"], case["reference_label"] is None, independent, fmean((ab, ba))))
    if not common:
        raise ValueError("No valid common pairs for independent and order-balanced joint scoring.")
    grouped = defaultdict(list)
    for row in common:
        grouped[row[0]].append(row)
    clusters = [grouped[series] for series in sorted(grouped)]
    rng = np.random.default_rng(seed)
    samples = ([], [])
    for draw in rng.integers(0, len(clusters), (draws, len(clusters))):
        sample = [record for cluster in draw for record in clusters[cluster]]
        labels = [row[1] for row in sample]
        for col in (2, 3):
            value = auc(labels, [row[col] for row in sample])
            if value is not None:
                samples[col - 2].append(value)
    return {
        "pairs": len(common), "disagreement_pairs": sum(row[1] for row in common),
        "bootstrap_draws": draws, "seed": seed,
        **{name: {"auroc": auc([row[1] for row in common], [row[col] for row in common]),
                  "ci95_exploratory": interval(samples[col - 2])}
           for name, col in (("independent_score", 2), ("joint_score", 3))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--kind", choices=("repeated", "matched", "disagreement"), default="repeated")
    parser.add_argument("--track", choices=("supermajority", "verifiable"), default="supermajority")
    parser.add_argument("--repeats", type=int, help="Expected repeats if different from the protocol configuration")
    parser.add_argument("--draws", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--family-size", type=int, default=2, help="Number of planned matched contrasts")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.repeats, args.draws, args.family_size)):
        parser.error("Repeat count, draw count and family size must be positive.")
    settings = config()["analysis"]
    try:
        rows, repeats = index_predictions(args.predictions, args.repeats)
        if args.kind == "repeated":
            defaults = settings["repeated_call_bootstrap"]
            seed = args.seed if args.seed is not None else defaults["seed"] + (args.track == "verifiable")
            result = repeated_bootstrap(rows, repeats, args.track, args.draws or defaults["draws"], seed)
        elif args.kind == "matched":
            defaults = settings["matched_cluster_bootstrap"]
            seed = args.seed if args.seed is not None else defaults["seed"]
            result = matched_bootstrap(rows, repeats, args.draws or defaults["draws"], seed, args.family_size)
        else:
            identities = {(row.get("model"), row.get("schema")) for key, row in rows.items() if key[0] in ARMS}
            if len(identities) != 1:
                raise ValueError("Collect disagreement scores from the same model and schema.")
            seed = args.seed if args.seed is not None else settings["matched_cluster_bootstrap"]["seed"]
            result = gap_recognition(rows, args.draws or 5000, seed)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()

