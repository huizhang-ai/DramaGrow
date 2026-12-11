"""Enumerate the four-person and three-person panels from the public votes."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from math import log2
from statistics import fmean

from evaluate import benchmark, config, panel_votes
from metrics import fleiss_kappa


def direction(votes):
    counts = Counter(votes)
    if counts["A"] == counts["B"]:
        return None
    return "A" if counts["A"] > counts["B"] else "B"


def outcomes(votes, panels, full_panel):
    counts = Counter()
    for panel in panels:
        decision = direction(votes[rater] for rater in panel)
        name = "tie" if decision is None else "retain" if decision == full_panel else "reverse"
        counts[name] += 1
    return counts


def exact_subpanels():
    members = config()["analysis"]["panel_members"]
    fixed = config()["analysis"]["fixed_subpanel"]
    panel_sets = {"any_four": tuple(combinations(members, 4)),
                  "any_three": tuple(combinations(members, 3)), "fixed_two": (fixed,)}
    votes, labels = panel_votes()
    extension = {row["sample_id"] for track in ("supermajority", "disagreement") for row in benchmark(track)}
    strata = defaultdict(lambda: defaultdict(Counter))
    pair_counts = Counter()
    detail = []
    for sample_id in sorted(extension):
        panel = votes[sample_id]
        counts = Counter(panel.values())
        if counts["tie"] or max(counts.values()) < 3:
            raise ValueError(f"The released extension requires a directional 3/5, 4/5, or 5/5 vote: {sample_id}")
        stratum = f"{max(counts.values())}/5"
        full_panel = direction(panel.values())
        pair_counts[stratum] += 1
        record = {"sample_id": sample_id, "stratum": stratum, "full_panel_direction": full_panel,
                  "reference_label": labels[sample_id], "subpanels": {},
                  "vote_entropy_bits": -sum((n / 5) * log2(n / 5) for n in counts.values())}
        for name, subsets in panel_sets.items():
            tally = outcomes(panel, subsets, full_panel)
            strata[stratum][name].update(tally)
            record["subpanels"][name] = dict(tally)
        detail.append(record)

    initial_ids = sorted(set(votes) - extension)
    eligible = sum(labels[sid] is not None for sid in initial_ids)
    return {
        "initial": {"pairs": len(initial_ids), "eligible_references": eligible,
                    "fleiss_kappa": fleiss_kappa([list(votes[sid].values()) for sid in initial_ids])},
        "extension": {
            "pairs": len(extension), "fixed_subpanel": list(fixed),
            "mean_vote_entropy_bits": fmean(row["vote_entropy_bits"] for row in detail),
            "by_margin": {
                margin: {
                    "pairs": pair_counts[margin],
                    **{name: {outcome: tally[outcome] / sum(tally.values())
                              for outcome in ("retain", "tie", "reverse")}
                       for name, tally in groups.items()},
                }
                for margin, groups in sorted(strata.items(), reverse=True)
            },
        },
    }, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-level", action="store_true", help="Include recomputed outcomes for every extension pair")
    args = parser.parse_args()
    summary, detail = exact_subpanels()
    if args.pair_level:
        summary["pairs"] = detail
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

