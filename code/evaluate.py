"""Validate the benchmark or execute a judge through Chat Completions."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml

from protocols import (
    ABSOLUTE, MATCHED, PAIRWISE, ROOT, InvalidJudgment, JudgeInput, build_request,
    display_order, validated_output,
)


BENCHMARK = ROOT / "data" / "benchmark"
TRACKS = ("supermajority", "verifiable", "disagreement")
VOTE_FIELDS = {"sample_id", "annotator_id", "vote", "reference_label"}
EPISODE_HEADING = re.compile(r"(?m)^—— 第(\d+)集 ——\s*$")


class JudgeConfigurationError(RuntimeError):
    """The endpoint or credentials prevent the judge from running."""


def config():
    return yaml.safe_load((ROOT / "code" / "config.yaml").read_text(encoding="utf-8"))


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def benchmark(track):
    return jsonl(BENCHMARK / f"{track}.jsonl")


def read_dataset_path(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT / "data"):
        raise ValueError(f"Invalid dataset path: {relative}")
    return path.read_text(encoding="utf-8")


def initial_pair_scripts(pair):
    """Resolve the released source slices for an initial annotation pair."""
    scripts = {}
    for label, side in pair["sides"].items():
        paths = side["paths"]
        if len(paths) == 1:
            source = read_dataset_path(paths[0])
        elif len(paths) == 5:
            episodes = []
            for number, path in enumerate(paths, 1):
                episode = read_dataset_path(path).strip()
                if not EPISODE_HEADING.search(episode):
                    episode = f"—— 第{number}集 ——\n{episode}"
                episodes.append(episode)
            source = "\n\n".join(episodes)
        else:
            raise ValueError("An initial annotation side must reference one intervention or five episode files.")
        start, end = side["start"], side["end"]
        ensure(0 <= start < end <= len(source), "Invalid initial-pair text offsets")
        scripts[label] = source[start:end]
    return scripts


def judge_input(row):
    if "scripts" in row:
        return JudgeInput(row["unit"], row["context"], dict(row["scripts"]))
    return JudgeInput(row["unit"], read_dataset_path(row["specification"]), {
        "A": read_dataset_path(row["clean_script"]), "B": read_dataset_path(row["edited_script"]),
    })


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def panel_votes():
    members = set(config()["analysis"]["panel_members"])
    votes = defaultdict(dict)
    labels = {}
    for row in jsonl(ROOT / "data" / "annotations.jsonl"):
        ensure(row.keys() == VOTE_FIELDS, "Unexpected annotation fields")
        sample, rater, vote, label = (row[name] for name in
                                      ("sample_id", "annotator_id", "vote", "reference_label"))
        ensure(rater in members and rater not in votes[sample], f"Invalid rater for {sample}")
        ensure(vote in {"A", "B", "tie"} and label in ("A", "B", None), f"Invalid vote for {sample}")
        ensure(labels.setdefault(sample, label) == label, f"Inconsistent reference for {sample}")
        votes[sample][rater] = vote
    for sample, panel in votes.items():
        ensure(set(panel) == members, f"Incomplete panel for {sample}")
        if labels[sample]:
            ensure(list(panel.values()).count(labels[sample]) >= 4, f"Invalid reference for {sample}")
    return dict(votes), labels


def validate_data():
    splits = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))
    series = splits["splits"]
    ensure(Counter(series.values()) == {"train": 16, "dev": 8, "test": 16}, "Invalid series split")
    specs = sorted((ROOT / "data" / "specifications").glob("*.json"))
    script_files = list((ROOT / "data" / "scripts").rglob("ep*.md"))
    intervention_files = list((ROOT / "data" / "interventions").glob("*/metadata.json"))
    ensure({p.stem for p in specs} == set(series), "Specification coverage differs from the split")
    ensure(len(script_files) == 800, "Expected exactly 800 generated episodes")
    for sid in series:
        versions = sorted((ROOT / "data" / "scripts" / sid).iterdir())
        ensure(len(versions) == 4, f"Expected four script versions for {sid}")
        for version in versions:
            ensure({p.name for p in version.iterdir()} == {f"ep{i}.md" for i in range(1, 6)},
                   f"Expected five episodes for {version.name}/{sid}")
    ensure(len(intervention_files) == 120, "Expected 120 interventions")
    for path in intervention_files:
        entry = json.loads(path.read_text(encoding="utf-8"))
        ensure(entry["sample_id"] == path.parent.name and entry["split"] == series[entry["series_id"]],
               f"Invalid metadata for {path.parent.name}")
        for name in ("clean.md", "edited.md"):
            ensure((path.parent / name).stat().st_size > 0, f"Missing or empty intervention text: {path.parent.name}")
    votes, labels = panel_votes()
    seen = set()
    initial = splits["initial_annotation_pairs"]
    ensure(len(initial) == 96, "Expected 96 initial annotation pairs")
    ensure(Counter(x["split"] for sid, x in initial.items() if labels.get(sid)) ==
           {"train": 32, "dev": 15, "test": 25}, "Initial reference counts differ")
    for pair in initial.values():
        ensure(pair["split"] == series[pair["series_id"]], "Initial pair split mismatch")
        sources = initial_pair_scripts(pair)
        ensure(set(sources) == {"A", "B"} and all(text.strip() for text in sources.values()),
               "Expected two nonempty initial-pair scripts")
    counts = {}
    for track, expected in (("verifiable", 35), ("supermajority", 114), ("disagreement", 21)):
        entries = benchmark(track)
        ensure(len(entries) == expected, f"Expected {expected} {track} pairs")
        counts[track] = len(entries)
        for row in entries:
            sample = row["sample_id"]
            ensure(sample not in seen and sample not in initial and series[row["series_id"]] == "test",
                   f"Duplicate or off-split benchmark case: {sample}")
            seen.add(sample)
            record = judge_input(row)
            ensure(record.unit in ("S", "E", "F") and record.context
                   and set(record.scripts) == {"A", "B"} and all(record.scripts.values()),
                   f"Missing judge input: {sample}")
            if track == "verifiable":
                ensure(row["expected_gate"] == {"I7": "F4", "I9": "F3"}[row["intervention_type"]],
                       f"Inconsistent gate for {sample}")
            else:
                max_votes = max(Counter(votes[sample].values()).values())
                ensure(labels[sample] == row["reference_label"] and ((max_votes >= 4) == (track == "supermajority")),
                       f"Vote margin or reference mismatch for {sample}")
    expected_votes = set(initial) | {
        row["sample_id"] for track in ("supermajority", "disagreement") for row in benchmark(track)
    }
    ensure(set(votes) == expected_votes and len(votes) == 231, "Annotation coverage mismatch")
    return {"specifications": len(specs), "episodes": len(script_files), "intervention_pairs": len(intervention_files),
            "annotation_pairs": len(votes), "votes": sum(map(len, votes.values())), "benchmark_pairs": counts}


def request_groups(protocol, sample_id, repeat, fixed_order=None):
    """A group yields one canonical pair decision or a pair of fatal judgments."""
    if protocol in ABSOLUTE or protocol == "independent_score":
        return {"single": ("A", "B")}
    if protocol in PAIRWISE:
        order = fixed_order or display_order(protocol, repeat, sample_id)
        return {order: (order,)}
    orders = (fixed_order,) if fixed_order else ("AB", "BA")
    return {order: (order,) for order in orders}


def preference_from_delta(delta, threshold):
    if delta > threshold:
        return "A"
    if delta < -threshold:
        return "B"
    return "tie"


def normalize_pair(output, verifiable, protocol, threshold):
    if verifiable:
        return {"clean": output.get("A"), "edited": output.get("B")}
    if "prediction" in output:
        return {"prediction": output["prediction"]}
    if not {"A", "B"} <= output.keys():
        return {"prediction": "error"}
    delta = output["A"]["score"] - output["B"]["score"]
    label = preference_from_delta(delta, 0 if protocol in MATCHED else threshold)
    return {"prediction": label, "delta": str(delta) if isinstance(delta, Fraction) else delta}


def request_with_retries(send, protocol, inputs, position, parameters, verifiable, schema, attempts):
    for attempt in range(attempts):
        payload = build_request(protocol, inputs, position, parameters, verifiable=verifiable,
                                schema=schema, repair=bool(attempt))
        try:
            response = send(payload)
            return validated_output(response, protocol, inputs, position, payload, verifiable=verifiable)
        except (InvalidJudgment, ValueError, URLError, TimeoutError, OSError, AttributeError, KeyError, TypeError):
            # A terminal format or transport failure remains in the denominator.
            continue
    return {}


def evaluate_case(row, track, protocol, repeat, parameters, schema, threshold, attempts, send, fixed_order=None):
    inputs = judge_input(row)
    verifiable = track == "verifiable"
    for order, positions in request_groups(protocol, row["sample_id"], repeat, fixed_order).items():
        outputs = {}
        for position in positions:
            outputs.update(request_with_retries(
                send, protocol, inputs, position, parameters, verifiable, schema, attempts,
            ))
        yield {
            "sample_id": row["sample_id"], "protocol": protocol, "repeat": repeat, "order": order,
            "model": parameters["model"], "schema": schema if protocol in MATCHED else None,
            **normalize_pair(outputs, verifiable, protocol, threshold),
        }


def api_client(base_url, key, timeout):
    endpoint = base_url.rstrip("/") + "/chat/completions"

    def send(payload):
        request = Request(endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code in (401, 403, 404):
                raise JudgeConfigurationError(f"Judge endpoint rejected the request (HTTP {exc.code}). "
                                              "Check credentials, endpoint and model configuration.") from None
            raise

    return send


def positive_integer(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def evaluate(args):
    settings = config()
    profile = settings["protocols"][args.protocol]
    repeats = args.repeats or (1 if args.schema == "v3" else profile["repeats"])
    tracks = list(TRACKS[:2]) if args.track == "main" and args.protocol not in MATCHED else [args.track]
    if tracks == ["main"]:
        tracks = ["supermajority"]
    ensure(not ("verifiable" in tracks and args.protocol in MATCHED),
           "Matched protocols are the preference comparison. Use Struct for the verifiable track.")
    grouped = [(track, row) for track in tracks for row in benchmark(track)]
    if args.limit:
        grouped = grouped[:args.limit]
    parameters = dict(settings["models"][args.model_preset or profile["model"]])
    if args.model:
        parameters["model"] = args.model
    requests = sum(sum(map(len, request_groups(args.protocol, row["sample_id"], 0, args.order).values()))
                   for _, row in grouped) * repeats
    if not args.execute:
        for track, row in grouped:
            positions = request_groups(args.protocol, row["sample_id"], 0, args.order)
            for position in (p for group in positions.values() for p in group):
                build_request(args.protocol, judge_input(row), position, parameters,
                              verifiable=track == "verifiable", schema=args.schema)
        print(json.dumps({"mode": "dry run", "protocol": args.protocol, "model": parameters["model"],
                          "tracks": tracks, "pairs": len(grouped), "repeats": repeats,
                          "planned_requests_before_retries": requests}, indent=2))
        return
    ensure(args.predictions_out is not None, "--execute requires --predictions-out")
    key_variable = args.api_key_env or settings["api_key_env"]
    key = os.environ.get(key_variable)
    ensure(bool(key), f"Set {key_variable} before running a judge.")
    client = api_client(args.base_url or settings["base_url"], key, settings["timeout_seconds"])
    print(f"Running {requests} requests before retries for {len(grouped)} pairs.", file=sys.stderr)
    count = 0
    with args.predictions_out.open("x", encoding="utf-8", newline="\n") as output:
        for track, row in grouped:
            for repeat in range(repeats):
                for result in evaluate_case(row, track, args.protocol, repeat, parameters, args.schema,
                                            settings["default_threshold"], profile["attempts"], client, args.order):
                    output.write(json.dumps(result, allow_nan=False) + "\n")
                    count += 1
            output.flush()
    print(f"Wrote {count} pair records to {args.predictions_out}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="Check released data, references and pair integrity")
    run = commands.add_parser("run", help="Plan model calls or execute them with --execute")
    run.add_argument("--protocol", choices=sorted(ABSOLUTE | MATCHED | PAIRWISE), default="struct")
    run.add_argument("--track", choices=(*TRACKS, "main"), default="main")
    run.add_argument("--schema", choices=("v2", "v3"), default="v2", help="Matched prompt format")
    run.add_argument("--order", choices=("AB", "BA"), help="Override order for a fixed-order retest")
    run.add_argument("--repeats", type=positive_integer)
    run.add_argument("--limit", type=positive_integer, help="Select the first N pairs")
    run.add_argument("--model-preset", choices=sorted(config()["models"]))
    run.add_argument("--model")
    run.add_argument("--base-url")
    run.add_argument("--api-key-env")
    run.add_argument("--execute", action="store_true")
    run.add_argument("--predictions-out", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "validate":
            print(json.dumps(validate_data(), indent=2))
        else:
            evaluate(args)
    except (ValueError, OSError, JudgeConfigurationError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()

