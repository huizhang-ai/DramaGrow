"""Prompt construction and output validation for the DramaGrow judge protocols."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import yaml


ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "prompts"
LAYERS = {"S": ("L1",), "E": ("L1", "L2"), "F": ("L1", "L2", "L3")}
ABSOLUTE = {"zs", "flat", "struct"}
PAIRWISE = {"direct-glm", "direct-qwen", "geval"}
MATCHED = {"independent_score", "joint_score", "joint_choice"}
BASELINES = {"direct-glm": "direct_glm", "direct-qwen": "direct_qwen", "geval": "geval_glm"}
GATES = {"F1", "F2", "F3", "F4", "F5"}
GEVAL_CRITERIA = {
    "constraint_consistency", "causal_coherence", "character_consistency",
    "cross_episode_continuity", "dramatic_effectiveness",
}


class InvalidJudgment(ValueError):
    """The provider returned an incomplete or invalid judgment."""


@dataclass(frozen=True)
class JudgeInput:
    unit: str
    context: str
    scripts: dict[str, str]


def read_text(path):
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def evaluation_templates(name):
    return json.loads(read_text(PROMPTS / "evaluation" / f"{name}.json"))


@lru_cache(maxsize=None)
def load_rubric(name):
    text = read_text(PROMPTS / "rubrics" / f"{name}.yaml")
    return text, yaml.safe_load(text)


def dimensions(rubric, unit):
    return {
        d["id"]: d for layer in rubric["layers"] if layer["id"] in LAYERS[unit]
        for d in layer["dimensions"]
    }


def messages(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def substitute(template, values):
    """Replace slots once, leaving JSON braces and the inserted script verbatim."""
    pattern = re.compile("|".join(re.escape(slot) for slot in values))
    return pattern.sub(lambda match: values[match[0]], template)


def numbered(text):
    return "\n".join(f"[{index:04d}] {line}" for index, line in enumerate(text.split("\n"), 1))


def display_order(protocol, repeat, sample_id):
    """Regenerate the original baseline's deterministic anonymous A/B order."""
    seed = f"baseline_v2|{BASELINES[protocol]}/run{repeat}|{sample_id}"
    return "AB" if hashlib.sha256(seed.encode()).digest()[-1] % 2 == 0 else "BA"


def build_request(protocol, judge_input, position, parameters, *, verifiable=False, schema="v2", repair=False):
    """Build one model call. The input type carries no reference labels or identities."""
    context, scripts = judge_input.context, judge_input.scripts
    if protocol in ABSOLUTE:
        template = evaluation_templates("single_script_messages")
        rubric_text, _ = load_rubric(protocol)
        user = substitute(template["user"], {
            "{series_spec_json}": context, "{rubric_yaml}": rubric_text, "{script_text}": scripts[position],
        })
        prompt = messages(template["system"], user)
        if repair:
            prompt.append({"role": "user", "content": template["retry_user"]})
        request = {}
    elif protocol in PAIRWISE:
        template = evaluation_templates("baseline_v2_templates")
        if protocol == "geval":
            system, user = template["geval_system"], template["geval_user"]
        else:
            system = template["direct_system"]
            user = template["direct_constraint" if verifiable else "direct_preference"]
        prompt = messages(system, user.format(context_a=context, context_b=context,
                                              script_a=scripts[position[0]], script_b=scripts[position[1]]))
        request = {}
    elif protocol in MATCHED:
        template = evaluation_templates(f"matched_{schema}_runtime_templates")[f"{judge_input.unit}/{protocol}"]
        rubric_text, _ = load_rubric("matched_struct")
        values = {
            "[0001] {context}": numbered(context),
            "[0001] {script_a}": numbered(scripts[position[0]]),
            "{rubric_yaml}": rubric_text,
        }
        if len(position) == 2:
            values["[0001] {script_b}"] = numbered(scripts[position[1]])
        system, user = (entry["content"] for entry in template["messages"])
        prompt = messages(system, substitute(user, values))
        request = {key: value for key, value in template.items() if key != "messages"}
        # Model presets supply all inference parameters, including disabled thinking.
        request.pop("reasoning_effort", None)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")
    return {**request, **parameters, "messages": prompt, "response_format": {"type": "json_object"}}


def require(condition, detail):
    if not condition:
        raise InvalidJudgment(detail)


def fields(value, names):
    require(isinstance(value, dict) and value.keys() == names, "Unexpected output fields")


def unique_fields(items):
    result = {}
    for key, value in items:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def reject_constant(value):
    raise InvalidJudgment(f"Invalid JSON constant: {value}")


def parse_content(content, strict):
    require(isinstance(content, str), "Missing output content")
    if strict:
        return json.loads(content, object_pairs_hook=unique_fields, parse_constant=reject_constant)
    # The single-script and original pairwise parsers accept fenced objects.
    fenced = re.search(r"\x60{3}(?:json)?\s*(.*?)\x60{3}", content, re.S)
    if fenced:
        content = fenced[1].strip()
    first, last = content.find("{"), content.rfind("}")
    if first >= 0 and last > first:
        content = content[first:last + 1]
    return json.loads(content, parse_constant=reject_constant)


def score_in_range(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def absolute_judgment(value, protocol, unit):
    _, rubric = load_rubric(protocol)
    fatal = value.get("fatal")
    require(isinstance(fatal, dict) and type(fatal.get("triggered")) is bool, "Missing Boolean fatal flag")
    triggered = fatal["triggered"]
    require(not triggered or fatal.get("gate_id") in GATES, "Unexpected fatal gate")
    scores = value.get("scores")
    needed = dimensions(rubric, unit).keys()
    require(isinstance(scores, dict) and needed <= scores.keys(), "Missing criterion scores")
    for name in needed:
        item = scores[name]
        require(isinstance(item, dict) and type(item.get("score")) is int and 1 <= item["score"] <= 5
                and isinstance(item.get("evidence"), str) and item["evidence"].strip(), "Invalid criterion score or evidence")
    layers = value.get("layer_scores")
    require(isinstance(layers, dict) and all(score_in_range(layers.get(k), 1, 5) for k in LAYERS[unit]),
            "Missing or invalid layer scores")
    final = value.get("final_score")
    require(score_in_range(final, 0, 5) and (final == 0 if triggered else final >= 1), "Invalid final score")
    location = value.get("localization")
    require(isinstance(location, dict) and location.get("level") in LAYERS["F"], "Invalid localization")
    require(value.get("uncertainty") in ("low", "medium", "high"), "Invalid uncertainty")
    return {"score": float(final), "fatal": triggered, "episode_no": episode_number(location.get("episode_no"))}


def episode_number(value):
    return value if type(value) is int and 1 <= value <= 5 else None


def validate_spans(spans, context, script, *, required=True, script_only=False):
    require(isinstance(spans, list) and (spans or not required), "Missing evidence spans")
    sources = {"script": script.split("\n")}
    if not script_only:
        sources["context"] = context.split("\n")
    for span in spans:
        fields(span, {"source", "start_line", "end_line"})
        require(span["source"] in sources, "Invalid evidence source")
        lines = sources[span["source"]]
        start, end = span["start_line"], span["end_line"]
        require(type(start) is int and type(end) is int and 1 <= start <= end <= len(lines),
                "Evidence indices are outside their source")
        # Longer spans remain admissible in the original parser.
        require(len("\n".join(lines[start - 1:end]).strip()) >= 4, "Evidence is too short")


def matched_score(value, judge_input, side):
    fields(value, {"gates", "scores", "uncertainty"})
    require(value["uncertainty"] in ("low", "medium", "high"), "Invalid uncertainty")
    _, rubric = load_rubric("matched_struct")
    dims = dimensions(rubric, judge_input.unit)
    fields(value["gates"], GATES)
    contexts = judge_input.context, judge_input.scripts[side]
    fatal_episodes = set()
    fatal = False
    for gate in value["gates"].values():
        fields(gate, {"triggered", "episode_no", "reason", "evidence"})
        require(type(gate["triggered"]) is bool, "Invalid gate flag")
        episode = gate["episode_no"]
        require(episode is None or episode_number(episode) is not None, "Invalid episode")
        require(isinstance(gate["reason"], str) and gate["reason"].strip(), "Missing gate reason")
        validate_spans(gate["evidence"], *contexts, required=gate["triggered"])
        if gate["triggered"]:
            fatal = True
            if episode is not None:
                fatal_episodes.add(episode)
    scores = value["scores"]
    fields(scores, dims.keys())
    for item in scores.values():
        fields(item, {"score", "evidence"})
        require(type(item["score"]) is int and 1 <= item["score"] <= 5, "Invalid criterion score")
        validate_spans(item["evidence"], *contexts)
        require(any(span["source"] == "script" for span in item["evidence"]), "Missing script evidence")

    weighted_layers, layer_weights = [], []
    for layer in rubric["layers"]:
        if layer["id"] not in LAYERS[judge_input.unit]:
            continue
        weights = {item["id"]: Fraction(str(item["weight"])) for item in layer["dimensions"]}
        layer_score = sum(weights[name] * scores[name]["score"] for name in weights) / sum(weights.values())
        layer_weight = Fraction(str(layer["weight"]))
        weighted_layers.append(layer_score * layer_weight)
        layer_weights.append(layer_weight)
    final_score = sum(weighted_layers) / sum(layer_weights)
    if any(scores.get(name, {}).get("score") == 1 for name in ("D2.4", "D2.5")):
        final_score = min(final_score, Fraction(5, 2))
    if scores["D1.2"]["score"] == 1:
        final_score = min(final_score, Fraction(3))
    return {"score": Fraction(0) if fatal else final_score, "fatal": fatal, "episodes": sorted(fatal_episodes)}


def validated_output(response, protocol, judge_input, position, request, *, verifiable=False):
    """Return canonical predictions or normalized scores after validating the response."""
    choices = response.get("choices")
    require(isinstance(choices, list) and len(choices) == 1, "Expected one response choice")
    choice = choices[0]
    require(choice.get("finish_reason") == "stop", "Incomplete response")
    message = choice.get("message") or {}
    matched = protocol in MATCHED
    if matched:
        require(response.get("model") == request["model"], "Returned model does not match request")
        require(response.get("id") or response.get("request_id"), "Missing request ID")
        usage = response.get("usage") or {}
        require(all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("prompt_tokens", "completion_tokens")),
                "Missing usage counters")
        if request.get("enable_thinking"):
            details = usage.get("completion_tokens_details") or {}
            require(message.get("reasoning_content") or details.get("reasoning_tokens"), "Missing reasoning metadata")
    value = parse_content(message.get("content"), matched)
    require(isinstance(value, dict), "Expected a JSON object")
    if protocol in ABSOLUTE:
        return {position: absolute_judgment(value, protocol, judge_input.unit)}
    if protocol == "independent_score":
        fields(value, {"judgment"})
        return {position: matched_score(value["judgment"], judge_input, position)}
    if protocol == "joint_score":
        fields(value, {"A", "B"})
        return {actual: matched_score(value[display], judge_input, actual)
                for display, actual in zip("AB", position)}
    if protocol == "joint_choice":
        fields(value, {"preference", "reason", "evidence_A", "evidence_B"})
        for display, actual in zip("AB", position):
            validate_spans(value[f"evidence_{display}"], judge_input.context, judge_input.scripts[actual],
                           script_only=True)
    if protocol == "joint_choice" or (protocol in {"direct-glm", "direct-qwen"} and not verifiable):
        require(value.get("preference") in ("A", "B"), "Expected a forced A/B choice")
        require(isinstance(value.get("reason"), str) and value["reason"].strip(), "Missing choice reason")
        return {"prediction": position["AB".index(value["preference"])]}
    if protocol == "geval":
        require(value.get("preference") in ("A", "B"), "Missing GEval choice")
    results = {}
    for display, actual in zip("AB", position):
        side = value.get(display)
        require(isinstance(side, dict) and type(side.get("fatal")) is bool, "Missing paired fatal flag")
        result = {"fatal": side["fatal"], "episode_no": episode_number(side.get("episode_no"))}
        if protocol == "geval":
            fields(side.get("scores"), GEVAL_CRITERIA)
            require(all(type(score) is int and 1 <= score <= 5 for score in side["scores"].values()),
                    "Invalid GEval score")
            require(type(side.get("overall")) is int and 1 <= side["overall"] <= 5, "Invalid GEval overall score")
            result["score"] = float(side["overall"])
        results[actual] = result
    return results

