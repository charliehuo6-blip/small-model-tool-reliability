"""Shared prompt, schema scoring and finite-catalog token constraints."""

import json
import re

from .tasks import TOOLS, action, candidates, expected, user_message

BASE = (
    "Select one tool according to the supplied policy. Return exactly one JSON object "
    'with keys "tool" and "arguments". Tool must be approve, reject, or request_info. '
    'arguments must contain only "record_id", copied exactly from the input. '
    "Return no explanation or Markdown."
)
CHECKLIST = (
    " Before selecting: inspect every required value for null; any null requires request_info. "
    "Otherwise evaluate the complete policy, including all/any, inclusive boundaries, "
    "and conversion to seconds. Do not let one favorable condition stand in for all conditions. "
    "Perform these checks silently, then output only the JSON object."
)
CONDITIONS = ("base", "prompt", "constrained", "lora", "lora_constrained")


def messages(task, condition):
    return [
        {"role": "system", "content": BASE + (CHECKLIST if condition == "prompt" else "")},
        {"role": "user", "content": user_message(task)},
    ]


def strict_parse(text, task):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    try:
        obj = json.loads(text, object_pairs_hook=unique_keys)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"tool", "arguments"}:
        return None
    if not isinstance(obj["tool"], str) or obj["tool"] not in TOOLS:
        return None
    if obj["arguments"] != {"record_id": task["id"]}:
        return None
    return obj


def score(text, task):
    obj = strict_parse(text, task)
    # Diagnostic only: bounded removal of one Markdown fence, not a repaired primary score.
    fence = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", text, re.DOTALL)
    diagnostic = strict_parse(fence.group(1), task) if fence else obj
    gold = action(task, expected(task))
    return {
        "schema_valid": obj is not None,
        "strict_correct": obj == gold,
        "diagnostic_valid": diagnostic is not None,
        "diagnostic_correct": diagnostic == gold,
        "selected_tool": obj["tool"] if obj else None,
        "diagnostic_tool": diagnostic["tool"] if diagnostic else None,
    }


class CatalogConstraint:
    """A trie over all three legal tool calls, independent of the correct decision."""

    def __init__(self, tokenizer, task, input_length):
        self.input_length = input_length
        self.eos = tokenizer.eos_token_id
        self.sequences = [tokenizer.encode(x, add_special_tokens=False) for x in candidates(task)]
        self.next_tokens = {}
        for sequence in self.sequences:
            for i, token in enumerate(sequence + [self.eos]):
                self.next_tokens.setdefault(tuple(sequence[:i]), set()).add(token)

    def __call__(self, batch_id, input_ids):
        prefix = tuple(input_ids.tolist()[self.input_length :])
        allowed = self.next_tokens.get(prefix)
        if not allowed:
            raise ValueError("generation left catalog trie")
        return sorted(allowed)


def completion_labels(prompt_ids, answer_ids):
    if not prompt_ids or not answer_ids:
        raise ValueError("empty training segment")
    return prompt_ids + answer_ids, [-100] * len(prompt_ids) + answer_ids
