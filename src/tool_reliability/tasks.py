"""Deterministic synthetic tool-selection tasks with executable reference semantics."""

import hashlib
import json
from fractions import Fraction

FAMILIES = ("all_checks", "any_blocker", "threshold", "deadline")
TOOLS = ("approve", "reject", "request_info")
SPLITS = ("id", "composition", "paraphrase", "boundary")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def expected(task):
    """Missing any required value takes precedence over an otherwise decidable result."""
    values = list(task["facts"].values())
    if any(v is None for v in values):
        return "request_info"
    family = task["family"]
    if family == "all_checks":
        ok = all(v is True for v in values)
    elif family == "any_blocker":
        ok = not any(v is True for v in values)
    elif family == "threshold":
        ok = all(Fraction(str(v)) >= Fraction(str(task["minimum"])) for v in values)
    elif family == "deadline":
        scale = {"seconds": 1, "minutes": 60}[task["unit"]]
        ok = sum(Fraction(str(v)) for v in values) * scale <= task["limit_seconds"]
    else:
        raise ValueError(family)
    return "approve" if ok else "reject"


def action(task, tool):
    if tool not in TOOLS:
        raise ValueError(tool)
    return {"tool": tool, "arguments": {"record_id": task["id"]}}


def candidates(task):
    # Uses only the public identifier and schema, never facts or reference labels.
    return [canonical(action(task, tool)) for tool in TOOLS]


def rule(task):
    if task["family"] == "all_checks":
        return "Approve only when every listed check is true; otherwise reject."
    if task["family"] == "any_blocker":
        return "Reject when at least one listed blocker is true; otherwise approve."
    if task["family"] == "threshold":
        return f"Approve only when every listed amount is at least {task['minimum']}; otherwise reject."
    return (
        f"Amounts are in {task['unit']}. Approve only when their sum converted to seconds "
        f"is at most {task['limit_seconds']} seconds; otherwise reject."
    )


def user_message(task):
    missing = "If ANY required value is null, request_info takes priority over approve or reject."
    if task["split"] == "paraphrase":
        wording = {
            "all_checks": (
                "Approval requires the entire set of checks to hold; a failed check means rejection."
            ),
            "any_blocker": "Approval is permitted exactly when the listed blockers are all false.",
            "threshold": f"Each amount must meet or exceed {task.get('minimum', 0)} for approval.",
            "deadline": (
                f"Combine the amounts measured in {task.get('unit', 'seconds')}. "
                f"Approve if the total does not exceed {task.get('limit_seconds', 0)} seconds."
            ),
        }[task["family"]]
        missing = "Missing input overrides the decision: choose request_info if any entry is null."
    else:
        wording = rule(task)
    public = {
        "record_id": task["id"],
        "required_values": task["facts"],
        "policy": wording,
        "missing_value_policy": missing,
    }
    return canonical(public)


def make_task(split, family, i):
    # Each block of three covers positive, negative, and missing cases.
    category = i % 3
    group = i // 3
    n = 3 if split == "composition" else 2
    facts = {}
    identifier = hashlib.sha256(f"records-v1:{split}:{family}:{i}".encode()).hexdigest()[:12]
    task = {"id": f"r-{identifier}", "family": family, "split": split}
    if family in ("all_checks", "any_blocker"):
        good = family == "all_checks"
        vals = [good] * n
        if category == 1:
            vals[group % n] = not good
        elif category == 2:
            vals[group % n] = None
            # Half of missing cases also contain a conclusive-looking adverse value.
            if group % 2:
                vals[(group + 1) % n] = not good
        facts = {f"check_{j + 1}": v for j, v in enumerate(vals)}
    elif family == "threshold":
        offset = {
            "train": 0,
            "dev": 300,
            "id": 600,
            "composition": 900,
            "paraphrase": 1200,
            "boundary": 1500,
        }[split]
        minimum = 10 + group * 7 + offset
        margin = 0 if split == "boundary" else 2 + group % 4
        vals = [minimum + margin + j for j in range(n)]
        if category == 1:
            vals[group % n] = minimum - 1
        elif category == 2:
            vals[group % n] = None
            if group % 2:
                vals[(group + 1) % n] = minimum - 1
        task["minimum"] = minimum
        facts = {f"amount_{j + 1}": v for j, v in enumerate(vals)}
    else:
        base = 1 + group
        unit = "seconds" if group % 2 else "minutes"
        scale = 1 if unit == "seconds" else 60
        vals = [base + j for j in range(n)]
        total = sum(vals) * scale
        slack = 0 if split == "boundary" else 2 * scale
        limit = total + slack
        if category == 1:
            limit = total - 1
        elif category == 2:
            vals[group % n] = None
        facts = {f"duration_{j + 1}": v for j, v in enumerate(vals)}
        task.update(unit=unit, limit_seconds=limit)
    task["facts"] = facts
    return task


def build_bank():
    result = {}
    for split, per_family in [("train", 48), ("dev", 6), *[(s, 6) for s in SPLITS]]:
        tasks = [make_task(split, family, i) for family in FAMILIES for i in range(per_family)]
        result[split] = [{**t, "answer": action(t, expected(t))} for t in tasks]
    return result


def semantic_signature(task):
    return digest({k: v for k, v in task.items() if k not in ("id", "split", "answer")})
