"""Post hoc baseline for the archived local-v1 LoRA run. No model inference."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

from tool_reliability.protocol import messages, score
from tool_reliability.tasks import (
    FAMILIES,
    SPLITS,
    TOOLS,
    action,
    canonical,
    digest,
    expected,
    semantic_signature,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/simple-baseline.md"


def baseline(record_id, required_values):
    """Read only the public ID and missingness. Ignore the substantive policy."""
    tool = "request_info" if any(v is None for v in required_values.values()) else "approve"
    return canonical({"tool": tool, "arguments": {"record_id": record_id}})


class Pair(NamedTuple):
    family: str
    signature: str
    seen: bool
    gold: str
    rule: bool
    lora: bool
    selected: str | None


def compare(bank, predictions):
    tasks = {}
    for split, group in bank.items():
        for task in group:
            key = task["id"]
            if key in tasks or task["split"] != split:
                raise ValueError(f"Duplicate or misplaced task {key}")
            if task["answer"] != action(task, expected(task)):
                raise ValueError(f"Label mismatch for {key}")
            tasks[key] = task

    train = {semantic_signature(t) for t in bank["train"]}
    pending = {k for k, t in tasks.items() if t["split"] in ("dev", *SPLITS)}
    pairs = []
    for pred in predictions:
        if pred["condition"] != "lora":
            continue
        key = pred["task_id"]
        if key not in pending:
            raise ValueError(f"Unexpected or duplicate LoRA prediction for {key}")
        pending.remove(key)
        task = tasks[key]
        if (pred["split"], pred["family"]) != (task["split"], task["family"]):
            raise ValueError(f"Metadata mismatch for {key}")
        if pred["messages"] != messages(task, "lora"):
            raise ValueError(f"Prompt mismatch for {key}")
        grade = score(pred["text"], task)
        if grade != pred["grade"]:
            raise ValueError(f"Stored score mismatch for {key}")
        if task["split"] == "dev":
            continue
        public = json.loads(pred["messages"][-1]["content"])
        call = baseline(public["record_id"], public["required_values"])
        signature = semantic_signature(task)
        pairs.append(
            Pair(
                task["family"],
                signature,
                signature in train,
                task["answer"]["tool"],
                score(call, task)["strict_correct"],
                grade["strict_correct"],
                grade["selected_tool"],
            )
        )
    if pending:
        raise ValueError(f"Missing LoRA predictions for {len(pending)} records")
    return pairs


def archived_pairs():
    bank = json.loads((ROOT / "data/tasks.json").read_bytes())
    protocol = json.loads((ROOT / "experiments/protocol.json").read_bytes())
    if digest(bank) != protocol["task_digest"]:
        raise ValueError("Task bank differs from the frozen protocol")
    path = ROOT / "experiments/local-v1/predictions.jsonl"
    with path.open(encoding="utf-8") as stream:
        return compare(bank, (json.loads(line) for line in stream))


def counts(rows):
    """N, rule and LoRA successes, exclusive wins, joint successes, joint failures."""
    both = sum(p.rule and p.lora for p in rows)
    rule = sum(p.rule for p in rows)
    lora = sum(p.lora for p in rows)
    return len(rows), rule, lora, lora - both, rule - both, both, len(rows) - rule - lora + both


def tables(rows):
    lines = [
        "| Test records | N | Rule correct | LoRA correct | LoRA only | Rule only | Both correct | Both wrong |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    groups = [
        ("All", rows),
        ("Pattern in training", [p for p in rows if p.seen]),
        ("Pattern absent from training", [p for p in rows if not p.seen]),
    ]
    groups.extend((name, [p for p in rows if p.gold == name]) for name in TOOLS)
    for name, group in groups:
        lines.append(f"| {name} | " + " | ".join(map(str, counts(group))) + " |")

    lines += [
        "",
        "| When rejection was required | Correct LoRA rejections | Incorrect LoRA approvals |",
        "|---|---:|---:|",
    ]
    for family in FAMILIES:
        cases = [p for p in rows if p.family == family and p.gold == "reject"]
        rejected = sum(p.lora for p in cases)
        approved = sum(p.selected == "approve" for p in cases)
        lines.append(f"| {family} | {rejected}/{len(cases)} | {approved}/{len(cases)} |")
    return "\n".join(lines)


def table_lines(markdown):
    return [line for line in markdown.splitlines() if line.startswith("|")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify both published tables")
    args = parser.parse_args()
    result = tables(archived_pairs())
    if args.check:
        published = REPORT.read_text(encoding="utf-8")
        if table_lines(result) != table_lines(published):
            raise SystemExit("Published baseline tables differ from the archived records")
        print("Both baseline tables match the archived records.")
    else:
        print(result)
