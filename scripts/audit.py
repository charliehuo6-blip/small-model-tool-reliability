"""Independent CPU reconstruction of labels, training coverage, and published scores."""

import argparse
import json
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from tool_reliability.tasks import digest


def reference(task):
    facts = tuple(task["facts"].values())
    if None in facts:
        decision = "request_info"
    else:
        family = task["family"]
        if family == "all_checks":
            positive = False not in facts
        elif family == "any_blocker":
            positive = True not in facts
        elif family == "threshold":
            positive = min(map(lambda v: Fraction(str(v)), facts)) >= task["minimum"]
        elif family == "deadline":
            seconds = sum(Fraction(str(v)) for v in facts)
            if task["unit"] == "minutes":
                seconds *= 60
            positive = seconds <= task["limit_seconds"]
        else:
            raise ValueError("unknown family")
        decision = "approve" if positive else "reject"
    return {"tool": decision, "arguments": {"record_id": task["id"]}}


def parse(text, task):
    def pairs(items):
        keys = [key for key, _ in items]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate key")
        return dict(items)

    try:
        value = json.loads(text, object_pairs_hook=pairs)
    except (ValueError, TypeError):
        return None
    allowed = [
        {"tool": name, "arguments": {"record_id": task["id"]}}
        for name in ("approve", "reject", "request_info")
    ]
    return value if value in allowed else None


def audit(folder):
    protocol = json.loads(Path("experiments/protocol.json").read_text())
    bank = json.loads(Path("data/tasks.json").read_text())
    assert digest(bank) == protocol["task_digest"]
    for name, expected in protocol["sources"].items():
        assert digest((Path("src/tool_reliability") / name).read_text(encoding="utf-8")) == expected
    task_by_id = {t["id"]: t for tasks in bank.values() for t in tasks}
    assert len(task_by_id) == sum(len(ts) for ts in bank.values())
    for task in task_by_id.values():
        assert reference(task) == task["answer"]
    runtime = json.loads((folder / "runtime.json").read_text())
    assert runtime["status"] == "completed"
    assert runtime["protocol_digest"] == digest(protocol)
    tokens = json.loads((folder / "training_tokens.json").read_text())
    train_ids = [t["id"] for t in bank["train"]]
    assert [r["id"] for r in tokens] == train_ids
    for row in tokens:
        assert row["input_ids"] == row["prompt_ids"] + row["answer_ids"]
        assert row["labels"] == [-100] * len(row["prompt_ids"]) + row["answer_ids"]
        assert len(row["input_ids"]) <= protocol["training"]["max_sequence_tokens"]
    logs = [json.loads(s) for s in (folder / "training.jsonl").read_text().splitlines()]
    cfg = protocol["training"]
    scheduled = []
    for epoch in range(cfg["epochs"]):
        indices = list(range(len(train_ids)))
        random.Random(cfg["seed"] + epoch).shuffle(indices)
        scheduled.extend(train_ids[i] for i in indices)
    assert [i for row in logs for i in row["task_ids"]] == scheduled
    assert [r["step"] for r in logs] == list(range(1, len(logs) + 1))
    assert all(len(r["task_ids"]) == cfg["accumulation"] for r in logs)
    train = json.loads((folder / "training_audit.json").read_text())
    assert train["steps"] == len(logs)
    assert train["examples_seen"] == len(scheduled)
    assert train["base_before"] == train["base_after"]
    assert set(train["adapter_before"]) == set(train["adapter_after"])
    changed = sum(v != train["adapter_after"][k] for k, v in train["adapter_before"].items())
    assert changed == train["changed_tensors"] and changed > 0
    assert train["save_reload_exact"]
    predictions = [json.loads(s) for s in (folder / "predictions.jsonl").read_text().splitlines()]
    eval_ids = set(task_by_id) - set(train_ids)
    coverage = Counter((p["task_id"], p["condition"]) for p in predictions)
    assert set(coverage) == {(t, c) for t in eval_ids for c in protocol["conditions"]}
    assert all(n == 1 for n in coverage.values())
    assert runtime["predictions"] == len(predictions)
    for prediction in predictions:
        task = task_by_id[prediction["task_id"]]
        assert prediction["split"] == task["split"]
        assert prediction["family"] == task["family"]
        strict = parse(prediction["text"], task)
        fence = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", prediction["text"], re.DOTALL)
        diagnostic = parse(fence.group(1), task) if fence else strict
        gold = reference(task)
        grade = {
            "schema_valid": strict is not None,
            "strict_correct": strict == gold,
            "diagnostic_valid": diagnostic is not None,
            "diagnostic_correct": diagnostic == gold,
            "selected_tool": strict["tool"] if strict else None,
            "diagnostic_tool": diagnostic["tool"] if diagnostic else None,
        }
        assert prediction["grade"] == grade
        if prediction["condition"] in ("constrained", "lora_constrained"):
            assert strict is not None
        assert len(prediction["output_ids"]) <= protocol["generation"]["max_new_tokens"]
        assert prediction["generation_ms"] > 0
    return {
        "training_examples": len(tokens),
        "optimizer_steps": len(logs),
        "changed_adapter_tensors": changed,
        "frozen_base_unchanged": True,
        "dev_predictions": sum(p["split"] == "dev" for p in predictions),
        "test_predictions": sum(p["split"] != "dev" for p in predictions),
        "independent_labels_and_scores_match": True,
        "training_mask_and_schedule_match": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("experiments/local-v1"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.run)
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    print(output)
