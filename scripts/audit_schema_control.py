"""Audit the supplemental schema prompt without silently mixing it into the primary design."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from audit import parse, reference
from schema_control import control_messages

from tool_reliability.tasks import digest


def audit_control():
    protocol = json.loads(Path("experiments/schema-control-protocol.json").read_text())
    assert protocol["script_digest"] == digest(
        Path("scripts/schema_control.py").read_text(encoding="utf-8")
    )
    bank = json.loads(Path("data/tasks.json").read_text())
    assert digest(bank) == protocol["task_digest"]
    task_by_id = {t["id"]: t for split, ts in bank.items() if split != "train" for t in ts}
    snapshot = json.loads(Path("experiments/schema-control-development-snapshot.json").read_text())
    prefix = Path("experiments/local-v1/predictions.jsonl").read_bytes()[
        : snapshot["primary_prefix_bytes"]
    ]
    assert hashlib.sha256(prefix).hexdigest() == snapshot["primary_prefix_sha256"]
    prefix_rows = [json.loads(line) for line in prefix.splitlines()]
    assert len(prefix_rows) == snapshot["records"]
    assert dict(Counter(r["split"] for r in prefix_rows)) == snapshot["split_counts"]
    assert set(snapshot["split_counts"]) == {"dev"}
    folder = Path("experiments/schema-control-v1")
    runtime = json.loads((folder / "runtime.json").read_text())
    primary_runtime = json.loads(Path("experiments/local-v1/runtime.json").read_text())
    assert runtime["model_files_sha256"] == primary_runtime["model_files_sha256"]
    assert runtime["status"] == "completed"
    assert runtime["protocol_digest"] == digest(protocol)
    rows = [json.loads(s) for s in (folder / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == len(task_by_id) == runtime["predictions"]
    assert Counter(r["task_id"] for r in rows) == Counter(task_by_id.keys())
    for row in rows:
        task = task_by_id[row["task_id"]]
        assert row["condition"] == "schema_prompt"
        assert row["messages"] == control_messages(task)
        assert row["split"] == task["split"] and row["family"] == task["family"]
        strict = parse(row["text"], task)
        fence = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", row["text"], re.DOTALL)
        diagnostic = parse(fence.group(1), task) if fence else strict
        expected = reference(task)
        assert row["grade"] == {
            "schema_valid": strict is not None,
            "strict_correct": strict == expected,
            "diagnostic_valid": diagnostic is not None,
            "diagnostic_correct": diagnostic == expected,
            "selected_tool": strict["tool"] if strict else None,
            "diagnostic_tool": diagnostic["tool"] if diagnostic else None,
        }
    return rows


if __name__ == "__main__":
    rows = audit_control()
    print(json.dumps({"supplemental_predictions": len(rows), "audited": True}))
