"""Generate descriptive comparisons from audited records; no significance claims."""

import argparse
import json
import statistics
from pathlib import Path

from audit import audit
from audit_schema_control import audit_control

from tool_reliability.protocol import CONDITIONS
from tool_reliability.tasks import FAMILIES, SPLITS, TOOLS


def build(folder):
    verification = audit(folder)
    rows = [json.loads(s) for s in (folder / "predictions.jsonl").read_text().splitlines()]
    cells = []
    for split in ("dev", *SPLITS, "all_test"):
        for condition in CONDITIONS:
            group = [
                r
                for r in rows
                if r["condition"] == condition
                and (r["split"] != "dev" if split == "all_test" else r["split"] == split)
            ]
            cells.append(
                {
                    "split": split,
                    "condition": condition,
                    "n": len(group),
                    **{
                        name: sum(r["grade"][name] for r in group)
                        for name in (
                            "schema_valid",
                            "strict_correct",
                            "diagnostic_valid",
                            "diagnostic_correct",
                        )
                    },
                    "median_generation_ms": statistics.median(r["generation_ms"] for r in group),
                    "mean_output_tokens": statistics.mean(len(r["output_ids"]) for r in group),
                    "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in group),
                    "truncated": sum(not r["ended_with_eos"] for r in group),
                }
            )
    paired = []
    test = [r for r in rows if r["split"] != "dev"]
    base = {r["task_id"]: r for r in test if r["condition"] == "base"}
    for condition in CONDITIONS[1:]:
        own = [r for r in test if r["condition"] == condition]
        for metric in ("strict_correct", "diagnostic_correct"):
            paired.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "gains": sum(
                        r["grade"][metric] and not base[r["task_id"]]["grade"][metric] for r in own
                    ),
                    "regressions": sum(
                        not r["grade"][metric] and base[r["task_id"]]["grade"][metric] for r in own
                    ),
                }
            )
    families = []
    for condition in CONDITIONS:
        for family in FAMILIES:
            group = [r for r in test if r["condition"] == condition and r["family"] == family]
            families.append(
                {
                    "condition": condition,
                    "family": family,
                    "n": len(group),
                    "strict_correct": sum(r["grade"]["strict_correct"] for r in group),
                    "diagnostic_correct": sum(r["grade"]["diagnostic_correct"] for r in group),
                }
            )
    failures = []
    for condition in CONDITIONS:
        candidates = [
            r for r in test if r["condition"] == condition and not r["grade"]["strict_correct"]
        ]
        # Deterministic selection, not handpicked favorable examples.
        failures.extend(sorted(candidates, key=lambda r: r["task_id"])[:3])
    training = json.loads((folder / "training_audit.json").read_text())
    protocol = json.loads(Path("experiments/protocol.json").read_text())
    summary = {
        "verification": verification,
        "cells": cells,
        "paired": paired,
        "families": families,
        "failure_examples": failures,
    }
    lines = [
        "# Local experiment results",
        "",
        "Generated from independently audited records. Counts describe this frozen synthetic bank.",
        "",
        "## Test set: format and correct operation",
        "",
        "| Condition | Valid schema | Strict correct | Fence diagnostic correct | Median ms | Mean output tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cell in cells:
        if cell["split"] == "all_test":
            lines.append(
                f"| {cell['condition']} | {cell['schema_valid']}/{cell['n']} | "
                f"{cell['strict_correct']}/{cell['n']} | {cell['diagnostic_correct']}/{cell['n']} | "
                f"{cell['median_generation_ms']:.1f} | {cell['mean_output_tokens']:.1f} |"
            )
    lines += [
        "",
        "The diagnostic removes at most one enclosing Markdown JSON fence. It is not the",
        "primary score and does not change a chosen tool, identifier, or malformed arguments.",
        "",
        "## Strict correctness by split",
        "",
        "| Split | " + " | ".join(CONDITIONS) + " |",
        "|---|" + "---:|" * len(CONDITIONS),
    ]
    for split in ("dev", *SPLITS):
        group = [c for c in cells if c["split"] == split]
        lines.append(
            f"| {split} | " + " | ".join(f"{c['strict_correct']}/{c['n']}" for c in group) + " |"
        )
    lines += [
        "",
        "Development results were not used for checkpoint or hyperparameter selection.",
        "A development example motivated the separately reported supplemental prompt control.",
        "",
        "## Paired changes from base",
        "",
        "| Condition | Metric | Gains | Regressions |",
        "|---|---|---:|---:|",
    ]
    for row in paired:
        lines.append(
            f"| {row['condition']} | {row['metric']} | {row['gains']} | {row['regressions']} |"
        )
    lines += [
        "",
        "## Task families",
        "",
        "| Family | " + " | ".join(CONDITIONS) + " |",
        "|---|" + "---:|" * len(CONDITIONS),
    ]
    for family in FAMILIES:
        group = [c for c in families if c["family"] == family]
        lines.append(
            f"| {family} | " + " | ".join(f"{c['strict_correct']}/{c['n']}" for c in group) + " |"
        )
    lines += [
        "",
        "## Training and evidence",
        "",
        f"- {training['steps']} optimizer steps, {training['examples_seen']} example presentations.",
        f"- {training['changed_tensors']} adapter tensors changed; frozen base hashes match.",
        f"- Training took {training['training_seconds']:.1f} seconds; peak allocated GPU memory "
        f"was {training['peak_allocated_bytes'] / 1024**3:.3f} GiB.",
        "- Saved adapter tensors exactly matched in-memory tensors and survived state reload.",
        "- All prompts are masked out of the training loss; schedules contain only training IDs.",
        "- Per-call timing excludes model loading and training, includes constrained-decoder overhead,",
        "  and is a single-workstation observation rather than a deployment performance guarantee.",
        "",
        "## Overlap and interpretation",
        "",
        "Matching facts and policy parameters after removing identifiers and split labels:",
        "",
        "| Split | Fact patterns present in training |",
        "|---|---:|",
    ]
    for split in ("dev", *SPLITS):
        lines.append(
            f"| {split} | {protocol['semantic_overlap_with_train'][split]}/{protocol['counts'][split]} |"
        )
    lines += [
        "",
        "The composition split adds a third required value and has no matching training fact",
        "patterns. Other splits intentionally retain Boolean truth patterns and some numeric",
        "controls. Paraphrase changes wording; boundary introduces numeric equality cases while",
        "retaining Boolean controls. These are not four independent, entirely unseen benchmarks.",
        "",
        "A three-call catalog makes schema validity an enforced property in constrained conditions.",
        "It supplies a known record identifier and canonical serialization, not the correct tool.",
        "The tokenizer trie uses the public schema and identifier only. This is narrower than",
        "general JSON-schema decoding with arbitrary argument values.",
        "",
        "Single training seed, fixed checkpoint, small synthetic sample, no confidence or causal",
        "generalization claims. A higher strict score may reflect format repair; inspect the",
        "diagnostic scores and paired regressions before claiming better decision making.",
        "",
        "## Failure examples",
        "",
        "The first three strict failures per condition, sorted by opaque task ID, are stored in",
        "[summary.json](summary.json). Full inputs, reference labels and traces remain in",
        "[tasks](../data/tasks.json) and [predictions](../experiments/local-v1/predictions.jsonl).",
        "",
    ]
    supplemental = audit_control()
    supplemental_cells = []
    for split in ("dev", *SPLITS, "all_test"):
        group = [
            r
            for r in supplemental
            if (r["split"] != "dev" if split == "all_test" else r["split"] == split)
        ]
        supplemental_cells.append(
            {
                "split": split,
                "n": len(group),
                **{
                    name: sum(r["grade"][name] for r in group)
                    for name in ("schema_valid", "strict_correct", "diagnostic_correct")
                },
            }
        )
    summary["supplemental_schema_control"] = supplemental_cells
    lines += [
        "## Supplemental explicit-schema prompt",
        "",
        "The first development task exposed JSON-string arguments instead of a nested object.",
        "A single additional prompt was frozen while the available primary records were still",
        "development-only. It adds all three legal calls and an explicit nested-object instruction",
        "to the checklist. This is a development-informed control, not an original primary condition.",
        "",
        "| Split | Valid schema | Strict correct | Fence diagnostic correct |",
        "|---|---:|---:|---:|",
    ]
    for cell in supplemental_cells:
        lines.append(
            f"| {cell['split']} | {cell['schema_valid']}/{cell['n']} | "
            f"{cell['strict_correct']}/{cell['n']} | {cell['diagnostic_correct']}/{cell['n']} |"
        )
    lines += [
        "",
        "The prompt uses public IDs and all allowable choices; it never supplies a correct label.",
        "Its timing was measured in a separate pass, so compare correctness rather than attributing",
        "latency differences solely to the prompt. Its protocol, development-prefix evidence and",
        "raw outputs are retained separately.",
        "",
    ]
    schema_by_id = {r["task_id"]: r for r in supplemental if r["split"] != "dev"}
    comparisons = []
    lines += [
        "| Adapted condition vs schema prompt | Strict gains | Strict regressions |",
        "|---|---:|---:|",
    ]
    for condition in ("lora", "lora_constrained"):
        own = [r for r in test if r["condition"] == condition]
        gains = sum(
            r["grade"]["strict_correct"]
            and not schema_by_id[r["task_id"]]["grade"]["strict_correct"]
            for r in own
        )
        regressions = sum(
            not r["grade"]["strict_correct"]
            and schema_by_id[r["task_id"]]["grade"]["strict_correct"]
            for r in own
        )
        comparisons.append({"condition": condition, "gains": gains, "regressions": regressions})
        lines.append(f"| {condition} | {gains} | {regressions} |")
    summary["paired_against_schema_prompt"] = comparisons
    bank = json.loads(Path("data/tasks.json").read_text())
    gold = {task["id"]: task["answer"]["tool"] for tasks in bank.values() for task in tasks}
    confusion = []
    for condition in (*CONDITIONS, "schema_prompt"):
        source = supplemental if condition == "schema_prompt" else test
        own = [r for r in source if r["condition"] == condition and r["split"] != "dev"]
        for expected in TOOLS:
            group = [r for r in own if gold[r["task_id"]] == expected]
            confusion.append(
                {
                    "condition": condition,
                    "expected_tool": expected,
                    **{
                        selected or "invalid": sum(
                            r["grade"]["selected_tool"] == selected for r in group
                        )
                        for selected in (*TOOLS, None)
                    },
                }
            )
    summary["test_confusion"] = confusion
    lines += [
        "",
        "## Tool-selection confusion",
        "",
        "Each expected operation has 32 test records. Invalid serialization stays in its own",
        "column; no tool name is rescued from malformed output for this table.",
        "",
        "| Condition | Expected | approve | reject | request_info | Invalid |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in confusion:
        lines.append(
            f"| {row['condition']} | {row['expected_tool']} | {row['approve']} | "
            f"{row['reject']} | {row['request_info']} | {row['invalid']} |"
        )
    lines.append("")
    return summary, "\n".join(lines)


def plot(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = [c for c in summary["cells"] if c["split"] == "all_test"]
    control = next(c for c in summary["supplemental_schema_control"] if c["split"] == "all_test")
    cells.append({**control, "condition": "schema_prompt*"})
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    labels = [c["condition"].replace("_", "\n") for c in cells]
    for offset, metric, label, color in [
        (-0.2, "schema_valid", "Valid schema", "#94a3b8"),
        (0.2, "strict_correct", "Correct tool call", "#2563eb"),
    ]:
        bars = ax.bar(
            [i + offset for i in range(len(cells))],
            [100 * c[metric] / c["n"] for c in cells],
            width=0.38,
            label=label,
            color=color,
        )
        ax.bar_label(bars, labels=[f"{c[metric]}/{c['n']}" for c in cells], fontsize=9, padding=3)
    ax.set_xticks(range(len(cells)), labels)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Percent of 96 test tasks")
    ax.set_title("Legal output is not necessarily the correct operation")
    ax.axvline(4.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncols=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("* Supplemental prompt frozen after a development failure", fontsize=9, y=0.01)
    fig.savefig("reports/test-results.png", dpi=180, bbox_inches="tight")
    fig.savefig("reports/test-results.svg", bbox_inches="tight")
    svg = Path("reports/test-results.svg")
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("experiments/local-v1"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    summary, report = build(args.run)
    if args.check:
        assert json.loads(Path("reports/summary.json").read_text()) == summary
        assert Path("reports/results.md").read_text(encoding="utf-8") == report
        print("Report matches audited records")
    else:
        Path("reports/summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        Path("reports/results.md").write_text(report, encoding="utf-8")
    if args.plot:
        plot(summary)


if __name__ == "__main__":
    main()
