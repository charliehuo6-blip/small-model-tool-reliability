"""Create an immutable pre-run bank and protocol. No model execution."""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .protocol import CONDITIONS
from .tasks import build_bank, digest, semantic_signature


def write(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def main():
    target = Path("experiments/protocol.json")
    if target.exists():
        raise FileExistsError("protocol already frozen")
    bank = build_bank()
    write(Path("data/tasks.json"), bank)
    signatures = {semantic_signature(t) for t in bank["train"]}
    source = Path(__file__).parent
    config = {
        "schema": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task_digest": digest(bank),
        "conditions": list(CONDITIONS),
        "counts": {s: len(t) for s, t in bank.items()},
        "label_counts": {
            s: dict(Counter(t["answer"]["tool"] for t in ts)) for s, ts in bank.items()
        },
        "semantic_overlap_with_train": {
            s: sum(semantic_signature(t) in signatures for t in ts) for s, ts in bank.items()
        },
        "overlap_scope": (
            "facts and policy parameters excluding record ID; repeated Boolean truths are intentional"
        ),
        "sources": {
            p.name: digest(p.read_text(encoding="utf-8")) for p in sorted(source.glob("*.py"))
        },
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "training": {
            "seed": 42,
            "epochs": 2,
            "micro_batch": 1,
            "accumulation": 8,
            "learning_rate": 0.0002,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "lora_rank": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
            "max_sequence_tokens": 512,
        },
        "generation": {"do_sample": False, "max_new_tokens": 96, "seed": 42},
        "selection": "fixed final checkpoint; no development/test-based selection or prompt tuning",
        "primary": "strict exact tool-call correctness by split; schema validity separately",
        "secondary": (
            "bounded fence diagnostic, paired discordances, generation latency and allocated VRAM"
        ),
        "limits": (
            "synthetic tasks; one training seed; finite three-call output catalog; no production claims"
        ),
    }
    write(target, config)
    print(
        json.dumps(
            {"counts": config["counts"], "semantic_overlap": config["semantic_overlap_with_train"]}
        )
    )


if __name__ == "__main__":
    main()
