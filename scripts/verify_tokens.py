"""Offline verification of saved model files, prompts, masks, outputs and catalog paths."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from schema_control import control_messages

from tool_reliability.protocol import CatalogConstraint, messages
from tool_reliability.tasks import canonical

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--adapter", type=Path, required=True)
parser.add_argument("--run", type=Path, default=Path("experiments/local-v1"))
parser.add_argument("--output", type=Path)
args = parser.parse_args()
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

runtime = json.loads((args.run / "runtime.json").read_text())
training = json.loads((args.run / "training_audit.json").read_text())
for name, expected in runtime["model_files_sha256"].items():
    with (args.model / name).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
for name, expected in training["adapter_files_sha256"].items():
    assert hashlib.sha256((args.adapter / name).read_bytes()).hexdigest() == expected
state = load_file(args.adapter / "adapter_model.safetensors")
for name, value in state.items():
    raw = value.contiguous().view(torch.uint8).numpy().tobytes()
    assert hashlib.sha256(raw).hexdigest() == training["adapter_after"][name]
bank = json.loads(Path("data/tasks.json").read_text())
tasks = {t["id"]: t for ts in bank.values() for t in ts}
tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
records = json.loads((args.run / "training_tokens.json").read_text())
for row in records:
    task = tasks[row["id"]]
    prompt = tokenizer.apply_chat_template(
        messages(task, "base"), tokenize=False, add_generation_prompt=True
    )
    assert tokenizer.encode(prompt, add_special_tokens=False) == row["prompt_ids"]
    assert (
        tokenizer.encode(canonical(task["answer"]), add_special_tokens=False)
        + [tokenizer.eos_token_id]
        == row["answer_ids"]
    )
predictions = [json.loads(s) for s in (args.run / "predictions.jsonl").read_text().splitlines()]
checked_paths = 0
for row in predictions:
    task = tasks[row["task_id"]]
    assert messages(task, row["condition"]) == row["messages"]
    prompt = tokenizer.apply_chat_template(
        row["messages"], tokenize=False, add_generation_prompt=True
    )
    assert tokenizer(prompt)["input_ids"] == row["prompt_ids"]
    assert tokenizer.decode(row["output_ids"], skip_special_tokens=True) == row["text"]
    if row["condition"] in ("constrained", "lora_constrained"):
        constraint = CatalogConstraint(tokenizer, task, 0)
        for i, token in enumerate(row["output_ids"]):
            assert token in constraint.next_tokens[tuple(row["output_ids"][:i])]
        checked_paths += 1
supplemental_path = Path("experiments/schema-control-v1/predictions.jsonl")
supplemental = [json.loads(s) for s in supplemental_path.read_text().splitlines()]
for row in supplemental:
    assert row["messages"] == control_messages(tasks[row["task_id"]])
    prompt = tokenizer.apply_chat_template(
        row["messages"], tokenize=False, add_generation_prompt=True
    )
    assert tokenizer(prompt)["input_ids"] == row["prompt_ids"]
    assert tokenizer.decode(row["output_ids"], skip_special_tokens=True) == row["text"]
result = {
    "training_records": len(records),
    "prediction_records": len(predictions),
    "supplemental_prediction_records": len(supplemental),
    "catalog_paths_checked": checked_paths,
    "adapter_tensors_checked": len(state),
    "model_file_hashes_match": True,
    "tokenization_and_decoding_match": True,
    "scope": "record consistency; not independent attestation of generation",
}
text = json.dumps(result, indent=2) + "\n"
if args.output:
    args.output.write_text(text, encoding="utf-8")
print(text)
