"""Supplemental developer-informed schema prompt control, frozen before test inspection."""

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from tool_reliability.freeze import write
from tool_reliability.protocol import BASE, CHECKLIST, score
from tool_reliability.tasks import SPLITS, candidates, digest, user_message

SCHEMA_INSTRUCTION = (
    " arguments must be a nested JSON object, never a quoted JSON string. "
    "The following are ALL legal outputs for this record; select the one justified by its policy. "
    "Do not select based on list position.\n"
)


def control_messages(task):
    return [
        {
            "role": "system",
            "content": BASE + CHECKLIST + SCHEMA_INSTRUCTION + "\n".join(candidates(task)),
        },
        {"role": "user", "content": user_message(task)},
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    path = Path("experiments/schema-control-protocol.json")
    bank = json.loads(Path("data/tasks.json").read_text())
    if args.freeze:
        if path.exists():
            raise FileExistsError(path)
        write(
            path,
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "condition": "schema_prompt",
                "model": "frozen base, no adapter",
                "reason": "development output encoded arguments as a JSON string; add an explicit legal-output prompt control",
                "observed_example": "first development all_checks task; no held-out prediction inspected before this addition",
                "selection": "one fixed supplemental prompt; no test-based tuning",
                "task_digest": digest(bank),
                "script_digest": digest(Path(__file__).read_text(encoding="utf-8")),
                "system_prefix": BASE + CHECKLIST + SCHEMA_INSTRUCTION,
                "choices": "all three calls generated from public ID and schema, not labels",
                "do_sample": False,
                "max_new_tokens": 96,
            },
        )
        print(path)
        return
    if args.model is None:
        parser.error("--model is required to run")
    protocol = json.loads(path.read_text())
    assert digest(bank) == protocol["task_digest"]
    assert digest(Path(__file__).read_text(encoding="utf-8")) == protocol["script_digest"]
    folder = Path("experiments/schema-control-v1")
    folder.mkdir(exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()
    primary = json.loads(Path("experiments/local-v1/runtime.json").read_text())
    for name, expected in primary["model_files_sha256"].items():
        with (args.model / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    runtime = {
        "status": "running",
        "protocol_digest": digest(protocol),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_files_sha256": primary["model_files_sha256"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(),
        "dtype": "bfloat16",
        "attention": "sdpa",
    }
    write(folder / "runtime.json", runtime)
    tasks = [t for split in ("dev", *SPLITS) for t in bank[split]]
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for index, task in enumerate(tasks):
            ms = control_messages(task)
            prompt = tokenizer.apply_chat_template(ms, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=96,
                    pad_token_id=tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            tokens = output[0, inputs.input_ids.shape[1] :].tolist()
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            row = {
                "task_id": task["id"],
                "split": task["split"],
                "family": task["family"],
                "condition": "schema_prompt",
                "messages": ms,
                "prompt_ids": inputs.input_ids[0].tolist(),
                "output_ids": tokens,
                "text": text,
                "grade": score(text, task),
                "generation_ms": elapsed,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "ended_with_eos": bool(tokens and tokens[-1] == tokenizer.eos_token_id),
            }
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(f"schema control {index + 1}/{len(tasks)}", flush=True)
    runtime.update(
        status="completed",
        predictions=len(tasks),
        completed_utc=datetime.now(timezone.utc).isoformat(),
    )
    write(folder / "runtime.json", runtime)


if __name__ == "__main__":
    main()
