"""Offline local LoRA training and paired evaluation with a frozen protocol."""

import argparse
import contextlib
import hashlib
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from .freeze import write
from .protocol import CatalogConstraint, completion_labels, messages, score
from .tasks import SPLITS, canonical, digest


def source_check(protocol):
    for name, value in protocol["sources"].items():
        if digest((Path(__file__).parent / name).read_text(encoding="utf-8")) != value:
            raise ValueError("frozen source drift: " + name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("experiments/local-v1"))
    args = parser.parse_args()
    protocol = json.loads(Path("experiments/protocol.json").read_text())
    bank = json.loads(Path("data/tasks.json").read_text())
    source_check(protocol)
    if digest(bank) != protocol["task_digest"]:
        raise ValueError("task bank drift")
    if args.output.exists() or args.adapter.exists():
        raise FileExistsError("refusing to overwrite an earlier run or checkpoint")
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        if not (args.model / name).is_file():
            raise ValueError("missing local model file: " + name)
    args.output.mkdir(parents=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import peft
    import torch
    import transformers
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("this run requires local CUDA with BF16 support")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    random.seed(42)
    hashes = {}
    for path in sorted(args.model.iterdir()):
        if path.suffix in (".json", ".safetensors") and path.name != "download_manifest.json":
            with path.open("rb") as stream:
                hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    runtime = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "loading",
        "protocol_digest": digest(protocol),
        "model_files_sha256": hashes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "dtype": "bfloat16",
        "attention": "sdpa",
    }
    write(args.output / "runtime.json", runtime)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    cfg = protocol["training"]
    model = get_peft_model(
        base,
        LoraConfig(
            r=cfg["lora_rank"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=cfg["target_modules"],
            task_type="CAUSAL_LM",
        ),
    )

    def tensor_hash(tensor):
        return hashlib.sha256(
            tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        ).hexdigest()

    def frozen_hash():
        h = hashlib.sha256()
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                h.update(name.encode())
                h.update(tensor_hash(parameter).encode())
        return h.hexdigest()

    initial_adapter = {n: tensor_hash(t) for n, t in get_peft_model_state_dict(model).items()}
    base_before = frozen_hash()
    records = []
    for task in bank["train"]:
        prompt = tokenizer.apply_chat_template(
            messages(task, "base"), tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        answer_ids = tokenizer.encode(canonical(task["answer"]), add_special_tokens=False)
        answer_ids.append(tokenizer.eos_token_id)
        ids, labels = completion_labels(prompt_ids, answer_ids)
        if len(ids) > cfg["max_sequence_tokens"]:
            raise ValueError("training sequence exceeds frozen limit")
        records.append(
            {
                "id": task["id"],
                "prompt_ids": prompt_ids,
                "answer_ids": answer_ids,
                "input_ids": ids,
                "labels": labels,
            }
        )
    write(args.output / "training_tokens.json", records)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    training_started = time.perf_counter()
    logs, order = [], []
    for epoch in range(cfg["epochs"]):
        indices = list(range(len(records)))
        random.Random(cfg["seed"] + epoch).shuffle(indices)
        order.extend(indices)
    if len(order) % cfg["accumulation"]:
        raise ValueError("partial accumulation group is not part of the protocol")
    losses, ids_in_step = [], []
    with (args.output / "training.jsonl").open("w", encoding="utf-8") as stream:
        for i, index in enumerate(order):
            record = records[index]
            inputs = torch.tensor([record["input_ids"]], device="cuda")
            labels = torch.tensor([record["labels"]], device="cuda")
            loss = model(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=labels
            ).loss
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")
            (loss / cfg["accumulation"]).backward()
            losses.append(float(loss.detach()))
            ids_in_step.append(record["id"])
            if (i + 1) % cfg["accumulation"] == 0:
                norm = torch.nn.utils.clip_grad_norm_(parameters, cfg["max_grad_norm"])
                if not torch.isfinite(norm):
                    raise ValueError("non-finite gradient")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                row = {
                    "step": len(logs) + 1,
                    "task_ids": ids_in_step,
                    "mean_loss": sum(losses) / len(losses),
                    "preclip_grad_norm": float(norm),
                    "elapsed_seconds": time.perf_counter() - training_started,
                }
                logs.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(f"train step {row['step']}: loss={row['mean_loss']:.4f}", flush=True)
                losses, ids_in_step = [], []
    train_peak = torch.cuda.max_memory_allocated()
    training_seconds = time.perf_counter() - training_started
    base_after = frozen_hash()
    if base_before != base_after:
        raise ValueError("frozen base parameters changed")
    model.save_pretrained(args.adapter)
    # Remove the machine-specific source directory from the distributable adapter config.
    adapter_config = json.loads((args.adapter / "adapter_config.json").read_text())
    adapter_config["base_model_name_or_path"] = protocol["model"]
    write(args.adapter / "adapter_config.json", adapter_config)
    (args.adapter / "README.md").write_text(
        "---\nbase_model: Qwen/Qwen2.5-1.5B-Instruct\nlicense: apache-2.0\n"
        "library_name: peft\n---\n\n# Local tool-selection adapter\n\n"
        "Rank-8 LoRA on q_proj and v_proj, trained for two epochs on 192 synthetic tasks.\n"
        "Use with the pinned base snapshot and prompts in small-model-tool-reliability.\n"
        "This adapter is an experimental artifact, not a production routing model.\n",
        encoding="utf-8",
    )
    final_state = get_peft_model_state_dict(model)
    final_hashes = {n: tensor_hash(t) for n, t in final_state.items()}
    loaded = load_file(args.adapter / "adapter_model.safetensors")
    if set(loaded) != set(final_state) or any(
        tensor_hash(loaded[n]) != final_hashes[n] for n in loaded
    ):
        raise ValueError("saved adapter differs from trained state")
    set_peft_model_state_dict(model, loaded)
    if {n: tensor_hash(t) for n, t in get_peft_model_state_dict(model).items()} != final_hashes:
        raise ValueError("adapter reload mismatch")
    adapter_hashes = {}
    for path in args.adapter.iterdir():
        if path.is_file():
            adapter_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    write(
        args.output / "training_audit.json",
        {
            "steps": len(logs),
            "examples_seen": len(order),
            "training_seconds": training_seconds,
            "peak_allocated_bytes": train_peak,
            "base_before": base_before,
            "base_after": base_after,
            "adapter_before": initial_adapter,
            "adapter_after": final_hashes,
            "changed_tensors": sum(initial_adapter[n] != final_hashes[n] for n in initial_adapter),
            "save_reload_exact": True,
            "adapter_files_sha256": adapter_hashes,
        },
    )
    del optimizer, loaded, final_state
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    torch.cuda.empty_cache()
    runtime["status"] = "evaluating"
    write(args.output / "runtime.json", runtime)
    evaluation = [t for split in ("dev", *SPLITS) for t in bank[split]]
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for index, task in enumerate(evaluation):
            conditions = protocol["conditions"]
            shift = index % len(conditions)
            for condition in conditions[shift:] + conditions[:shift]:
                adapted = condition.startswith("lora")
                constrained = condition in ("constrained", "lora_constrained")
                with contextlib.nullcontext() if adapted else model.disable_adapter():
                    prompt = tokenizer.apply_chat_template(
                        messages(task, condition), tokenize=False, add_generation_prompt=True
                    )
                    encoded = tokenizer(prompt, return_tensors="pt").to("cuda")
                    constraint = (
                        CatalogConstraint(tokenizer, task, encoded.input_ids.shape[1])
                        if constrained
                        else None
                    )
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    with torch.inference_mode():
                        output = model.generate(
                            **encoded,
                            do_sample=False,
                            max_new_tokens=protocol["generation"]["max_new_tokens"],
                            pad_token_id=tokenizer.eos_token_id,
                            prefix_allowed_tokens_fn=constraint,
                        )
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - started) * 1000
                    tokens = output[0, encoded.input_ids.shape[1] :].tolist()
                    text = tokenizer.decode(tokens, skip_special_tokens=True)
                    row = {
                        "task_id": task["id"],
                        "split": task["split"],
                        "family": task["family"],
                        "condition": condition,
                        "messages": messages(task, condition),
                        "prompt_ids": encoded.input_ids[0].tolist(),
                        "output_ids": tokens,
                        "text": text,
                        "grade": score(text, task),
                        "generation_ms": elapsed,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "ended_with_eos": bool(tokens and tokens[-1] == tokenizer.eos_token_id),
                    }
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
            print(f"evaluation {index + 1}/{len(evaluation)} ({task['split']})", flush=True)
    runtime.update(
        status="completed",
        predictions=len(evaluation) * len(protocol["conditions"]),
        completed_utc=datetime.now(timezone.utc).isoformat(),
    )
    write(args.output / "runtime.json", runtime)


if __name__ == "__main__":
    main()
