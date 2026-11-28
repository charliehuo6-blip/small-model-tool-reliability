"""Run one local decision; the reference answer is never provided to the model."""

import argparse
import json
import os
from pathlib import Path

from tool_reliability.protocol import CONDITIONS, CatalogConstraint, messages, strict_parse

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--adapter", type=Path)
parser.add_argument("--task", type=Path, required=True)
parser.add_argument("--condition", choices=CONDITIONS, default="lora_constrained")
args = parser.parse_args()
if args.condition.startswith("lora") and not args.adapter:
    parser.error("LoRA conditions require --adapter")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

task = json.loads(args.task.read_text(encoding="utf-8"))
torch.set_num_threads(4)
tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    args.model,
    local_files_only=True,
    dtype=torch.bfloat16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
)
if args.condition.startswith("lora"):
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
model.eval()
prompt = tokenizer.apply_chat_template(
    messages(task, args.condition), tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
constraint = (
    CatalogConstraint(tokenizer, task, inputs.input_ids.shape[1])
    if "constrained" in args.condition
    else None
)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=96,
        pad_token_id=tokenizer.eos_token_id,
        prefix_allowed_tokens_fn=constraint,
    )
text = tokenizer.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
print(json.dumps({"text": text, "schema_valid": strict_parse(text, task) is not None}, indent=2))
