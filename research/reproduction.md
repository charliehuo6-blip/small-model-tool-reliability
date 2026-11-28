# Reproduction

Use Python 3.11+ from the repository root. Set `PYTHONPATH=src`:

```sh
export PYTHONPATH=src
```

PowerShell equivalent: `$env:PYTHONPATH = "src"`.

## CPU checks without downloads

```sh
python -m unittest discover -s tests -v
python scripts/audit.py
python scripts/audit_schema_control.py
python scripts/report.py --check
```

These commands use the standard library and archived records; they do not regenerate
model outputs. To render the optional figures, use an environment with Matplotlib
and run `python scripts/report.py --plot`.

The task bank can be regenerated with `tool_reliability.tasks.build_bank()` and
compared to `data/tasks.json`. The freeze command intentionally refuses to replace
an existing protocol. Source fingerprints use the canonical JSON digest of source
text with normalized line endings; they are consistency checks, not signatures.

## Local training and evaluation

The recorded run uses the existing local Qwen2.5-1.5B-Instruct snapshot
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, with Torch/Transformers/PEFT versions
recorded in `experiments/local-v1/runtime.json`. Check base-file hashes before
comparing outputs. No implicit model downloads occur.

```sh
python -m tool_reliability.run --model /path/to/model/snapshot --adapter checkpoints/reproduction --output experiments/local/reproduction
python scripts/audit.py --run experiments/local/reproduction
python scripts/verify_tokens.py --model /path/to/model/snapshot --adapter checkpoints/reproduction --run experiments/local/reproduction
```

The adapter and output directories must not already exist. The runner never overwrites
an earlier run. This protocol requires CUDA BF16; the recorded workstation has an RTX
3060 Laptop GPU with 6 GB VRAM. No training framework downloads, paid endpoints or
cloud compute are required when the pinned model and dependencies are already installed.
Different library versions and GPU kernels can change results; identical reproduction
across platforms is not promised by a fixed seed.

The supplemental control is implemented in `scripts/schema_control.py`. It has its
own frozen protocol and refuses to overwrite `experiments/schema-control-v1`.
Run it in a fresh checkout with that output folder moved aside, using
`python scripts/schema_control.py --model /path/to/model/snapshot`. Do not rerun
`--freeze` over the published protocol. See [control rationale](schema-control.md).

## Use the trained artifact

Download the adapter ZIP from the release, verify its checksum, and extract it locally.
It contains only PEFT adapter weights, configuration and a model card, not base weights.

```sh
python scripts/predict.py --model /path/to/model/snapshot --adapter /path/to/extracted/adapter --task examples/task.json --condition lora_constrained
```

Use `--condition base`, `prompt`, or `constrained` without an adapter for base-model
comparisons. This demonstration returns a tool call; it does not execute external
actions. Tasks must follow the schema illustrated in `examples/task.json` and the
supported policy families in `src/tool_reliability/tasks.py`.

## Reading the evidence

- `data/tasks.json`: train, development and four test partitions, including reference labels.
- `experiments/protocol.json`: frozen settings, fingerprints and overlap counts.
- `training_tokens.json`: prompt/completion tokens and exact loss masks.
- `training.jsonl`: example order, step loss and pre-clipping gradient norm.
- `training_audit.json`: base/adapter hashes, changed tensors and checkpoint verification.
- `predictions.jsonl`: all five matched conditions, prompts, tokens, outputs and scores.
- `reports/`: reconstructed counts, paired gains/regressions, examples and audits.

Prompt text intentionally contains the task's public policy, not its reference answer.
The constrained decoder uses every legal operation and the public identifier only.
Model and experiment records are necessary for reproducibility and remain intact.
