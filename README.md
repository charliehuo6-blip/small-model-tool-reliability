# Small Model Tool Reliability

**A valid tool call can still choose the wrong operation. Which interventions actually help?**

A local Qwen2.5-1.5B study comparing a base prompt, a fixed decision checklist,
finite-catalog constrained decoding, completion-only LoRA training, and LoRA with
the same constraint. It separates JSON/schema validity from correct tool selection.

The complete experiment runs on one RTX 3060 Laptop GPU with 6 GB VRAM. No paid
API, hosted model, cloud training or remote experiment runner is used.

## Read the result

[Results and paired regressions](reports/results.md) · [Frozen protocol](research/protocol.md)
· [Failure analysis](research/failure-analysis.md) · [Reproduction](research/reproduction.md)

In a [post hoc comparison](reports/simple-baseline.md), a rule that requests
missing information and otherwise approves scored **64/96**. LoRA scored **65/96**.
It caught four rejections the rule missed and wrongly approved three incomplete records.

![Schema validity and correct operation](reports/test-results.png)

On the 96 test tasks, LoRA reaches **65/96 strict correctness (67.7%)**, compared
with **32/96** for the constrained base model and **30/96** for the supplemental
explicit-schema prompt. That supplemental prompt makes **93/96** outputs valid,
showing that fixing format alone does not solve this task bank. Relative to it,
LoRA gains 52 records but regresses on 17; these are paired counts, not a claim
of statistical significance.

The strongest limitation is decision bias: LoRA correctly rejects only **4/32**
records requiring rejection. Adding constraints to LoRA changes none of its test
outputs. The original base/checklist prompts both score zero because their outputs
violate the schema; that weak baseline is why the explicit-schema control matters.

The test set contains 96 tasks across four splits; development has 24 separate tasks.
All five conditions evaluate the same records. Training uses 192 synthetic examples,
two fixed epochs and 48 optimizer steps. The final checkpoint is selected in advance.

| Condition | What changes |
|---|---|
| `base` | Unmodified base model and base instruction |
| `prompt` | Adds a fixed checklist for missing values, all/any and numeric boundaries |
| `constrained` | Base model selects among every legal call for the supplied record ID |
| `lora` | Trained rank-8 adapter, using the base instruction |
| `lora_constrained` | Same adapter plus the same legal-call catalog |

The constraint is deliberately narrow: three operations and a known record identifier.
It never consults reference labels. It guarantees serialization, not a correct decision,
and is not a general-purpose JSON-schema decoder.

A separate [explicit-schema prompt control](research/schema-control.md) was added
after a development example exposed string-valued arguments. Its results and the
timing of that addition are reported separately from the five original conditions.

## Inspect or verify without a GPU

Python 3.11+; CPU task generation and scoring have no third-party dependencies.

```sh
git clone https://github.com/charliehuo6-blip/small-model-tool-reliability.git
cd small-model-tool-reliability
export PYTHONPATH=src
python -m unittest discover -s tests -v
python scripts/audit.py
python scripts/report.py --check
python scripts/simple_baseline.py --check
```

On PowerShell use `$env:PYTHONPATH = "src"` instead of `export`.
These commands audit recorded experiments; they do not run model inference.
The included GitHub verification workflow is manual-only and is not run during publication.

## Use or reproduce the adapter

The [v0.1.0 release](https://github.com/charliehuo6-blip/small-model-tool-reliability/releases/tag/v0.1.0)
provides the trained adapter and checksum, without base weights.
Use an existing local copy of the pinned Qwen snapshot and the package versions
in [environment.json](experiments/environment.json).

```sh
python scripts/predict.py --model /path/to/model/snapshot --adapter /path/to/adapter --task examples/task.json --condition lora_constrained
```

The output is a proposed tool call. This repository does not execute external actions.
The [fresh-process example](reports/demo.json) loads and runs successfully but chooses
`approve` when `reject` is required. That failure is retained as an artifact usability
check and an illustration of the model's decision bias; it is not added to benchmark scores.
Full offline training, evaluation and token-verification commands are in the
[reproduction guide](research/reproduction.md).

## What is verified

- An independent CPU oracle reconstructs every reference label and prediction score.
- Training token masks exclude the complete prompt; the optimizer sees training IDs only.
- Base-parameter fingerprints are compared before/after training; changed adapter tensors
  and exact save/reload are recorded.
- Original prompts, output token IDs, text, loss, gradient norms and schedules are retained.
- Tokenizer verification reconstructs prompts and outputs and checks every constrained path.
- Tests cover missing-value precedence, inclusive thresholds, unit conversion, schema
  rejection, duplicate JSON keys, label isolation and admissibility of all catalog choices.

## Generalization boundaries

The composition split adds a third required value and has no fact-pattern overlap
with training. Other splits reuse some Boolean patterns and numeric controls; exact
overlap counts are published. Paraphrases and numeric equality cases test specific
changes, not general real-world reasoning.

This is a single-seed, small synthetic experiment. Strict-score gains can come from
format repair, so the report also shows bounded fence diagnostics and paired
regressions. Low training loss and legal JSON alone are not evidence of reliable decisions.
The project does not claim a new training algorithm, production readiness or external adoption.

Apache-2.0. See [attribution](THIRD_PARTY.md) and [citation](CITATION.cff).
