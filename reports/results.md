# Local experiment results

Generated from independently audited records. Counts describe this frozen synthetic bank.

## Test set: format and correct operation

| Condition | Valid schema | Strict correct | Fence diagnostic correct | Median ms | Mean output tokens |
|---|---:|---:|---:|---:|---:|
| base | 0/96 | 0/96 | 0/96 | 3088.9 | 28.5 |
| prompt | 0/96 | 0/96 | 0/96 | 3047.1 | 26.2 |
| constrained | 96/96 | 32/96 | 32/96 | 2756.2 | 25.4 |
| lora | 96/96 | 65/96 | 65/96 | 3276.0 | 24.7 |
| lora_constrained | 96/96 | 65/96 | 65/96 | 3454.6 | 24.7 |

The diagnostic removes at most one enclosing Markdown JSON fence. It is not the
primary score and does not change a chosen tool, identifier, or malformed arguments.

## Strict correctness by split

| Split | base | prompt | constrained | lora | lora_constrained |
|---|---:|---:|---:|---:|---:|
| dev | 0/24 | 0/24 | 8/24 | 19/24 | 19/24 |
| id | 0/24 | 0/24 | 8/24 | 18/24 | 18/24 |
| composition | 0/24 | 0/24 | 8/24 | 16/24 | 16/24 |
| paraphrase | 0/24 | 0/24 | 8/24 | 14/24 | 14/24 |
| boundary | 0/24 | 0/24 | 8/24 | 17/24 | 17/24 |

Development results were not used for checkpoint or hyperparameter selection.
A development example motivated the separately reported supplemental prompt control.

## Paired changes from base

| Condition | Metric | Gains | Regressions |
|---|---|---:|---:|
| prompt | strict_correct | 0 | 0 |
| prompt | diagnostic_correct | 0 | 0 |
| constrained | strict_correct | 32 | 0 |
| constrained | diagnostic_correct | 32 | 0 |
| lora | strict_correct | 65 | 0 |
| lora | diagnostic_correct | 65 | 0 |
| lora_constrained | strict_correct | 65 | 0 |
| lora_constrained | diagnostic_correct | 65 | 0 |

## Task families

| Family | base | prompt | constrained | lora | lora_constrained |
|---|---:|---:|---:|---:|---:|
| all_checks | 0/24 | 0/24 | 8/24 | 20/24 | 20/24 |
| any_blocker | 0/24 | 0/24 | 8/24 | 14/24 | 14/24 |
| threshold | 0/24 | 0/24 | 8/24 | 15/24 | 15/24 |
| deadline | 0/24 | 0/24 | 8/24 | 16/24 | 16/24 |

## Training and evidence

- 48 optimizer steps, 384 example presentations.
- 112 adapter tensors changed; frozen base hashes match.
- Training took 255.7 seconds; peak allocated GPU memory was 3.230 GiB.
- Saved adapter tensors exactly matched in-memory tensors and survived state reload.
- All prompts are masked out of the training loss; schedules contain only training IDs.
- Per-call timing excludes model loading and training, includes constrained-decoder overhead,
  and is a single-workstation observation rather than a deployment performance guarantee.

## Overlap and interpretation

Matching facts and policy parameters after removing identifiers and split labels:

| Split | Fact patterns present in training |
|---|---:|
| dev | 18/24 |
| id | 18/24 |
| composition | 0/24 |
| paraphrase | 18/24 |
| boundary | 14/24 |

The composition split adds a third required value and has no matching training fact
patterns. Other splits intentionally retain Boolean truth patterns and some numeric
controls. Paraphrase changes wording; boundary introduces numeric equality cases while
retaining Boolean controls. These are not four independent, entirely unseen benchmarks.

A three-call catalog makes schema validity an enforced property in constrained conditions.
It supplies a known record identifier and canonical serialization, not the correct tool.
The tokenizer trie uses the public schema and identifier only. This is narrower than
general JSON-schema decoding with arbitrary argument values.

Single training seed, fixed checkpoint, small synthetic sample, no confidence or causal
generalization claims. A higher strict score may reflect format repair; inspect the
diagnostic scores and paired regressions before claiming better decision making.

## Failure examples

The first three strict failures per condition, sorted by opaque task ID, are stored in
[summary.json](summary.json). Full inputs, reference labels and traces remain in
[tasks](../data/tasks.json) and [predictions](../experiments/local-v1/predictions.jsonl).

## Supplemental explicit-schema prompt

The first development task exposed JSON-string arguments instead of a nested object.
A single additional prompt was frozen while the available primary records were still
development-only. It adds all three legal calls and an explicit nested-object instruction
to the checklist. This is a development-informed control, not an original primary condition.

| Split | Valid schema | Strict correct | Fence diagnostic correct |
|---|---:|---:|---:|
| dev | 24/24 | 8/24 | 8/24 |
| id | 24/24 | 8/24 | 8/24 |
| composition | 24/24 | 8/24 | 8/24 |
| paraphrase | 21/24 | 6/24 | 6/24 |
| boundary | 24/24 | 8/24 | 8/24 |
| all_test | 93/96 | 30/96 | 30/96 |

The prompt uses public IDs and all allowable choices; it never supplies a correct label.
Its timing was measured in a separate pass, so compare correctness rather than attributing
latency differences solely to the prompt. Its protocol, development-prefix evidence and
raw outputs are retained separately.

| Adapted condition vs schema prompt | Strict gains | Strict regressions |
|---|---:|---:|
| lora | 52 | 17 |
| lora_constrained | 52 | 17 |

## Tool-selection confusion

Each expected operation has 32 test records. Invalid serialization stays in its own
column; no tool name is rescued from malformed output for this table.

| Condition | Expected | approve | reject | request_info | Invalid |
|---|---|---:|---:|---:|---:|
| base | approve | 0 | 0 | 0 | 32 |
| base | reject | 0 | 0 | 0 | 32 |
| base | request_info | 0 | 0 | 0 | 32 |
| prompt | approve | 0 | 0 | 0 | 32 |
| prompt | reject | 0 | 0 | 0 | 32 |
| prompt | request_info | 0 | 0 | 0 | 32 |
| constrained | approve | 0 | 0 | 32 | 0 |
| constrained | reject | 0 | 0 | 32 | 0 |
| constrained | request_info | 0 | 0 | 32 | 0 |
| lora | approve | 32 | 0 | 0 | 0 |
| lora | reject | 28 | 4 | 0 | 0 |
| lora | request_info | 3 | 0 | 29 | 0 |
| lora_constrained | approve | 32 | 0 | 0 | 0 |
| lora_constrained | reject | 28 | 4 | 0 | 0 |
| lora_constrained | request_info | 3 | 0 | 29 | 0 |
| schema_prompt | approve | 0 | 20 | 11 | 1 |
| schema_prompt | reject | 0 | 20 | 12 | 0 |
| schema_prompt | request_info | 0 | 20 | 10 | 2 |
