# Experiment protocol

## Question

Can prompting, a legal-output catalog, or completion-only LoRA training improve
small-model tool selection, and which gains concern formatting rather than choosing
the correct operation? This is a local research-engineering experiment, not a new
training algorithm or a general agent benchmark.
The model uses a plain-chat JSON response protocol, not a vendor's native tool-call
API. Tasks request one decision; no external tool execution or multistep planning is scored.

## Frozen design

The machine-readable `experiments/protocol.json` is generated before model execution.
It records source fingerprints, bank fingerprint, sample counts, training schedule
and generation settings. The final checkpoint is used without checkpoint selection.
This local record is not an externally timestamped pre-registration.

192 training tasks, 24 development tasks and 96 test tasks span four families:

- all required Boolean checks must pass;
- any active blocker requires rejection;
- every numeric amount must meet an inclusive minimum;
- durations must be summed, converted to seconds and meet an inclusive maximum.

Any missing required input takes priority over the other conditions and requires
`request_info`. All partitions balance approve, reject and request_info. Record
identifiers are opaque hashes, without label-dependent numbering in the model input.

## Five matched conditions

| Condition | Model | Prompt | Output restriction |
|---|---|---|---|
| base | Frozen base | Base instruction | None |
| prompt | Frozen base | Fixed generic decision checklist | None |
| constrained | Frozen base | Base instruction | All three legal calls |
| lora | Final adapted model | Base instruction | None |
| lora_constrained | Final adapted model | Base instruction | All three legal calls |

The fifth condition measures whether training still helps once format is enforced.
The catalog contains every valid operation for the public record ID. It does not
inspect facts or reference answers. Greedy decoding follows a token trie over exact
canonical calls, rather than a general JSON grammar. This also supplies the record
ID and serialization, so its advantage is not solely learned reasoning.
Greedy traversal is not a ranking of complete-call likelihoods. Results are specific
to these operation names and canonical serialization; alternative names, key order,
beam search and sequence scoring are not evaluated.

One training seed (42), rank 8, alpha 16, zero LoRA dropout, q_proj/v_proj targets,
two fixed epochs, 192 examples per epoch, batch 1 and accumulation 8: 48 optimizer
steps. AdamW uses learning rate 0.0002, zero weight decay and norm clipping at 1.
Only completion tokens, including EOS, receive training loss. No test or development
task enters optimizer steps. Primary prompts and hyperparameters are fixed before execution.
A separately frozen [schema prompt control](schema-control.md) was motivated by a
development failure; no prompt or checkpoint was tuned on test results.

Evaluation is greedy with at most 96 new tokens. All 120 development/test tasks run
under all five conditions (600 generations). Condition order rotates by task.
Development is reported separately; the test comparison has 480 generations.

## What the splits mean

`id` preserves the base rule template. `composition` adds a third required value
instead of the two used in training. `paraphrase` changes the rule wording.
`boundary` introduces inclusive numeric equalities and retains Boolean controls.
The `id` label denotes unchanged wording and arity, not a random IID sample:
its numeric minimum values are outside the training range.

Record IDs and complete prompts are disjoint. Semantic fact patterns are not all
disjoint: Boolean truth assignments and some duration cases repeat. The frozen
protocol reports overlap after excluding IDs, split labels and reference answers.
Composition has zero such overlap. Other groups must not be presented as entirely
unseen tasks or independent evidence of broad generalization.

## Scores and evidence

Primary: exact correct tool and identifier in a strictly valid JSON schema.
Report schema validity separately. A secondary diagnostic removes only one outer
Markdown fence; it cannot fix the selected operation, missing fields, prose or IDs.
Report paired gains and regressions, family breakdowns, truncation, generation time
and allocated GPU memory. Do not infer statistical significance from this small,
structured, single-seed sample.

Retain task bank, prompts, token IDs, labels/masks, training order, loss, gradient
norms, tensor hashes, output text and scoring. Verify base weights did not change,
adapter tensors changed, and saved adapter state exactly reloads. A separate CPU
auditor reconstructs reference answers and scores. Offline tokenizer checks verify
training and evaluation tokens and every constrained path.

No external APIs, hosted inference, cloud GPU or remote experiment runners are used.
