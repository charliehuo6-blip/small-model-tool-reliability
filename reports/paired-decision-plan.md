# Can the model get both sides of a decision right?

December 12, 2026 · Evaluation plan frozen before model inference

In the [first comparison](simple-baseline.md), LoRA scored 65/96 and a rule that
only checked for missing inputs scored 64/96. They made different mistakes.
I want to know whether the model can follow a change that should reverse its
decision, including when a required value goes missing.

## What counts as a win

Each pair contains two independent requests. The policy, record ID and field
names stay fixed. Exactly one fact changes. Each request gets a fresh context.
The model sees neither its partner nor the answer key.

| Decisions required across the two requests | Test pairs | Both correct for the rule |
| --- | ---: | ---: |
| Approve and reject | 48 | 0 |
| Approve and request information | 48 | 48 |
| Reject and request information | 48 | 0 |
| Total | 144 | 48 |

The rule requests information if any required value is missing and approves
otherwise. It changes its answer on 96 pairs, yet solves only **48/144**.
A flip alone gives credit even when the first decision was wrong.

## Primary comparison

Use Qwen2.5-1.5B-Instruct with the frozen LoRA adapter, greedy decoding, one
completion per record and a 96-token cap. Score both responses with the
[original strict scorer](../src/tool_reliability/protocol.py). A pair succeeds
only when both tool selections and both copied record IDs are correct.
Invalid completions fail. Missing or duplicate rows, mismatched prompts and
wrong model labels invalidate the run.

The primary difference in percentage points is
`100 × (LoRA-only wins − rule-only wins) / 144`. Also report both-correct and
both-wrong counts, contrasts by policy family, and how the gap changes when
each family or input length is left out.

The grid varies four policy families, four input lengths (4 to 7), three
positions and the three contrasts above. Development uses 36 separate pairs.
Test pairs are distinct, but some states recur. The 288 test prompts represent
232 semantic states. Results describe this grid with one adapter. Input length
also differs from the original training tasks. A later change to prompts,
decoding or scoring requires a separately labeled version.

## SHA-256 commitments

The prompts and answer keys are withheld for this evaluation. The digests
below commit to exact bytes and allow a later comparison with released files.
The reference counts above use the deterministic rule. No new model score is
reported here.

| Artifact | SHA-256 |
| --- | --- |
| Development prompts | `8054732f833b8fd03c3e6044e9f543f9dd810788d723d1901843c7e65317e9ca` |
| Test prompts | `4d77b5fe4e3bed6d75d57748e14f5245410dae1068667af8059cf2a74c0b1813` |
| Task and scoring manifest | `6a336b2ffeb567e504fd090c447b3686b4528650a0a30a7ffd346161a51f46ee` |
| Inference script | `fa04b61224522eabe8dd60fbe618700980dfa458c78b6c6827b19197df9c0e05` |
| Model and input manifest | `9ac2cdfb5681b62aff90fe99b800e2a4495898bd9cb467a937cf74281593705b` |
