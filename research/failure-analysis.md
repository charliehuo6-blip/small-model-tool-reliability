# What the failures reveal

These observations concern the 96 synthetic test records in this release. They do
not estimate production reliability or establish a general ranking of methods.
See the [generated report](../reports/results.md) for all counts and the
development-informed schema-prompt comparison.

## Serialization can dominate an apparent improvement

All 96 base outputs encode `arguments` as a string rather than a nested object.
The checklist condition also fails the required schema on all 96 records. These
outputs receive zero strict credit even when they contain a recognizable tool name.
The score intentionally does not repair them.

This makes a claim such as “fine-tuning raises reasoning accuracy from zero”
unsupported. The separate explicit-schema prompt control tests a stronger baseline
with full legal output examples. It must be considered alongside the original five
conditions, not hidden because it was added during development.

The supplemental prompt achieves 93/96 valid schemas but only 30/96 correct calls.
LoRA improves 52 records and regresses on 17 relative to it, for 35 additional
correct calls overall. The result supports a task-bank-specific improvement over
this particular stronger prompt, while the regressions and limited rejection recall
rule out treating the adapted model as uniformly better.

## A catalog can preserve a constant decision

The constrained base model emits `request_info` on every test task. All calls are
valid, but only 32/96 are correct because the three reference operations are balanced.
This is a concrete failure of decision selection despite perfect serialization.
It is not evidence that every constrained-decoding algorithm behaves this way:
this implementation greedily follows a trie with fixed operation names and key order.

## Low loss does not imply reliable rejection

The final training step has mean completion loss about 0.030. The trained adapter
produces valid calls on all 96 tests and gets 65 correct, yet its class behavior is uneven:

| Expected operation | Correct | Incorrectly approved |
|---|---:|---:|
| approve | 32/32 | — |
| reject | 4/32 | 28/32 |
| request_info | 29/32 | 3/32 |

Adding the catalog to LoRA changes none of its 96 test output strings. Once outputs
already satisfy the schema, this constraint cannot repair the observed semantic errors.

The first three LoRA failures sorted by task ID illustrate the problem without
selecting favorable examples:

| Task | Required decision | Model output | Reason |
|---|---|---|---|
| `r-0584fc23db3d` | reject | approve | An active Boolean blocker is present. |
| `r-190051bdd99e` | reject | approve | A paraphrased policy still has an active blocker. |
| `r-2ea2df229358` | reject | approve | One of three amounts is 916, below the minimum 917. |

Inputs and exact outputs are retained in the task bank and prediction records.
The three-amount example is from the composition split, which has no matching
training fact pattern under the published overlap definition.

## Implications for the next experiment

A follow-up should distinguish learning the response format from learning the policy,
measure rejection and missing-input behavior separately, and compare against a strong
schema prompt before spending effort on more training. Changing tool names, serialization,
or selecting complete calls by sequence likelihood would test whether the constant-choice
failure depends on the decoding interface. Those interventions are not results of this release.

The current adapter is a reproducible experimental artifact. Its observed rejection
failures make it unsuitable for autonomous approval decisions.
