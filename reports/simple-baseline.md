# How much does LoRA gain over checking for missing values?

**One more correct call in 96 tests.** I added this comparison after reviewing
the [original results](results.md). The rule asks for more information if any
required value is `null` and otherwise approves. It copies the input record ID
and ignores the policy. The test set has 32 cases per decision, so this rule
gets all 32 approvals and all 32 missing-input cases right without ever rejecting.

The adapter correctly rejects four cases the rule misses. It also approves three
cases that need more information. Both methods wrongly approve the same 28 cases
requiring rejection. All four correct rejections come from `all_checks`.

## Paired results

| Test records | N | Rule correct | LoRA correct | LoRA only | Rule only | Both correct | Both wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 96 | 64 | 65 | 4 | 3 | 61 | 28 |
| Pattern in training | 50 | 32 | 34 | 3 | 1 | 31 | 15 |
| Pattern absent from training | 46 | 32 | 31 | 1 | 2 | 30 | 13 |
| approve | 32 | 32 | 32 | 0 | 0 | 32 | 0 |
| reject | 32 | 0 | 4 | 4 | 0 | 0 | 28 |
| request_info | 32 | 32 | 29 | 0 | 3 | 29 | 0 |

| When rejection was required | Correct LoRA rejections | Incorrect LoRA approvals |
|---|---:|---:|
| all_checks | 4/8 | 4/8 |
| any_blocker | 0/8 | 8/8 |
| threshold | 0/8 | 8/8 |
| deadline | 0/8 | 8/8 |

The first two subgroup rows partition the 96 records by overlap with training.
The last three partition the same records by required decision. The 96 IDs
represent 60 distinct [patterns](../src/tool_reliability/tasks.py) after removing
ID, split and answer. Each pattern retains the family, facts and policy parameters.
Repeated patterns are intentional. Scores count records, including repeats.

This is a post hoc diagnostic on one synthetic bank and one training seed.
The one-record margin cannot establish a general advantage or equivalence.
A useful follow-up would change a single fact across a decision boundary
and check whether the model correctly flips its decision on both examples.

## Reproduce on CPU

With [the repository environment](../README.md#inspect-or-verify-without-a-gpu)
set up, run `python scripts/simple_baseline.py --check`. Omit `--check` to print
the tables. The [script](../scripts/simple_baseline.py) joins
[archived LoRA predictions](../experiments/local-v1/predictions.jsonl) to the
[frozen tasks](../data/tasks.json) by ID and applies the original strict scorer
to both methods. It checks development predictions but excludes them from every
table. No new model calls or training are involved.
