# Why an explicit-schema prompt was added

The first development record showed that the base model encoded `arguments` as a
JSON string rather than a nested object. The base instruction names the fields but
does not give a fully serialized example. A training gain against that baseline
could therefore reflect adaptation to a serialization convention.

The original five conditions remain unchanged. A sixth, supplemental `schema_prompt`
condition adds an explicit nested-object instruction and every legal call for the
public identifier to the fixed checklist. It uses the unchanged base model and
unconstrained greedy generation. None of the candidate calls is removed based on
task facts or the reference decision.

The supplemental prompt and runner were frozen while primary records were still
development-only. `schema-control-protocol.json` records the script fingerprint;
`schema-control-development-snapshot.json` records a development-only prefix of the
primary output file. The prefix remains verifiable against the complete record.
This is a local provenance record, not external attestation or a claim that the
supplemental comparison was part of the initial protocol.

The supplemental pass evaluates the same 24 development and 96 test tasks. Its
results are reported separately, including paired gains and regressions of the
adapted model relative to this stronger prompt. It is not selected from a search
over prompts and is not revised after test outcomes are inspected.

Because the supplemental pass runs separately, latency differences cannot be
attributed only to prompt design. It also receives a longer prompt with fully
serialized choices. The comparison addresses whether the original format baseline
was too weak; it does not isolate every prompt component.
