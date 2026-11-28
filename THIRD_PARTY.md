# Attribution and licenses

Original code and synthetic task records are Apache-2.0. The optional local model is
Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0), pinned to snapshot
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Base weights are not redistributed.
The release adapter is derived from this base; the associated model card identifies it.

GPU execution uses Torch, Transformers, PEFT, Safetensors and their installed
dependencies. Actual versions and base-file hashes are recorded with the experiment.
CPU generation and scoring use only Python's standard library. Optional plotting
uses Matplotlib; linting uses Ruff; packaging uses Hatchling. Dependencies retain
their respective licenses and are not vendored.

The dataset is programmatically generated and does not contain customer records.
Model outputs are published as experiment evidence. No affiliation or endorsement
by model vendors, framework authors or other organizations is claimed.
