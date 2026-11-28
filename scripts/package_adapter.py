"""Package only verified adapter files; no base weights, caches or local paths."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--adapter", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
audit = json.loads(Path("experiments/local-v1/training_audit.json").read_text())
allowed = {"adapter_config.json", "adapter_model.safetensors", "README.md"}
assert set(audit["adapter_files_sha256"]) == allowed
with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
    for name in sorted(allowed):
        raw = (args.adapter / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == audit["adapter_files_sha256"][name]
        entry = zipfile.ZipInfo(name, date_time=(2026, 11, 28, 0, 0, 0))
        entry.compress_type = zipfile.ZIP_DEFLATED
        entry.external_attr = 0o644 << 16
        archive.writestr(entry, raw)
print(
    json.dumps(
        {
            "file": args.output.name,
            "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            "files": sorted(allowed),
        }
    )
)
