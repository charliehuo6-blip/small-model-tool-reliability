import importlib.util
import unittest
from pathlib import Path

from tool_reliability.tasks import build_bank

spec = importlib.util.spec_from_file_location("record_audit", Path("scripts/audit.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ReferenceTests(unittest.TestCase):
    def test_independent_oracle_matches_every_frozen_task(self):
        for tasks in build_bank().values():
            for task in tasks:
                self.assertEqual(module.reference(task), task["answer"])

    def test_auditor_rejects_duplicate_and_foreign_identifier(self):
        task = build_bank()["train"][0]
        self.assertIsNone(module.parse('{"tool":"approve","tool":"reject","arguments":{}}', task))
        self.assertIsNone(
            module.parse('{"tool":"approve","arguments":{"record_id":"wrong"}}', task)
        )

    def test_null_precedence_is_not_short_circuited(self):
        task = {
            "id": "example",
            "family": "threshold",
            "facts": {"x": -1, "y": None},
            "minimum": 10,
        }
        self.assertEqual(module.reference(task)["tool"], "request_info")


if __name__ == "__main__":
    unittest.main()
