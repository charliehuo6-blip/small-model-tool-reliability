import json
import unittest

from scripts.simple_baseline import (
    REPORT, archived_pairs, baseline, compare, counts, table_lines, tables,
)
from tool_reliability.protocol import messages, score
from tool_reliability.tasks import action, canonical, expected, make_task


class BaselineTests(unittest.TestCase):
    def test_null_only_and_exact_public_id(self):
        key = "r-sample"
        for values, operation in [
            ({"x": False, "y": 0}, "approve"),
            ({"x": False, "y": None}, "request_info"),
            ({"x": None, "y": True}, "request_info"),
        ]:
            self.assertEqual(
                json.loads(baseline(key, values)),
                {"tool": operation, "arguments": {"record_id": key}},
            )

    def setUp(self):
        task = make_task("id", "all_checks", 0)
        task["answer"] = action(task, expected(task))
        self.bank = {"train": [], "id": [task]}
        self.pred = {
            "condition": "lora",
            "task_id": task["id"],
            "split": "id",
            "family": task["family"],
            "messages": messages(task, "lora"),
            "text": canonical(task["answer"]),
        }
        self.pred["grade"] = score(self.pred["text"], task)

    def test_foreign_output_id_scores_zero_even_with_the_right_tool(self):
        text = baseline("wrong-id", {"x": True})
        pred = dict(self.pred, text=text, grade=score(text, self.bank["id"][0]))
        (pair,) = compare(self.bank, [pred])
        self.assertTrue(pair.rule)
        self.assertFalse(pair.lora)
        self.assertIsNone(pair.selected)

    def test_mismatched_or_missing_records_fail(self):
        for rows in [
            [],
            [self.pred, self.pred],
            [dict(self.pred, task_id="foreign")],
            [dict(self.pred, split="dev")],
            [dict(self.pred, messages=[])],
            [dict(self.pred, grade={})],
        ]:
            with self.assertRaises(ValueError):
                compare(self.bank, rows)

    def test_invalid_label_and_reused_id_fail(self):
        self.bank["train"] = [dict(self.bank["id"][0], split="train")]
        with self.assertRaises(ValueError):
            compare(self.bank, [self.pred])
        self.bank["train"] = []
        self.bank["id"][0]["answer"]["tool"] = "reject"
        with self.assertRaises(ValueError):
            compare(self.bank, [self.pred])

    def test_archived_pairs_and_tables(self):
        pairs = archived_pairs()
        self.assertEqual(counts(pairs), (96, 64, 65, 4, 3, 61, 28))
        self.assertEqual(len({p.signature for p in pairs}), 60)
        self.assertEqual(counts([p for p in pairs if p.seen]), (50, 32, 34, 3, 1, 31, 15))
        self.assertEqual(counts([p for p in pairs if not p.seen]), (46, 32, 31, 1, 2, 30, 13))
        rejected = [p for p in pairs if p.gold == "reject"]
        self.assertEqual([p.family for p in rejected if p.lora], ["all_checks"] * 4)
        self.assertEqual(sum(p.selected == "approve" for p in rejected), 28)
        report = REPORT.read_text(encoding="utf-8")
        self.assertEqual(table_lines(tables(pairs)), table_lines(report))


if __name__ == "__main__":
    unittest.main()
