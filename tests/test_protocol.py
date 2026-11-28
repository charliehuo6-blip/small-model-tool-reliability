import copy
import json
import unittest

from tool_reliability.protocol import CatalogConstraint, completion_labels, score, strict_parse
from tool_reliability.tasks import action, build_bank, candidates, expected, make_task, user_message


class FakeTokenizer:
    eos_token_id = 999

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


class TokenList(list):
    def tolist(self):
        return list(self)


class ProtocolTests(unittest.TestCase):
    def test_bank_disjoint_ids_balanced_and_answers_reconstruct(self):
        bank = build_bank()
        seen = set()
        for split, tasks in bank.items():
            ids = {t["id"] for t in tasks}
            self.assertFalse(ids & seen)
            self.assertEqual(len(tasks), len(ids))
            seen |= ids
            for tool in ("approve", "reject", "request_info"):
                self.assertEqual(sum(t["answer"]["tool"] == tool for t in tasks), len(tasks) // 3)
            for task in tasks:
                self.assertEqual(task["answer"], action(task, expected(task)))
                self.assertEqual(task["split"], split)

    def test_missing_overrides_false_or_true_short_circuit(self):
        task = {"family": "all_checks", "facts": {"a": False, "b": None}}
        self.assertEqual(expected(task), "request_info")
        task["family"] = "any_blocker"
        task["facts"]["a"] = True
        self.assertEqual(expected(task), "request_info")

    def test_all_and_any_differ_on_same_inputs(self):
        task = {"family": "all_checks", "facts": {"a": True, "b": True}}
        self.assertEqual(expected(task), "approve")
        task["family"] = "any_blocker"
        self.assertEqual(expected(task), "reject")

    def test_numeric_equality_and_unit_conversion(self):
        task = {"family": "threshold", "facts": {"a": 10, "b": 11}, "minimum": 10}
        self.assertEqual(expected(task), "approve")
        task["facts"]["a"] = 9
        self.assertEqual(expected(task), "reject")
        task = {
            "family": "deadline",
            "facts": {"a": 1, "b": 2},
            "unit": "minutes",
            "limit_seconds": 180,
        }
        self.assertEqual(expected(task), "approve")
        task["limit_seconds"] = 179
        self.assertEqual(expected(task), "reject")

    def test_schema_and_semantics_are_distinct(self):
        task = make_task("id", "all_checks", 0)
        wrong = json.dumps(action(task, "reject"))
        self.assertTrue(score(wrong, task)["schema_valid"])
        self.assertFalse(score(wrong, task)["strict_correct"])
        fenced = "```json\n" + json.dumps(action(task, "approve")) + "\n```"
        self.assertFalse(score(fenced, task)["schema_valid"])
        self.assertTrue(score(fenced, task)["diagnostic_correct"])

    def test_wrong_ids_extra_fields_duplicate_keys_fail(self):
        task = make_task("id", "all_checks", 0)
        examples = [action(task, "approve"), action(task, "approve")]
        examples[0]["arguments"]["record_id"] = "unrelated"
        examples[1]["extra"] = "execute"
        for example in examples:
            self.assertIsNone(strict_parse(json.dumps(example), task))
        duplicate = '{"tool":"approve","tool":"reject","arguments":{"record_id":"x"}}'
        self.assertIsNone(strict_parse(duplicate, task))
        self.assertIsNone(strict_parse("[]", task))
        self.assertIsNone(strict_parse('{"tool":[],"arguments":{}}', task))

    def test_gold_is_not_in_messages_or_constraint_candidates(self):
        task = build_bank()["train"][0]
        altered = copy.deepcopy(task)
        altered["answer"] = {"secret": "do not leak this"}
        self.assertEqual(user_message(task), user_message(altered))
        self.assertEqual(candidates(task), candidates(altered))
        altered["facts"] = {"all": None}
        self.assertEqual(candidates(task), candidates(altered))
        self.assertEqual(len(candidates(task)), 3)

    def test_constraint_admits_all_calls_and_rejects_off_trie(self):
        task = make_task("id", "all_checks", 0)
        constraint = CatalogConstraint(FakeTokenizer(), task, 2)
        for sequence in constraint.sequences:
            for i, token in enumerate(sequence + [999]):
                self.assertIn(token, constraint(0, TokenList([7, 8] + sequence[:i])))
        with self.assertRaises(ValueError):
            constraint(0, TokenList([7, 8, 9999]))

    def test_training_masks_every_prompt_token_and_no_answer_token(self):
        ids, labels = completion_labels([1, 2, 3], [4, 5, 6])
        self.assertEqual(ids, [1, 2, 3, 4, 5, 6])
        self.assertEqual(labels, [-100, -100, -100, 4, 5, 6])
        with self.assertRaises(ValueError):
            completion_labels([], [1])


if __name__ == "__main__":
    unittest.main()
