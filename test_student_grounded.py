from collections import Counter
import json
import unittest
from unittest.mock import patch

import student_grounded as g


class GroundedPilotTests(unittest.TestCase):
    def setUp(self):
        self.row = {"sample_key": "test#1", "source_id": 1, "source_dataset": "test",
                    "question": "A was at 2.5 units. Its range now excludes 1. What is its value?",
                    "answer": "SECRET_ANSWER", "ori_question": "SECRET_ORIGINAL"}

    def test_direct_matches_existing_prompt(self):
        self.assertEqual(g.messages_for(self.row, "direct", "final"), [
            {"role": "system", "content": g.pilot.SYSTEM_PROMPT},
            {"role": "user", "content": self.row["question"]},
        ])

    def test_notes_share_exact_numbered_input_and_final_builder(self):
        full = [g.messages_for(self.row, c, "notes") for c in ("summary", "grounded")]
        self.assertEqual(full[0][1], full[1][1])
        self.assertTrue(all(x[0]["content"].startswith(g.NOTES_CORE) for x in full))
        final = [g.messages_for(self.row, c, "final", "an unverified note") for c in ("summary", "grounded")]
        self.assertEqual(final[0], final[1])
        self.assertIn(self.row["question"], final[0][1]["content"])
        prompts = json.dumps(full + final)
        self.assertNotIn("SECRET_ANSWER", prompts)
        self.assertNotIn("SECRET_ORIGINAL", prompts)

    def test_final_cannot_skip_its_notes(self):
        for args in [("grounded", "final", None), ("summary", "notes", "old"), ("direct", "notes", None)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                g.messages_for(self.row, *args)

    def test_span_split_keeps_decimals_and_all_text(self):
        spans = g.spell_out_spans(self.row["question"])
        self.assertEqual([tag for tag, _ in spans], ["S01", "S02", "S03"])
        self.assertEqual(" ".join(text for _, text in spans), self.row["question"])
        complete = "S01 | 2.5 units\nS02 | excludes 1\nS03 | find value"
        self.assertTrue(g.note_span_coverage(self.row["question"], complete)["complete_once"])
        self.assertFalse(g.note_span_coverage(self.row["question"], complete + "\nS01 | duplicate")["complete_once"])
        self.assertFalse(g.note_span_coverage(self.row["question"], "S01 | note") ["complete_once"])

    def test_plans_one_two_two_calls_without_duplicates(self):
        plan = g.schedule([self.row, {**self.row, "sample_key": "test#2"}])
        self.assertEqual(Counter(arm for _, arm, _ in plan), {"direct": 2, "summary": 4, "grounded": 4})
        self.assertEqual(len(set(plan)), len(plan))
        for key, arm, stage in plan:
            if stage == "final" and arm != "direct":
                self.assertLess(plan.index((key, arm, "notes")), plan.index((key, arm, "final")))

    def test_pairing_does_not_turn_uncertain_into_errors(self):
        result = g.paired_counts(["pass", "fail", "uncertain", "pass"], ["fail", "pass", "pass", "pass"])
        self.assertEqual(result["matched_decidable"], 3)
        self.assertEqual(result["repaired_fail_to_pass"], 1)
        self.assertEqual(result["regressed_pass_to_fail"], 1)
        self.assertEqual(result["exact_mcnemar_p_excluding_uncertain"], 1.0)

    def test_anonymous_payload_has_final_text_without_condition_metadata(self):
        saved = {("test#1", arm, "final"): {"raw_output": str(i)} for i, arm in enumerate(g.CONDITIONS)}
        row = {**self.row, "stratum": "synthetic"}
        audit = {("synthetic", 1): {"status": "consistent"}}
        with patch.object(g, "source_audit", return_value=audit):
            payload, mapping = g.blind_payload(g.ROOT, {"samples": [row]}, saved)
        self.assertEqual(set(payload[0]["outputs"]), set("ABC"))
        self.assertEqual(set(payload[0]["outputs"].values()), {"0", "1", "2"})
        self.assertEqual(set(mapping["Q01"].values()), set(g.CONDITIONS))
        self.assertNotIn("grounded", json.dumps(payload))
        self.assertNotIn("SECRET_ANSWER", json.dumps(payload))


if __name__ == "__main__":
    unittest.main()
