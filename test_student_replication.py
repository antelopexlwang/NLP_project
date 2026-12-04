import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import student_replication as replication


def example(key="bank#1"):
    return {"sample_key": key, "source_dataset": "bank", "source_id": 1, "question": "A box has two balls."}


def event(row, arm, phase, notes=None):
    message = replication.v7.messages_for(row, arm, phase, notes)
    return {"sample_key": row["sample_key"], "condition": arm, "phase": phase,
            "messages_sha256": replication.v7.hash_text(json.dumps(message, ensure_ascii=False))}


class ReplicationDesignTests(unittest.TestCase):
    def test_projection_never_carries_answers_references_or_solution(self):
        row = replication.project_input({**example(), "answer": "private", "solution": "private", "ori_question": "other"},
                                        "aime", "AIME-2024", "original 5")
        self.assertEqual(set(row), replication.INPUT_KEYS)
        self.assertEqual(row["question"], example()["question"])
        self.assertEqual(row["original_group_sha256"], replication.original_group("Original 7"))

    def test_schedule_has_one_direct_and_a_notes_final_pair_per_original(self):
        rows = [example(), example("bank#2")]
        plan = replication.schedule(rows)
        self.assertEqual(len(plan), len(set(plan)))
        for row in rows:
            key = row["sample_key"]
            local = [(c, stage) for k, c, stage in plan if k == key]
            self.assertEqual(len(local), 3)
            self.assertLess(local.index(("summary", "notes")), local.index(("summary", "final")))
            self.assertIn(("direct", "final"), local)

    def test_uncertain_pairs_are_neither_repairs_nor_regressions(self):
        with patch.object(replication, "BOOTSTRAP_DRAWS", 50):
            result = replication.comparison([("q1", "fail", "pass"), ("q2", "pass", "uncertain"),
                                             ("q3", "uncertain", "pass"), ("q4", "pass", "pass")])
        self.assertEqual(result["jointly_decidable"], 2)
        self.assertEqual(result["repaired"], ["q1"])
        self.assertEqual(result["regressed"], [])
        self.assertEqual(result["uncertainty_bounds_on_all_inferred"], [0.0, 0.5])

    def test_all_agreements_have_zero_net_and_exact_p_of_one(self):
        with patch.object(replication, "BOOTSTRAP_DRAWS", 10):
            result = replication.comparison([("q1", "pass", "pass"), ("q2", "fail", "fail")])
        self.assertEqual(result["exact_two_sided_mcnemar_p"], 1)
        self.assertEqual(result["paired_bootstrap95_on_jointly_decidable"], [0, 0])

    def test_missing_cohort_or_excess_cost_blocks_qualification(self):
        native = [(f"n{i}", "fail" if i < 5 else "pass", "pass") for i in range(30)]
        aime = [(f"a{i}", "pass", "pass") for i in range(26)]
        with patch.object(replication, "BOOTSTRAP_DRAWS", 100):
            strata = {"native": replication.comparison(native), "aime": replication.comparison(aime)}
            overall = replication.comparison(native + aime)
        costs = {"direct": {"total_tokens": 10, "generation_seconds": 1},
                 "summary": {"total_tokens": 30, "generation_seconds": 1.5}}
        verdict = replication.qualification(overall, strata, costs)
        self.assertFalse(verdict["quality_checks"]["positive_in_both_cohorts"])
        self.assertFalse(verdict["operating_checks"]["token_ratio_at_most_ceiling"])
        self.assertFalse(verdict["stable_gain_gate_passed"])

    def test_preexisting_historical_prediction_by_identity_blocks_selection(self):
        with tempfile.TemporaryDirectory(dir=replication.ROOT) as dirname:
            root = Path(dirname)
            (root / "pilot_modeling").mkdir()
            path = root / "pilot_modeling" / "one_raw.jsonl"
            path.write_text(json.dumps({"source_dataset": "bank", "source_id": 1}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Previously saved prediction"):
                replication.historical_exposure_check(root, [example()])

    def test_attempted_call_without_saved_output_cannot_be_resampled(self):
        with tempfile.TemporaryDirectory(dir=replication.ROOT) as dirname:
            out = Path(dirname)
            row = example()
            protocol = {"samples": [row]}
            _, arm, phase = replication.schedule([row])[0]
            value = event(row, arm, phase)
            (out / "events.jsonl").write_text(json.dumps(value) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "do not resample"):
                replication.read_results(out, protocol)

    def test_output_input_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=replication.ROOT) as dirname:
            out = Path(dirname)
            row = example()
            protocol = {"samples": [row]}
            _, arm, phase = replication.schedule([row])[0]
            value = event(row, arm, phase)
            raw = {**value, "source_id": 1, "source_dataset": "bank", "messages_sha256": "incorrect"}
            for name, record in (("events.jsonl", value), ("raw.jsonl", raw)):
                (out / name).write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "differs from its original input"):
                replication.read_results(out, protocol)

    def test_source_defect_cannot_affect_only_one_arm(self):
        with tempfile.TemporaryDirectory(dir=replication.ROOT) as dirname:
            out = Path(dirname)
            anon = [{"item": "Q01", "outputs": {"A": "a", "B": "b"}}]
            contents = out / "anonymous_outputs.json"
            contents.write_text(json.dumps(anon), encoding="utf-8")
            review = {"anonymous_outputs_sha256": replication.v7.digest(contents), "method_identity_seen": False,
                      "source_answers_used": False, "samples": [
                          {"item": "Q01", "label": label, "status": status, "reason": "source reasoning",
                           "error_types": [], "source_issue": label == "B", "unsolicited_computation": False}
                          for label, status in (("A", "pass"), ("B", "uncertain"))]}
            (out / "review_batch01.json").write_text(json.dumps(review), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "symmetric"):
                replication.reviewed_outputs(out, anon)


if __name__ == "__main__":
    unittest.main()
