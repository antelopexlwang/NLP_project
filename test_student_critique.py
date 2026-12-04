import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import student_critique as experiment


class CritiqueContractChecks(unittest.TestCase):
    def test_source_qualified_keys_avoid_historical_id_collisions(self):
        self.assertNotEqual(experiment.sample_key("ContextMATH/AIME-2024/SG", 12),
                            experiment.sample_key("ContextMATH/MATH-500/SG", 12))
        self.assertNotEqual(experiment.sample_key("ContextMATH/AIME-2025/SG", 12),
                            experiment.sample_key("ContextMATH/AIME-2024/SG", 12))

    def test_critique_request_has_own_prompt_and_no_gold_answer(self):
        messages = experiment.critique_messages({"question": "Scenario", "answer": "secret gold"},
                                                "Reference problem", "Student draft")
        self.assertEqual(messages[0]["content"], experiment.CRITIQUE_PROMPT)
        self.assertNotEqual(messages[0]["content"], experiment.pilot.SYSTEM_PROMPT)
        data = json.loads(messages[1]["content"])
        self.assertEqual(set(data), {"scenario", "reference_problem_for_audit_only", "student_draft"})
        self.assertNotIn("secret gold", messages[1]["content"])

    def test_keep_requires_empty_issues(self):
        value = {"verdict": "keep", "issues": [], "guidance": ["Keep the equivalent draft."]}
        self.assertTrue(experiment.inspect_critique(json.dumps(value), "draft"))
        value["verdict"] = "revise"
        self.assertFalse(experiment.inspect_critique(json.dumps(value), "draft"))

    def test_revision_quotes_must_point_to_actual_draft(self):
        value = {"verdict": "revise", "issues": [{"field": "domains_and_ranges", "quote": "x is real",
                 "problem": "Unsupported restriction", "fix_hint": "Preserve the original domain."}],
                 "guidance": ["Keep the other correct relations."]}
        self.assertTrue(experiment.inspect_critique(json.dumps(value), "The draft says x is real."))
        self.assertFalse(experiment.inspect_critique(json.dumps(value), "No such quote."))
        value["issues"][0]["field"] = "hidden_answer"
        self.assertFalse(experiment.inspect_critique(json.dumps(value), "The draft says x is real."))

    def test_extra_fields_duplicate_keys_and_empty_guidance_are_rejected(self):
        self.assertFalse(experiment.inspect_critique('{"verdict":"keep","verdict":"revise","issues":[],"guidance":["x"]}', "x"))
        self.assertFalse(experiment.inspect_critique(json.dumps({"verdict": "keep", "issues": [], "guidance": []}), "x"))
        self.assertFalse(experiment.inspect_critique(json.dumps({"verdict": "keep", "issues": [], "guidance": ["x"], "answer": 3}), "x"))

    def test_request_budget_includes_new_teacher_prompt(self):
        settings = {"max_output_tokens": 1024, "estimated_input_price_per_million": "9.0",
                    "estimated_output_price_per_million": "27.0"}
        short = [{"role": "system", "content": "short"}]
        long = [{"role": "system", "content": experiment.CRITIQUE_PROMPT}]
        self.assertGreater(experiment.teacher_cost_bound(long, settings), experiment.teacher_cost_bound(short, settings))

    def test_all_aime_records_are_independent_and_answer_free(self):
        rows = experiment.source_records(experiment.ROOT)
        self.assertEqual(len(rows), 60)
        self.assertEqual(len({row["sample_key"] for row in rows}), 60)
        self.assertEqual(len({experiment.original_key(row["ori_question"]) for row in rows}), 60)
        self.assertTrue(all("answer" not in row for row in rows))
        self.assertEqual(sorted(CounterForTest(rows).values()), [30, 30])


class ArtifactAndSupervisionChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix=".critique-test-", dir=experiment.ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.out = self.root / experiment.DIRECTORY
        self.out.mkdir()
        self.label = json.dumps({field: ["Original mathematical condition"] for field in experiment.pilot.FIELDS})
        self.protocol = {"training_ids": list(range(44)), "minimum_accepted_examples": 22,
                         "checkpoint_policy": "fixed_final", "training": {"epochs": 3, "seed": 42,
                         "per_device_train_batch_size": 1, "gradient_accumulation_steps": 4},
                         "controls": ["base", "matched_teacher", "critique_sft"]}
        self.train = [{"source_id": i, "source_dataset": "ContextMATH/MATH-500/SG", "split": "pilot_train",
                       "prompt": [{"role": "system", "content": experiment.pilot.SYSTEM_PROMPT},
                                  {"role": "user", "content": f"Scenario {i}"}],
                       "completion": [{"role": "assistant", "content": self.label}]} for i in range(44)]
        draft_hash = experiment.pilot.sha256_bytes(self.label.encode())
        feedback = json.dumps({"verdict": "keep", "issues": [], "guidance": ["Keep this equivalent model."]})
        feedback_hash = experiment.pilot.sha256_bytes(feedback.encode())
        drafts = [{"source_id": i, "request_status": "success", "raw_output": self.label,
                   "question_sha256": experiment.pilot.sha256_bytes(f"Scenario {i}".encode())} for i in range(44)]
        critiques = [{"source_id": i, "request_status": "success", "raw_output": feedback,
                      "draft_sha256": draft_hash, "critique_schema_valid": True, "finish_reason": "stop"} for i in range(44)]
        self.write_jsonl("draft_raw.jsonl", drafts)
        self.write_jsonl("critique_raw.jsonl", critiques)
        self.write_json("draft_summary.json", {"raw_sha256": experiment.digest(self.out / "draft_raw.jsonl")})
        self.write_json("teacher_summary.json", {"raw_sha256": experiment.digest(self.out / "critique_raw.jsonl")})
        self.write_json("revision_attempt.json", {"draft_sha256": experiment.digest(self.out / "draft_raw.jsonl"),
                                                 "critique_sha256": experiment.digest(self.out / "critique_raw.jsonl")})
        self.revisions = [{"source_id": i, "request_status": "success", "raw_output": self.label,
                           "schema_valid": True, "truncated": False, "teacher_critique_valid": True,
                           "draft_sha256": draft_hash, "critique_sha256": feedback_hash,
                           "question_sha256": experiment.pilot.sha256_bytes(f"Scenario {i}".encode())} for i in range(44)]
        self.write_jsonl("revision_raw.jsonl", self.revisions)
        self.write_json("revision_summary.json", {"raw_sha256": experiment.digest(self.out / "revision_raw.jsonl")})
        self.review = {"source_answer_field_used": False, "evaluation_outputs_used": False,
                       "revision_raw_sha256": experiment.digest(self.out / "revision_raw.jsonl"),
                       "samples": [{"source_id": i, "semantic_status": "pass", "no_answer_or_complete_solution": True,
                                    "teacher_no_answer_or_complete_model": True, "accept_for_training": True} for i in range(44)]}
        self.write_json("training_quality_review.json", self.review)
        self.lock_patch = patch.object(experiment, "check_locked", return_value=(self.protocol, self.train, [], {}))
        self.lock_patch.start()
        self.addCleanup(self.lock_patch.stop)
        self.emit_patch = patch.object(experiment.pilot, "emit")
        self.emit_patch.start()
        self.addCleanup(self.emit_patch.stop)

    def write_json(self, name, value):
        (self.out / name).write_text(json.dumps(value), encoding="utf-8")

    def write_jsonl(self, name, rows):
        (self.out / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_create_json_is_exclusive_and_keeps_lf(self):
        path = self.out / "exclusive.json"
        experiment.create_json(path, {"a": 1})
        original = path.read_bytes()
        self.assertNotIn(b"\r\n", original)
        with self.assertRaises(FileExistsError):
            experiment.create_json(path, {"a": 2})
        self.assertEqual(path.read_bytes(), original)

    def test_all_accepted_reuses_old_sft_instead_of_retraining(self):
        experiment.prepare_supervision(self.root)
        manifest = experiment.load_json(self.out / "training_manifest.json")
        self.assertTrue(manifest["reuse_original_sft"])
        self.assertEqual(manifest["examples"], 44)
        self.assertEqual(manifest["optimizer_steps"], 33)
        with self.assertRaisesRegex(RuntimeError, "reuse original adapter"):
            experiment.train_once(self.root, "matched_teacher")

    def test_matched_control_has_exactly_the_same_accepted_ids(self):
        for decision in self.review["samples"][24:]:
            decision["accept_for_training"] = False
        self.write_json("training_quality_review.json", self.review)
        experiment.prepare_supervision(self.root)
        revised = experiment.pilot.load_jsonl(self.out / "critique_train.jsonl")
        control = experiment.pilot.load_jsonl(self.out / "matched_teacher_train.jsonl")
        self.assertEqual([row["source_id"] for row in revised], list(range(24)))
        self.assertEqual([row["source_id"] for row in revised], [row["source_id"] for row in control])
        self.assertFalse(experiment.load_json(self.out / "training_manifest.json")["reuse_original_sft"])
        self.assertEqual(experiment.load_json(self.out / "training_manifest.json")["optimizer_steps"], 18)

    def test_training_prompts_exclude_privileged_draft_reference_and_critique(self):
        experiment.prepare_supervision(self.root)
        rows = experiment.pilot.load_jsonl(self.out / "critique_train.jsonl")
        for row, original in zip(rows, self.train):
            self.assertEqual(row["prompt"], original["prompt"])
            self.assertEqual(len(row["prompt"]), 2)
            self.assertFalse(row["privileged_information_in_prompt"])
            self.assertEqual(row["completion"][0]["content"], self.label)

    def test_answer_or_invalid_semantics_cannot_be_accepted(self):
        for field, value in [("semantic_status", "fail"), ("no_answer_or_complete_solution", False)]:
            review = copy.deepcopy(self.review)
            review["samples"][0][field] = value
            self.write_json("training_quality_review.json", review)
            with self.assertRaisesRegex(RuntimeError, "unsafe revision"):
                experiment.prepare_supervision(self.root)

    def test_truncated_revision_cannot_enter_training(self):
        self.revisions[0]["truncated"] = True
        self.write_jsonl("revision_raw.jsonl", self.revisions)
        checksum = experiment.digest(self.out / "revision_raw.jsonl")
        self.write_json("revision_summary.json", {"raw_sha256": checksum})
        self.review["revision_raw_sha256"] = checksum
        self.write_json("training_quality_review.json", self.review)
        with self.assertRaisesRegex(RuntimeError, "unsafe revision"):
            experiment.prepare_supervision(self.root)

    def test_low_quality_coverage_stops_without_forcing_acceptance(self):
        for row in self.review["samples"][10:]:
            row["accept_for_training"] = False
        self.write_json("training_quality_review.json", self.review)
        with self.assertRaisesRegex(RuntimeError, "Insufficient clean supervision"):
            experiment.prepare_supervision(self.root)
        self.assertFalse((self.out / "critique_train.jsonl").exists())

    def test_answer_based_or_evaluation_based_review_is_rejected(self):
        for field in ["source_answer_field_used", "evaluation_outputs_used"]:
            value = copy.deepcopy(self.review)
            value[field] = True
            self.write_json("training_quality_review.json", value)
            with self.assertRaisesRegex(RuntimeError, "must not use answers"):
                experiment.prepare_supervision(self.root)

    def test_frozen_supervision_and_review_cannot_change(self):
        experiment.prepare_supervision(self.root)
        (self.out / "critique_train.jsonl").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "supervision changed"):
            experiment.check_training(self.root)

    def test_failed_or_nonprefix_phase_cannot_be_silently_reused(self):
        self.write_jsonl("draft_raw.jsonl", [{"source_id": 1, "request_status": "success"}])
        with self.assertRaisesRegex(RuntimeError, "exact frozen prefix"):
            experiment.existing_phase(self.root, "draft", list(range(44)))
        self.write_jsonl("draft_raw.jsonl", [{"source_id": 0, "request_status": "failure"}])
        with self.assertRaisesRegex(RuntimeError, "never retry automatically"):
            experiment.existing_phase(self.root, "draft", list(range(44)))

    def test_existing_supervision_manifest_cannot_be_overwritten(self):
        experiment.prepare_supervision(self.root)
        before = (self.out / "training_manifest.json").read_bytes()
        with self.assertRaisesRegex(RuntimeError, "already frozen"):
            experiment.prepare_supervision(self.root)
        self.assertEqual((self.out / "training_manifest.json").read_bytes(), before)

    def test_missing_new_adapter_keeps_all_test_conditions_closed(self):
        experiment.prepare_supervision(self.root)
        for condition in ["base", "matched_teacher", "critique_sft"]:
            with self.assertRaises(FileNotFoundError):
                experiment.evaluate(self.root, condition)
        self.assertFalse((self.out / "evaluation").exists())


    def test_revision_provenance_cannot_point_to_another_teacher_feedback(self):
        self.revisions[0]["critique_sha256"] = "different-feedback"
        self.write_jsonl("revision_raw.jsonl", self.revisions)
        checksum = experiment.digest(self.out / "revision_raw.jsonl")
        self.write_json("revision_summary.json", {"raw_sha256": checksum})
        self.review["revision_raw_sha256"] = checksum
        self.write_json("training_quality_review.json", self.review)
        with self.assertRaisesRegex(RuntimeError, "does not match its own"):
            experiment.prepare_supervision(self.root)

    def test_complete_teacher_model_or_answer_cannot_be_accepted(self):
        self.review["samples"][0]["teacher_no_answer_or_complete_model"] = False
        self.write_json("training_quality_review.json", self.review)
        with self.assertRaisesRegex(RuntimeError, "unsafe revision"):
            experiment.prepare_supervision(self.root)

    def test_duplicate_training_quality_decisions_are_rejected(self):
        self.review["samples"].append(copy.deepcopy(self.review["samples"][0]))
        self.write_json("training_quality_review.json", self.review)
        with self.assertRaisesRegex(RuntimeError, "exactly once"):
            experiment.prepare_supervision(self.root)

    def test_full_model_hidden_in_guidance_is_not_a_critique(self):
        value = {"verdict": "keep", "issues": [], "guidance": [self.label]}
        self.assertFalse(experiment.inspect_critique(json.dumps(value), self.label))
        value["guidance"] = ["x" * 251]
        self.assertFalse(experiment.inspect_critique(json.dumps(value), self.label))


def CounterForTest(rows):
    from collections import Counter
    return Counter(row["source_dataset"] for row in rows)


if __name__ == "__main__":
    unittest.main()
