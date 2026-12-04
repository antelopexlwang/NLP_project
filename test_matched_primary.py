import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matched_primary as primary


class SourceAndGroupingTests(unittest.TestCase):
    def test_read_sources_projects_only_question_and_metadata(self):
        manifest, rows = primary.read_sources(primary.ROOT)
        self.assertEqual(len(rows), 5000)
        self.assertEqual(len({r["sample_key"] for r in rows}), 5000)
        self.assertEqual(manifest["permitted_read_columns"], list(primary.COLUMNS))
        self.assertTrue(all(not set(r) & {"solution", "answer"} for r in rows))
        self.assertTrue(all(r["question_sha256"] == primary.hashlib.sha256(r["question"].encode()).hexdigest() for r in rows))

    def test_same_numeric_id_from_different_subjects_is_not_a_single_source(self):
        _, rows = primary.read_sources(primary.ROOT)
        first = [r for r in rows if r["source_row_index"] == 0]
        self.assertEqual(len(first), 7)
        self.assertEqual(len({r["sample_key"] for r in first}), 7)
        self.assertEqual(len({r["source_id"] for r in first}), 7)

    def test_numbers_only_variants_are_grouped_without_altering_question(self):
        first = "A box has 12 red and 8 blue balls; choose 3 balls."
        second = "A box has 20 red and 5 blue balls; choose 4 balls."
        before = first
        self.assertEqual(primary.template_key(first), primary.template_key(second))
        self.assertNotEqual(primary.template_key("x + 1"), primary.template_key("x - 1"))
        self.assertEqual(first, before)
        self.assertEqual(primary.original_key("a\n b"), primary.original_key("a b"))

    def test_distribution_quotas_sum_to_100_and_are_predeclared_from_37(self):
        counts = {"A | Level 4": 12, "B | Level 5": 11, "C | Level 4": 14}
        first = primary.allocate(counts)
        self.assertEqual(first, primary.allocate(counts))
        self.assertEqual(sum(first.values()), 100)
        self.assertTrue(all(abs(first[k] - 100 * n / 37) < 1 for k, n in counts.items()))
        with self.assertRaises(RuntimeError):
            primary.allocate({"A": 36})

    def test_candidate_order_has_no_historical_originals_or_numbers_only_variants(self):
        _, pool, quotas, basis, _, _, _ = primary.candidates(primary.ROOT)
        _, old = primary.historical_originals(primary.ROOT)
        old_keys = {primary.original_key(t) for t in old}
        old_templates = {primary.template_key(t) for t in old}
        rows = [r for group in pool.values() for r in group]
        self.assertEqual(sum(quotas.values()), 100)
        self.assertEqual(sum(basis.values()), 37)
        self.assertEqual(len(rows), len({primary.template_key(r["question"]) for r in rows}))
        self.assertTrue(all(primary.original_key(r["question"]) not in old_keys for r in rows))
        self.assertTrue(all(primary.template_key(r["question"]) not in old_templates for r in rows))
        self.assertTrue(all(r["level"] in {"Level 4", "Level 5"} for r in rows))
        self.assertTrue(all(len(pool[g]) >= q for g, q in quotas.items()))


class QualityAndRunGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix=".matched-primary-test-", dir=primary.ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / primary.DIRECTORY
        self.out.mkdir()
        (self.out / "source_manifest.json").write_text("{}", encoding="utf-8")
        (self.out / "protocol.json").write_text("{}", encoding="utf-8")
        self.group = "Synthetic | Level 4"
        self.rows = [{"sample_key": f"synthetic#{i}", "source_dataset": "synthetic",
                      "source_id": str(i), "subject": "Synthetic", "level": "Level 4",
                      "question": f"Original object name_{chr(65 + i // 26)}{chr(65 + i % 26)} with uniquely stated conditions.",
                      "question_sha256": str(i)} for i in range(105)]
        self.pool = {self.group: self.rows}
        self.protocol = {"candidate_order": {self.group: [r["sample_key"] for r in self.rows]},
                         "initial_quality_review_keys": [r["sample_key"] for r in self.rows[:100]],
                         "primary_stratum_quotas": {self.group: 100}}
        (self.out / "candidate_inputs.json").write_text(json.dumps({"samples": self.rows[:100], "source_solution_included": False}), encoding="utf-8")
        self.decisions = [{"sample_key": r["sample_key"], "candidate_index": i, "source_id": r["source_id"],
                           "decision": "accept", "task_style": "mathematical_relational", "reason": "Self-contained original verbal task.",
                           "required": ["Preserve the stated relation."], "target": "The requested quantity"} for i, r in enumerate(self.rows[:100])]
        self.source_patch = patch.object(primary, "read_sources", return_value=({}, self.rows))
        self.source_patch.start()
        self.addCleanup(self.source_patch.stop)
        self.save_review()
        self.patch = patch.object(primary, "check_protocol", return_value=(self.protocol, self.pool))
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.emit = patch.object(primary.pilot, "emit")
        self.emit.start()
        self.addCleanup(self.emit.stop)

    def save_review(self):
        value = {"protocol_sha256": primary.digest(self.out / "protocol.json"),
                 "candidate_inputs_sha256": primary.digest(self.out / "candidate_inputs.json"),
                 "model_outputs_used": False, "source_solution_used": False, "samples": self.decisions}
        (self.out / "quality_review_batch01.json").write_text(json.dumps(value), encoding="utf-8")

    def test_duplicate_and_unknown_quality_decisions_are_rejected(self):
        self.decisions.append(copy.deepcopy(self.decisions[0]))
        self.save_review()
        with self.assertRaisesRegex(RuntimeError, "Duplicate or unknown"):
            primary.quality_decisions(self.root, self.protocol)
        self.decisions[-1]["sample_key"] = "unknown#1"
        self.save_review()
        with self.assertRaisesRegex(RuntimeError, "Duplicate or unknown"):
            primary.quality_decisions(self.root, self.protocol)

    def test_model_or_solution_based_selection_is_rejected(self):
        for key in ["model_outputs_used", "source_solution_used"]:
            value = json.loads((self.out / "quality_review_batch01.json").read_text())
            value[key] = True
            (self.out / "quality_review_batch01.json").write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "input-only"):
                primary.quality_decisions(self.root, self.protocol)
            self.save_review()

    def test_sealing_keeps_exactly_100_originals_without_rewriting(self):
        heldout = primary.seal(self.root)
        self.assertEqual(len(heldout["samples"]), 100)
        actual = {r["sample_key"]: r for r in heldout["samples"]}
        self.assertEqual(actual, {r["sample_key"]: r for r in self.rows[:100]})
        self.assertFalse(heldout["model_outputs_used_for_selection"])
        self.assertFalse(heldout["source_solution_included"])
        before = (self.out / "heldout.json").read_bytes()
        with self.assertRaisesRegex(RuntimeError, "already sealed"):
            primary.seal(self.root)
        self.assertEqual((self.out / "heldout.json").read_bytes(), before)

    def test_rejected_questions_are_not_force_accepted_to_fill_target(self):
        self.decisions[0]["decision"] = "reject"
        self.save_review()
        with self.assertRaisesRegex(RuntimeError, "backfill"):
            primary.seal(self.root)
        self.assertFalse((self.out / "heldout.json").exists())
        extra = primary.request_backfill(self.root)
        self.assertEqual([r["sample_key"] for r in extra], [r["sample_key"] for r in self.rows[100:104]])

    def test_unreviewed_earlier_candidate_cannot_be_skipped(self):
        self.protocol["initial_quality_review_keys"] = []
        self.decisions = self.decisions[1:] + [{"sample_key": self.rows[100]["sample_key"], "decision": "accept",
                                              "reason": "Self-contained.", "required": ["Relation"], "target": "Quantity"}]
        with self.assertRaisesRegex(RuntimeError, "earlier originals"):
            primary.selected_originals(self.protocol, self.pool, {r["sample_key"]: r for r in self.decisions})

    def test_frozen_review_or_heldout_content_cannot_change(self):
        primary.seal(self.root)
        self.protocol["source_manifest_sha256"] = primary.digest(self.out / "source_manifest.json")
        (self.out / "quality_review_batch01.json").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "source review changed"):
            primary.check_holdout(self.root)

    def test_requested_candidate_identity_must_match_the_source(self):
        self.decisions[0]["source_id"] = "wrong-source"
        self.save_review()
        with self.assertRaisesRegex(RuntimeError, "source identity"):
            primary.quality_decisions(self.root, self.protocol)

    def test_pending_backfill_is_not_requested_twice(self):
        self.decisions[0]["decision"] = "reject"
        self.save_review()
        primary.request_backfill(self.root)
        self.assertEqual(primary.request_backfill(self.root), [])
        self.assertEqual(len(list(self.out.glob("backfill_inputs*.json"))), 1)

    def test_reference_is_reconstructed_from_source_only_decisions(self):
        primary.seal(self.root)
        value = json.loads((self.out / "review_reference.json").read_text(encoding="utf-8"))
        value["samples"][0]["target"] = "changed target"
        (self.out / "review_reference.json").write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "semantic reference"):
            primary.check_holdout(self.root)

    def test_no_training_before_context_and_primary_seal_gate(self):
        with patch.object(primary, "check_locked", return_value=({}, {"samples": []})), \
                patch.object(primary.critique, "train_once") as run:
            with self.assertRaises(FileNotFoundError):
                primary.train_once(self.root, "critique_sft")
            run.assert_not_called()
            with self.assertRaises(ValueError):
                primary.train_once(self.root, "base")
            run.assert_not_called()

    def test_primary_evaluation_closed_before_both_results_and_reload(self):
        with patch.object(primary, "check_locked", return_value=({}, {"samples": []})), \
                patch.object(primary.critique, "check_training", return_value=({}, {}, [], {})), \
                patch.object(primary.critique, "check_adapter", return_value=self.out / "missing_adapter"):
            with self.assertRaises(FileNotFoundError):
                primary.check_final_arms(self.root)
        self.assertFalse((self.out / "evaluation").exists())


class FixedArmAndPrefixTests(unittest.TestCase):
    def test_fixed_training_result_is_revalidated_not_just_hashed(self):
        expected = list(range(37))
        result = {"condition": "critique_sft", "examples": 37, "optimizer_steps": 30, "seed": 42,
                  "epochs": 3.0, "source_ids": expected, "adapter_weights_changed": True,
                  "base_weights_updated": False, "training_loss": 0.5}
        primary.validate_training_result(result, "critique_sft", expected)
        for field, bad in [("examples", 44), ("optimizer_steps", 33), ("epochs", 4), ("seed", 43),
                           ("condition", "matched_teacher"), ("base_weights_updated", True)]:
            changed = {**result, field: bad}
            with self.assertRaises(RuntimeError):
                primary.validate_training_result(changed, "critique_sft", expected)

    def test_saved_primary_prefix_keeps_question_condition_and_weight_identity(self):
        source = {"sample_key": "native#1", "source_id": "subject/test/1", "source_dataset": "native",
                  "question_sha256": "original-question"}
        config = {"condition": "base", "protocol_sha256": "fixed-protocol", "heldout_sha256": "sealed-test",
                  "matched_result_sha256": {"critique_sft": "student-weights", "matched_teacher": "teacher-weights"}}
        row = {**source, **config, "request_status": "success",
               "configuration_sha256": primary.hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()}
        primary.validate_saved_prefix([row], [source], config)
        for field, bad in [("condition", "critique_sft"), ("question_sha256", "different-question"),
                           ("matched_result_sha256", {}), ("configuration_sha256", "different-config")]:
            with self.assertRaises(RuntimeError):
                primary.validate_saved_prefix([{**row, field: bad}], [source], config)
        with self.assertRaises(RuntimeError):
            primary.validate_saved_prefix([row, row], [source], config)


if __name__ == "__main__":
    unittest.main()
