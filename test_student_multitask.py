import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import student_multitask as multitask


class TaskIsolationTests(unittest.TestCase):
    def setUp(self):
        self.labels = [{"source_id": i, "source_dataset": "synthetic",
                        "prompt": [{"role": "system", "content": "Model this scenario."},
                                   {"role": "user", "content": f"Original scenario {i}."}],
                        "completion": [{"role": "assistant", "content": f"Modeling answer {i}."}]}
                       for i in range(37)]
        self.sources = [{"source_id": i, "native_solution": f"A training-only solution for scenario {i}."} for i in range(37)]

    def test_same_originals_and74_units_per_condition(self):
        conditions = multitask.build_preflight_units(self.labels, self.sources)
        for rows in conditions.values():
            self.assertEqual(len(rows), 74)
            self.assertEqual(len({row["unit_id"] for row in rows}), 74)
            self.assertEqual({row["source_id"] for row in rows}, set(range(37)))
        self.assertEqual({r["task"] for r in conditions["modeling_repeated"]}, {"modeling"})
        self.assertEqual(sum(r["task"] == "modeling" for r in conditions["modeling_plus_solving"]), 37)
        self.assertEqual(multitask.math.ceil(74 / 4) * 3, 57)

    def test_auxiliary_task_keeps_scenario_and_never_puts_solution_in_prompt(self):
        before = copy.deepcopy(self.labels)
        conditions = multitask.build_preflight_units(self.labels, self.sources)
        for i, label in enumerate(self.labels):
            model = conditions["modeling_plus_solving"][2 * i]
            solve = conditions["modeling_plus_solving"][2 * i + 1]
            self.assertEqual(model["prompt"], label["prompt"])
            self.assertEqual(model["completion"], label["completion"])
            self.assertEqual(solve["prompt"][1], label["prompt"][1])
            self.assertEqual(solve["prompt"][0]["content"], multitask.SOLVE_SYSTEM)
            self.assertNotIn("training-only solution", json.dumps(solve["prompt"]))
            self.assertEqual(solve["task"], "solving_candidate_not_training_ready")
        self.assertEqual(self.labels, before)

    def test_paired_sampler_keeps_equal_task_slots_including_last_update(self):
        rows = multitask.build_preflight_units(self.labels, self.sources)["modeling_plus_solving"]
        for epoch in range(3):
            groups = multitask.paired_update_groups(rows, epoch=epoch)
            self.assertEqual(len(groups), 19)
            self.assertEqual(sorted(i for group in groups for i in group), list(range(74)))
            self.assertEqual(len(groups[-1]), 2)
            for group in groups:
                self.assertEqual(sum(rows[i]["task"] == "modeling" for i in group) * 2, len(group))
        with self.assertRaises(ValueError):
            multitask.paired_update_groups(rows[:-1])

    def test_wrong_or_duplicate_auxiliary_originals_are_rejected(self):
        with self.assertRaises(RuntimeError):
            multitask.build_preflight_units(self.labels, self.sources[:-1])
        with self.assertRaises(RuntimeError):
            multitask.build_preflight_units(self.labels, self.sources + [self.sources[0]])

    def test_completion_mask_excludes_all_prompt_tokens(self):
        self.assertEqual(multitask.completion_labels([1, 2], [1, 2, 3, 4]), [-100, -100, 3, 4])
        for prefix, full in [([], [1]), ([1], [1]), ([1], [2, 3])]:
            with self.assertRaises(ValueError):
                multitask.completion_labels(prefix, full)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch is needed for numeric loss tests")
class EqualTaskLossTests(unittest.TestCase):
    def test_sequence_mean_not_global_token_mean(self):
        import torch
        import torch.nn.functional as F

        logits = torch.zeros(2, 4, 3, requires_grad=True)
        with torch.no_grad():
            logits[0, 0, 1] = 4
        labels = torch.tensor([[-100, 1, -100, -100], [-100, 0, 1, 0]])
        first = F.cross_entropy(logits[0, :1], labels[0, 1:2])
        second = F.cross_entropy(logits[1, :3], labels[1, 1:])
        value = multitask.sequence_mean_loss(logits, labels)
        self.assertTrue(torch.allclose(value, (first + second) / 2))
        self.assertFalse(torch.allclose(value, (first + 3 * second) / 4))
        value.backward()
        self.assertEqual(logits.grad[0, 1:].abs().sum().item(), 0)
        self.assertGreater(logits.grad[0, 0].abs().sum().item(), 0)

    def test_missing_completion_does_not_become_nan_or_fake_zero_loss(self):
        import torch

        with self.assertRaises(ValueError):
            multitask.sequence_mean_loss(torch.zeros(1, 3, 2), torch.full((1, 3), -100))


class QualityGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix=".multitask-test-", dir=multitask.ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / multitask.DIRECTORY
        self.out.mkdir()
        self.design = {"source_ids": list(range(37)), "source_solutions_sha256": "synthetic-bank"}
        (self.out / "design.json").write_text(json.dumps(self.design), encoding="utf-8")
        self.labels = [{"source_id": i, "source_dataset": "synthetic", "prompt": [{"role": "system", "content": "Model the scenario."}, {"role": "user", "content": str(i)}],
                        "completion": [{"role": "assistant", "content": "model"}]} for i in range(37)]
        self.bank = {"samples": [{"source_id": i, "native_solution": "solution"} for i in range(37)]}
        self.reviews = [{"source_id": i, "decision": "direct_reuse", "solution_correct": True,
                         "scenario_equivalent": True, "standalone_variable_binding": True,
                         "note": "Synthetic quality record.", "warnings": []} for i in range(37)]
        self.mock = patch.object(multitask, "check_bank", return_value=(self.bank, self.design, self.labels))
        self.mock.start()
        self.addCleanup(self.mock.stop)
        self.save_reviews()

    def save_reviews(self):
        (self.out / "solution_review_batch01.json").write_text(json.dumps({"source_solutions_sha256": "synthetic-bank",
                    "heldout_solutions_used": False, "samples": self.reviews}), encoding="utf-8")

    def test_unmapped_solution_keeps_training_gate_closed(self):
        self.reviews[0].update(decision="needs_adaptation", standalone_variable_binding=False)
        self.save_reviews()
        result = multitask.prepare(self.root)
        self.assertFalse(result["all37_auxiliary_labels_ready"])
        self.assertFalse(result["training_allowed"])
        self.assertEqual(result["not_ready_ids"], [0])
        self.assertTrue(multitask.load(self.out / "preflight_units.json")["tokenization_only"])

    def test_direct_reuse_needs_all_three_explicit_positive_checks(self):
        self.reviews[0]["scenario_equivalent"] = None
        self.save_reviews()
        with self.assertRaises(RuntimeError):
            multitask.prepare(self.root)

    def test_duplicate_or_missing_quality_record_is_rejected(self):
        self.reviews.append(dict(self.reviews[0]))
        self.save_reviews()
        with self.assertRaises(RuntimeError):
            multitask.prepare(self.root)

    def test_even_complete_data_is_not_authorization_to_train_on_exposed_test(self):
        result = multitask.prepare(self.root)
        self.assertTrue(result["all37_auxiliary_labels_ready"])
        self.assertFalse(result["fresh_evaluation_protocol_ready"])
        self.assertFalse(result["training_allowed"])
        self.assertFalse(result["training_started"])


if __name__ == "__main__":
    unittest.main()
