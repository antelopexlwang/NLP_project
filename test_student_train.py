import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


with patch.dict(sys.modules, {"fcntl": types.SimpleNamespace()}):
    spec = importlib.util.spec_from_file_location("student_train", Path(__file__).with_name("student_train.py"))
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)


class TrainingChecks(unittest.TestCase):
    def test_fixed_training_configuration(self):
        config = json.loads((training.ROOT / training.CONFIG_FILE).read_text(encoding="utf-8"))
        self.assertEqual(config["training_examples"], 44)
        self.assertEqual(config["epochs"], 3)
        self.assertEqual(config["learning_rate"], 0.0001)
        self.assertTrue(config["completion_only_loss"])
        self.assertEqual(config["save_strategy"], "no")
        self.assertEqual(config["new_teacher_accepted_ids"], [103, 123, 136, 151, 152, 214, 495])

    def test_new_teacher_review_has_7_acceptances(self):
        path = training.ROOT / "modeling_challenge" / "teacher_train_review.json"
        review = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(review["samples"]), 12)
        self.assertEqual(sum(row["accept_for_training"] for row in review["samples"]), 7)

    def test_model_versions_and_evaluation_budget_retained(self):
        config = json.loads((training.ROOT / training.CONFIG_FILE).read_text(encoding="utf-8"))
        old = json.loads((training.ROOT / "modeling_eval50" / "before_config.json").read_text(encoding="utf-8"))["configuration"]
        self.assertEqual(config["model_id"], old["student"]["model_id"])
        self.assertEqual(config["evaluation_generation"]["max_new_tokens"], old["student"]["max_new_tokens"])
        self.assertEqual(config["evaluation_generation"]["max_total_tokens"], old["student"]["max_total_tokens"])

    def test_train_and_test_originals_are_disjoint(self):
        root = training.ROOT
        old = training.pilot.load_jsonl(root / "pilot_modeling" / "teacher_train_accepted.jsonl")
        new = json.loads((root / training.CONFIG_FILE).read_text())["new_teacher_accepted_ids"]
        test, _, _ = training.pilot.load_frozen_evaluation(root)
        ids = {row["source_id"] for row in old} | set(new)
        self.assertEqual(len(ids), 44)
        self.assertTrue(ids.isdisjoint({s["source_id"] for s in test["samples"]}))

    def test_train_has_only_prompt_and_teacher_completion(self):
        path = training.ROOT / "student_training" / "train.jsonl"
        if not path.exists():
            self.skipTest("The prepared artifact is not present")
        rows = training.pilot.load_jsonl(path)
        self.assertEqual(len(rows), 44)
        for row in rows:
            self.assertEqual(row["prompt"][0], {"role": "system", "content": training.pilot.SYSTEM_PROMPT})
            self.assertEqual(row["prompt"][1]["role"], "user")
            self.assertEqual(row["completion"][0]["role"], "assistant")
            self.assertTrue(training.pilot.inspect_output(row["completion"][0]["content"], "stop")["schema_valid"])
            self.assertFalse(row["format_conversion"]["semantic_edit"])

    def test_training_artifact_hashes(self):
        path = training.ROOT / "student_training" / "data_manifest.json"
        if not path.exists():
            self.skipTest("The prepared artifact is not present")
        config, rows, manifest = training.check_frozen_training(training.ROOT)
        self.assertEqual(len(rows), manifest["examples"])
        self.assertEqual(manifest["training_data_sha256"], training.data_hash(path.with_name("train.jsonl")))


class BaseKLArtifactChecks(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.temporary = tempfile.TemporaryDirectory(prefix=".base-kl-test-", dir=training.ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name in training.BASE_KL_IMPLEMENTATION_FILES:
            (self.root / name).write_bytes((training.ROOT / name).read_bytes())
        config = json.loads((training.ROOT / training.CONFIG_FILE).read_text(encoding="utf-8"))
        config["training_examples"] = 2
        self.write_json(training.CONFIG_FILE, config)
        self.write_json("day1_selection.json", {"samples": [
            {"source_id": 1, "split": "pilot_train"}, {"source_id": 2, "split": "pilot_train"},
            {"source_id": 3, "split": "pilot_dev"}]})
        self.write_json("modeling_challenge_selection.json", {
            "samples": [{"source_id": 4, "split": "challenge_test"}],
            "quality_exclusions": [{"source_id": 5}]})
        self.write_json("modeling_compositional_selection.json", {"samples": []})
        self.write_json("modeling_eval50_selection.json", {
            "samples": [{"source_id": 4, "split": "evaluation_test"}],
            "original_alias_groups": [{"representative_source_id": 4, "alias_source_ids": [7]}]})
        self.sources = [{"id": i, "question": f"Scenario {i}", "ori_question": f"Original {i}",
                         "answer": "must not enter model inputs"} for i in range(1, 11)]
        self.write_jsonl("ContextMATH/data/MATH-500/SG.jsonl", self.sources)
        rows = [{"source_id": i, "split": "pilot_train", "prompt": [], "completion": []} for i in [1, 2]]
        self.write_jsonl("student_training/train.jsonl", rows)
        self.write_json("student_training/data_manifest.json", {
            "dependency_sha256": {training.CONFIG_FILE: training.data_hash(self.root / training.CONFIG_FILE)},
            "training_data_sha256": training.data_hash(self.root / "student_training/train.jsonl"),
            "examples": 2, "source_ids": [1, 2]})
        self.write_json("student_training/training_result.json", {"source_ids": [1, 2], "seed": 42})
        self.write_json("student_training/adapter/adapter_config.json", {"fixture_only": True})
        self.write_json("modeling_eval50/student_before_raw.json", {"source_id": 4})

    def write_json(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def write_jsonl(self, name, rows):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def freeze(self):
        with patch.object(training.pilot, "emit"):
            return training.freeze_base_kl_experiment(self.root, heldout_size=2)

    def review(self, protocol, decisions=None):
        decisions = decisions or {}
        value = {"protocol_sha256": training.data_hash(self.root / training.BASE_KL_DIRECTORY / "protocol.json"),
                 "model_outputs_used": False, "final_answers_used": False, "difficulty_used_for_selection": False,
                 "source_fields_used": ["question", "ori_question"],
                 "samples": [{"source_id": i, "decision": decisions.get(i, "accept"),
                              "reason": "Synthetic input-quality fixture"} for i in protocol["candidate_order"]]}
        self.write_json(f"{training.BASE_KL_DIRECTORY}/holdout_quality_review.json", value)
        return value

    def seal(self):
        with patch.object(training.pilot, "emit"):
            return training.seal_base_kl_holdout(self.root)

    def test_candidates_exclude_every_historical_role_and_alias(self):
        protocol = self.freeze()
        self.assertEqual(set(protocol["candidate_order"]), {6, 8, 9, 10})
        self.assertEqual(protocol["training_ids"], [1, 2])
        self.assertEqual(protocol["development_ids"], [3])
        self.assertEqual(protocol["kl"]["weight"], 0.01)
        self.assertTrue(set(protocol["candidate_order"]).isdisjoint(protocol["excluded_source_ids"]))
        training.check_base_kl_protocol(self.root)

    def test_existing_protocol_cannot_be_replaced(self):
        self.freeze()
        path = self.root / training.BASE_KL_DIRECTORY / "protocol.json"
        before = path.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "already frozen"):
            self.freeze()
        self.assertEqual(path.read_bytes(), before)

    def test_exact_original_aliases_of_development_are_excluded(self):
        self.sources[-1]["ori_question"] = self.sources[2]["ori_question"]
        self.write_jsonl("ContextMATH/data/MATH-500/SG.jsonl", self.sources)
        self.assertNotIn(10, self.freeze()["candidate_order"])

    def test_backfill_uses_frozen_order_not_quality_ranking(self):
        protocol = self.freeze()
        order = protocol["candidate_order"]
        self.review(protocol, {order[0]: "reject", order[2]: "uncertain"})
        heldout = self.seal()
        self.assertEqual([row["source_id"] for row in heldout["samples"]], [order[1], order[3]])

    def test_quality_review_requires_every_candidate_exactly_once(self):
        protocol = self.freeze()
        review = self.review(protocol)
        review["samples"].pop()
        self.write_json(f"{training.BASE_KL_DIRECTORY}/holdout_quality_review.json", review)
        with self.assertRaisesRegex(RuntimeError, "exactly once"):
            self.seal()

    def test_predictions_cannot_be_used_for_holdout_selection(self):
        protocol = self.freeze()
        review = self.review(protocol)
        review["model_outputs_used"] = True
        self.write_json(f"{training.BASE_KL_DIRECTORY}/holdout_quality_review.json", review)
        with self.assertRaisesRegex(RuntimeError, "model predictions"):
            self.seal()

    def test_insufficient_accepted_pairs_do_not_reduce_target(self):
        protocol = self.freeze()
        self.review(protocol, {i: "uncertain" for i in protocol["candidate_order"]})
        with self.assertRaisesRegex(RuntimeError, "do not lower the target"):
            self.seal()

    def test_holdout_has_only_untouched_scenario_inputs(self):
        protocol = self.freeze()
        self.review(protocol)
        heldout = self.seal()
        for sample in heldout["samples"]:
            self.assertEqual(sample["question"], f"Scenario {sample['source_id']}")
            self.assertNotIn("answer", sample)
            self.assertNotIn("ori_question", sample)
        training.check_base_kl_holdout(self.root, protocol)
        for name, digest in protocol["legacy_artifact_sha256"].items():
            self.assertEqual(training.data_hash(self.root / name), digest)

    def test_historical_artifact_changes_are_rejected(self):
        self.freeze()
        self.write_json("student_training/training_result.json", {"changed": True})
        with self.assertRaisesRegex(RuntimeError, "Protected historical artifact"):
            training.check_base_kl_protocol(self.root)

    def test_kl_parameters_cannot_change_after_freezing(self):
        protocol = self.freeze()
        protocol["kl"]["completion_only"] = False
        self.write_json(f"{training.BASE_KL_DIRECTORY}/protocol.json", protocol)
        with self.assertRaisesRegex(RuntimeError, "KL intervention changed"):
            training.check_base_kl_protocol(self.root)

    def test_holdout_inputs_cannot_gain_answers_or_be_rewritten(self):
        protocol = self.freeze()
        self.review(protocol)
        heldout = self.seal()
        heldout["samples"][0]["answer"] = "leaked"
        self.write_json(f"{training.BASE_KL_DIRECTORY}/heldout.json", heldout)
        with self.assertRaisesRegex(RuntimeError, "answer-free"):
            training.check_base_kl_holdout(self.root, protocol)

    def test_quality_decisions_cannot_change_after_sealing(self):
        protocol = self.freeze()
        review = self.review(protocol)
        self.seal()
        review["samples"][0]["reason"] = "changed after sealing"
        self.write_json(f"{training.BASE_KL_DIRECTORY}/holdout_quality_review.json", review)
        with self.assertRaisesRegex(RuntimeError, "dependencies changed"):
            training.check_base_kl_holdout(self.root, protocol)

    def test_existing_holdout_cannot_be_resealed(self):
        protocol = self.freeze()
        self.review(protocol)
        self.seal()
        with self.assertRaisesRegex(RuntimeError, "already sealed"):
            self.seal()

    def test_training_requires_sealed_holdout_before_loading_models(self):
        self.freeze()
        with self.assertRaisesRegex(RuntimeError, "before training"):
            training.train_base_kl_once(self.root)

    def test_existing_new_training_attempt_is_not_repeated(self):
        protocol = self.freeze()
        self.review(protocol)
        self.seal()
        self.write_json(f"{training.BASE_KL_DIRECTORY}/base_kl_seed42/training_attempt.json", {"fixture": True})
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            training.train_base_kl_once(self.root)

    def test_test_conditions_stay_closed_until_new_adapter_is_final(self):
        protocol = self.freeze()
        self.review(protocol)
        self.seal()
        for condition in ["base", "saved_sft", "base_kl"]:
            with self.assertRaisesRegex(RuntimeError, "before opening any new test"):
                training.evaluate_base_kl_once(self.root, condition)


    def ready_fixture(self):
        protocol = self.freeze()
        self.review(protocol)
        heldout = self.seal()
        return protocol, heldout

    def lock(self):
        with patch.object(training.pilot, "emit"):
            return training.lock_base_kl_implementation(self.root)

    def synthetic_evaluation(self, protocol, heldout):
        parent = f"{training.BASE_KL_DIRECTORY}/modeling_eval80"
        self.write_json(f"{training.BASE_KL_DIRECTORY}/base_kl_seed42/training_result.json", {"synthetic_fixture": True})
        rows = [{"source_id": row["source_id"], "condition": "base", "request_status": "success",
                 "question_sha256": row["question_sha256"],
                 "prompt_sha256": training.pilot.sha256_bytes(training.pilot.SYSTEM_PROMPT.encode("utf-8")),
                 "raw_output": "Synthetic unit-test output"} for row in heldout["samples"]]
        self.write_jsonl(f"{parent}/base_raw.jsonl", rows)
        self.write_json(f"{parent}/base_attempt.json", {
            "protocol_sha256": training.data_hash(self.root / training.BASE_KL_DIRECTORY / "protocol.json"),
            "heldout_sha256": training.data_hash(self.root / training.BASE_KL_DIRECTORY / "heldout.json"),
            "training_result_sha256": training.data_hash(self.root / training.BASE_KL_DIRECTORY / "base_kl_seed42/training_result.json"),
            "generation": protocol["generation"]})
        self.write_json(f"{parent}/base_summary.json", {
            "samples": len(rows), "raw_outputs_sha256": training.data_hash(self.root / parent / "base_raw.jsonl")})
        return self.root / parent / "base_raw.jsonl"

    def test_final_answers_and_difficulty_cannot_enter_quality_selection(self):
        protocol = self.freeze()
        for field in ["final_answers_used", "difficulty_used_for_selection"]:
            review = self.review(protocol)
            review[field] = True
            self.write_json(f"{training.BASE_KL_DIRECTORY}/holdout_quality_review.json", review)
            with self.assertRaisesRegex(RuntimeError, "final answers or difficulty"):
                self.seal()

    def test_quality_source_fields_cannot_include_answer(self):
        protocol = self.freeze()
        review = self.review(protocol)
        review["source_fields_used"].append("answer")
        self.write_json(f"{training.BASE_KL_DIRECTORY}/holdout_quality_review.json", review)
        with self.assertRaisesRegex(RuntimeError, "only the scenario"):
            self.seal()

    def test_quality_overrides_must_belong_to_frozen_candidates(self):
        protocol = self.freeze()
        review = self.review(protocol)
        review["lead_review_overrides"] = [99]
        self.write_json(f"{training.BASE_KL_DIRECTORY}/holdout_quality_review.json", review)
        with self.assertRaisesRegex(RuntimeError, "overrides"):
            self.seal()

    def test_runtime_decoder_budget_is_bound_to_protocol(self):
        self.freeze()
        with patch.object(training.pilot, "MAX_OUTPUT_TOKENS", training.pilot.MAX_OUTPUT_TOKENS + 1):
            with self.assertRaisesRegex(RuntimeError, "generation budget"):
                training.check_base_kl_protocol(self.root)

    def test_implementation_lock_requires_sealed_holdout(self):
        self.freeze()
        with self.assertRaisesRegex(RuntimeError, "before training"):
            self.lock()

    def test_implementation_lock_preserves_data_and_uses_lf(self):
        protocol, _ = self.ready_fixture()
        directory = self.root / training.BASE_KL_DIRECTORY
        before = {name: training.data_hash(directory / name)
                  for name in ["protocol.json", "heldout.json", "holdout_quality_review.json"]}
        manifest = self.lock()
        self.assertEqual(set(manifest["files_sha256"]), set(training.BASE_KL_IMPLEMENTATION_FILES))
        self.assertNotIn(b"\r\n", (directory / "implementation_manifest.json").read_bytes())
        self.assertEqual(before, {name: training.data_hash(directory / name) for name in before})
        training.check_base_kl_implementation(self.root)

    def test_locked_code_cannot_change_before_training(self):
        self.ready_fixture()
        self.lock()
        path = self.root / "modeling_pilot.py"
        path.write_bytes(path.read_bytes() + b"\n# synthetic fixture mutation\n")
        with self.assertRaisesRegex(RuntimeError, "Locked implementation changed"):
            training.check_base_kl_implementation(self.root)

    def test_existing_implementation_lock_cannot_be_replaced(self):
        self.ready_fixture()
        self.lock()
        with self.assertRaisesRegex(RuntimeError, "already locked"):
            self.lock()

    def test_training_requires_implementation_lock(self):
        self.ready_fixture()
        with self.assertRaisesRegex(RuntimeError, "Lock the verified implementation"):
            training.train_base_kl_once(self.root)

    def test_root_attempt_witness_blocks_retraining_after_run_files_are_lost(self):
        self.ready_fixture()
        self.write_json(f"{training.BASE_KL_DIRECTORY}/experiment_started.json", {"synthetic_fixture": True})
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            training.train_base_kl_once(self.root)

    def test_opened_holdout_blocks_retraining_even_without_run_files(self):
        self.ready_fixture()
        self.write_json(f"{training.BASE_KL_DIRECTORY}/modeling_eval80/base_attempt.json", {"synthetic_fixture": True})
        with self.assertRaisesRegex(RuntimeError, "never retrain"):
            training.train_base_kl_once(self.root)

    def test_partial_evaluation_is_preserved_not_regenerated(self):
        protocol, heldout = self.ready_fixture()
        self.write_json(f"{training.BASE_KL_DIRECTORY}/modeling_eval80/base_attempt.json", {"synthetic_fixture": True})
        with self.assertRaisesRegex(RuntimeError, "Incomplete new evaluation"):
            training.check_saved_base_kl_evaluations(self.root, protocol, heldout)

    def test_completed_evaluation_hash_and_inputs_are_verified(self):
        protocol, heldout = self.ready_fixture()
        self.synthetic_evaluation(protocol, heldout)
        self.assertEqual(training.check_saved_base_kl_evaluations(self.root, protocol, heldout), ["base"])

    def test_evaluation_byte_changes_are_detected(self):
        protocol, heldout = self.ready_fixture()
        raw = self.synthetic_evaluation(protocol, heldout)
        raw.write_bytes(raw.read_bytes() + b"\n")
        with self.assertRaisesRegex(RuntimeError, "output hash changed"):
            training.check_saved_base_kl_evaluations(self.root, protocol, heldout)


class BaseKLLossChecks(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required for the numeric loss tests")
        self.torch = torch

    def toy_model(self):
        from contextlib import contextmanager

        torch = self.torch

        class ToyAdapter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = torch.nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(4, 4) / 10,
                                               requires_grad=False)
                self.delta = torch.nn.Parameter(torch.tensor([0.3, -0.1, 0.2, -0.4]))
                self.adapter_enabled = True
                self.forward_modes = []
                self.fail_reference = False

            @contextmanager
            def disable_adapter(self):
                original = self.adapter_enabled
                self.adapter_enabled = False
                try:
                    yield
                finally:
                    self.adapter_enabled = original

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                self.forward_modes.append((self.training, self.adapter_enabled, torch.is_grad_enabled()))
                if self.fail_reference and not self.adapter_enabled:
                    raise RuntimeError("Synthetic reference failure")
                logits = self.base[input_ids]
                if self.adapter_enabled:
                    logits = logits + self.delta
                return types.SimpleNamespace(logits=logits)

        return ToyAdapter()

    def inputs(self):
        return {"input_ids": self.torch.tensor([[0, 1, 2, 3]]),
                "attention_mask": self.torch.ones(1, 4, dtype=self.torch.long),
                "labels": self.torch.tensor([[-100, -100, 2, 3]])}

    def sft_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(inputs["input_ids"], attention_mask=inputs.get("attention_mask"))
        labels = inputs["labels"][:, 1:]
        loss = self.torch.nn.functional.cross_entropy(outputs.logits[:, :-1].reshape(-1, 4),
                                                      labels.reshape(-1), ignore_index=-100, reduction="sum")
        denominator = int((labels != -100).sum()) if num_items_in_batch is None else num_items_in_batch
        loss = loss / denominator
        return (loss, outputs) if return_outputs else loss

    def test_kl_direction_is_student_to_base(self):
        import math

        torch = self.torch
        p = torch.tensor([[[0.8, 0.2], [0.8, 0.2]]]).log()
        q = torch.tensor([[[0.5, 0.5], [0.5, 0.5]]]).log()
        loss = training.masked_completion_kl(p, q, torch.tensor([[-100, 0]]))
        expected = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
        self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_identical_distributions_have_zero_kl(self):
        torch = self.torch
        torch.manual_seed(17)
        logits = torch.randn(2, 5, 7, requires_grad=True)
        labels = torch.tensor([[-100, -100, 1, 2, 3], [-100, -100, -100, 2, 4]])
        loss = training.masked_completion_kl(logits, logits.detach(), labels)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_next_token_completion_mask_and_reference_stop_gradient(self):
        torch = self.torch
        torch.manual_seed(18)
        student = torch.randn(1, 5, 4, requires_grad=True)
        reference = torch.randn(1, 5, 4, requires_grad=True)
        labels = torch.tensor([[-100, -100, 2, 3, -100]])
        loss = training.masked_completion_kl(student, reference, labels)
        loss.backward()
        self.assertIsNone(reference.grad)
        self.assertEqual(student.grad[0, 0].abs().sum().item(), 0.0)
        self.assertEqual(student.grad[0, 3:].abs().sum().item(), 0.0)
        self.assertGreater(student.grad[0, 1:3].abs().sum().item(), 0.0)

    def test_chunking_preserves_full_vocabulary_kl(self):
        torch = self.torch
        torch.manual_seed(19)
        student, reference = torch.randn(2, 9, 11), torch.randn(2, 9, 11)
        labels = torch.ones(2, 9, dtype=torch.long)
        labels[:, :3] = -100
        one = training.masked_completion_kl(student, reference, labels, chunk_tokens=1)
        many = training.masked_completion_kl(student, reference, labels, chunk_tokens=64)
        self.assertAlmostEqual(one.item(), many.item(), places=6)

    def test_gradient_accumulation_denominator_is_respected(self):
        torch = self.torch
        student, reference = torch.randn(1, 4, 4), torch.randn(1, 4, 4)
        labels = self.inputs()["labels"]
        local = training.masked_completion_kl(student, reference, labels)
        accumulated = training.masked_completion_kl(student, reference, labels, num_items_in_batch=8)
        self.assertAlmostEqual(accumulated.item(), local.item() / 4, places=6)

    def test_invalid_shapes_empty_mask_and_denominator_are_rejected(self):
        torch = self.torch
        logits = torch.zeros(1, 4, 4)
        with self.assertRaises(ValueError):
            training.masked_completion_kl(logits, logits[:, :-1], self.inputs()["labels"])
        with self.assertRaises(ValueError):
            training.masked_completion_kl(logits, logits, torch.full((1, 4), -100))
        with self.assertRaises(ValueError):
            training.masked_completion_kl(logits, logits, self.inputs()["labels"], num_items_in_batch=0)
        with self.assertRaises(ValueError):
            training.masked_completion_kl(logits, logits, self.inputs()["labels"], chunk_tokens=0)

    def test_reference_disables_adapter_gradients_and_dropout_mode(self):
        model = self.toy_model().train()
        reference = training.frozen_base_logits(model, self.inputs())
        self.assertFalse(reference.requires_grad)
        self.assertEqual(model.forward_modes, [(False, False, False)])
        self.assertTrue(model.training)
        self.assertTrue(model.adapter_enabled)

    def test_zero_weight_is_exactly_original_sft_without_extra_forward(self):
        model = self.toy_model().train()
        inputs = self.inputs()
        loss, outputs, metrics = training.base_anchored_loss(model, inputs, self.sft_loss, 0.0)
        self.assertEqual(len(model.forward_modes), 1)
        expected = self.sft_loss(model, inputs)
        self.assertEqual(loss.item(), expected.item())
        self.assertEqual(metrics["base_kl"], 0.0)
        self.assertEqual(outputs.logits.shape, (1, 4, 4))
        self.assertIn("labels", inputs)

    def test_anchored_loss_keeps_ce_and_updates_only_adapter(self):
        model = self.toy_model().train()
        inputs = self.inputs()
        loss, outputs, metrics = training.base_anchored_loss(model, inputs, self.sft_loss, 0.01,
                                                            num_items_in_batch=8)
        self.assertAlmostEqual(loss.item(), metrics["cross_entropy"] + 0.01 * metrics["base_kl"], places=6)
        self.assertEqual(model.forward_modes, [(False, False, False), (True, True, True)])
        loss.backward()
        self.assertIsNone(model.base.grad)
        self.assertIsNotNone(model.delta.grad)
        self.assertTrue(self.torch.isfinite(model.delta.grad).all())
        self.assertIn("labels", inputs)

    def test_reference_exception_restores_model_and_adapter_modes(self):
        model = self.toy_model().train()
        model.fail_reference = True
        with self.assertRaisesRegex(RuntimeError, "Synthetic reference failure"):
            training.frozen_base_logits(model, self.inputs())
        self.assertTrue(model.training)
        self.assertTrue(model.adapter_enabled)

    def test_invalid_weights_are_rejected_before_forward(self):
        model = self.toy_model()
        for weight in [-1.0, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                training.base_anchored_loss(model, self.inputs(), self.sft_loss, weight)
        self.assertEqual(model.forward_modes, [])


if __name__ == "__main__":
    unittest.main()
