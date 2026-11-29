import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


with patch.dict(sys.modules, {"fcntl": __import__("types").SimpleNamespace()}):
    spec = importlib.util.spec_from_file_location("pilot", Path(__file__).with_name("modeling_pilot.py"))
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)


class PilotChecks(unittest.TestCase):
    def setUp(self):
        self.good = {name: ["An unsolved condition"] for name in pilot.FIELDS}

    def test_valid_schema(self):
        result = pilot.inspect_output(json.dumps(self.good), "stop")
        self.assertTrue(result["strict_json"])
        self.assertTrue(result["schema_valid"])
        self.assertFalse(result["truncated"])

    def test_no_markdown_repair(self):
        result = pilot.inspect_output("```json\n" + json.dumps(self.good) + "\n```", "stop")
        self.assertFalse(result["strict_json"])

    def test_extra_answer_key_rejected(self):
        result = pilot.inspect_output(json.dumps({**self.good, "answer": 2}), "stop")
        self.assertFalse(result["schema_valid"])

    def test_strings_not_accepted_as_arrays(self):
        self.good["objective"] = "Find a quantity"
        self.assertFalse(pilot.inspect_output(json.dumps(self.good), "stop")["schema_valid"])

    def test_empty_targets_rejected(self):
        self.good["objective"] = [" "]
        self.assertFalse(pilot.inspect_output(json.dumps(self.good), "stop")["schema_valid"])

    def test_duplicate_json_keys_rejected(self):
        self.assertFalse(pilot.inspect_output('{"objective":[],"objective":["x"]}', "stop")["strict_json"])

    def test_truncation_is_not_hidden(self):
        result = pilot.inspect_output(json.dumps(self.good), "length")
        self.assertTrue(result["schema_valid"])
        self.assertTrue(result["truncated"])

    def test_budget_and_cost_bound(self):
        cost = pilot.peak_usage_cost({"prompt_tokens": 100, "completion_tokens": 200})
        self.assertEqual(str(cost), "0.0063")
        self.assertGreater(pilot.request_cost_bound("Scenario"), cost)

    def test_explicit_format_only_conversion(self):
        original = {**self.good, "objective": "Find x; do not calculate it"}
        normalized, wrapped = pilot.normalize_singleton_fields(json.dumps(original))
        self.assertEqual(wrapped, ["objective"])
        self.assertEqual(normalized["objective"], [original["objective"]])
        self.assertFalse(pilot.inspect_output(json.dumps(original), "stop")["schema_valid"])

    def test_conversion_does_not_repair_extra_fields(self):
        normalized, wrapped = pilot.normalize_singleton_fields(json.dumps({**self.good, "answer": 2}))
        self.assertIsNone(normalized)
        self.assertEqual(wrapped, [])

    def test_conversion_rejects_empty_fields(self):
        normalized, _ = pilot.normalize_singleton_fields(json.dumps({**self.good, "objective": " "}))
        self.assertIsNone(normalized)

    def test_pilot_inputs_are_disjoint(self):
        root = Path(__file__).parent
        selection, sources, source_file = pilot.load_inputs(root)
        self.assertEqual(len(selection["samples"]), 50)
        self.assertEqual(len(sources), 262)
        self.assertTrue(source_file.is_file())

    def test_challenge_split_is_disjoint_and_reproducible(self):
        root = Path(__file__).parent
        selection, _, _ = pilot.load_inputs(root, "modeling_challenge_selection.json")
        self.assertEqual(selection["counts"], {"challenge_train": 12, "challenge_dev": 6, "challenge_test": 6})
        for group, (test_count, dev_count) in selection["split_policy"]["quotas_test_dev"].items():
            rows = sorted([s for s in selection["samples"] if s["stratum"] == group],
                          key=lambda s: pilot.sha256_bytes(("ContextMATH-structure-challenge-v1:" + str(s["source_id"])).encode()))
            expected = (["challenge_test"] * test_count + ["challenge_dev"] * dev_count
                        + ["challenge_train"] * (len(rows) - test_count - dev_count))
            self.assertEqual([s["split"] for s in rows], expected)

    def test_generation_cannot_use_holdout(self):
        selection, _, _ = pilot.load_inputs(Path(__file__).parent, "modeling_challenge_selection.json")
        for role in ["student", "teacher", "teacher_dev"]:
            altered = json.loads(json.dumps(selection))
            altered["generation_splits"][role] = "challenge_test"
            with self.assertRaises(RuntimeError):
                pilot.generation_split(altered, role)

    def test_legacy_configuration_is_unchanged(self):
        root = Path(__file__).parent
        selection, _, source = pilot.load_inputs(root)
        original = json.loads((root / "pilot_modeling" / "config.json").read_text())["configuration"]
        read_bytes = Path.read_bytes
        with patch.object(Path, "read_bytes", lambda p: b"model-manifest" if p.name == "model_manifest.json" else read_bytes(p)):
            configuration = pilot.expected_config(root, selection, source)
        configuration["model_manifest_sha256"] = original["model_manifest_sha256"]
        configuration["student"]["model_path"] = Path(configuration["student"]["model_path"]).as_posix()
        self.assertEqual(configuration, original)

    def test_rules_changes_are_rejected(self):
        read_bytes = Path.read_bytes
        with patch.object(Path, "read_bytes", lambda p: b"changed" if p.name == "modeling_challenge_rules.json" else read_bytes(p)):
            with self.assertRaises(RuntimeError):
                pilot.load_inputs(Path(__file__).parent, "modeling_challenge_selection.json")

    def test_frozen_evaluation_has_50_answer_free_questions(self):
        manifest, records, source = pilot.load_frozen_evaluation(Path(__file__).parent)
        self.assertEqual(len(records), 50)
        self.assertEqual(len({r["source_id"] for r in records}), 50)
        self.assertEqual(manifest["composition"]["modeling_level_counts"], {"standard": 30, "complex": 20})
        self.assertTrue(source.is_file())
        for record in records:
            self.assertEqual(set(record), {"source_dataset", "source_id", "source_line", "split", "question"})
            self.assertEqual(record["split"], "evaluation_test")
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
        self.assertEqual(pilot.sha256_bytes(text.encode("utf-8")), manifest["questions_sha256"])

    def test_evaluation_retains_previous_holdout_only(self):
        root = Path(__file__).parent
        manifest, records, _ = pilot.load_frozen_evaluation(root)
        ids = {r["source_id"] for r in records}
        prior = json.loads((root / "modeling_challenge_selection.json").read_text())
        held_out = {s["source_id"] for s in prior["samples"] if s["split"] == "challenge_test"}
        self.assertEqual(set(manifest["previous_holdout_ids"]), held_out)
        self.assertEqual(ids & {s["source_id"] for s in prior["samples"]}, held_out)
        self.assertEqual(len(ids - held_out), 44)
        aliases = {i for group in manifest["original_alias_groups"] for i in group["alias_source_ids"]}
        self.assertTrue(ids.isdisjoint(aliases))

    def test_evaluation_source_changes_are_rejected(self):
        read_bytes = Path.read_bytes
        with patch.object(Path, "read_bytes", lambda p: b"changed" if p.name == "SG.jsonl" else read_bytes(p)):
            with self.assertRaises(RuntimeError):
                pilot.load_frozen_evaluation(Path(__file__).parent)

    def test_duplicate_evaluation_original_is_rejected(self):
        root = Path(__file__).parent
        altered = json.loads((root / "modeling_eval50_selection.json").read_text())
        altered["samples"][0] = altered["samples"][1]
        read_text = Path.read_text
        with patch.object(Path, "read_text", lambda p, **kw: json.dumps(altered) if p.name == "modeling_eval50_selection.json" else read_text(p, **kw)):
            with self.assertRaises(RuntimeError):
                pilot.load_frozen_evaluation(root)

    def test_evaluation_original_and_alias_cannot_enter_training(self):
        root = Path(__file__).parent
        evaluation, _, source = pilot.load_frozen_evaluation(root)
        raw = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        lines = {row["id"]: i for i, row in enumerate(raw, 1)}
        for source_id in [89, 299]:
            with self.subTest(source_id=source_id):
                altered = json.loads((root / "day1_selection.json").read_text())
                altered["samples"][0]["source_id"] = source_id
                altered["samples"][0]["source_line"] = lines[source_id]
                read_text = Path.read_text
                with patch.object(pilot, "load_frozen_evaluation", return_value=(evaluation, [], source)):
                    with patch.object(Path, "read_text", lambda p, **kw: json.dumps(altered) if p.name == "day1_selection.json" else read_text(p, **kw)):
                        with self.assertRaises(RuntimeError):
                            pilot.load_inputs(root)

    def test_generation_cannot_consume_frozen_evaluation(self):
        manifest, _, _ = pilot.load_frozen_evaluation(Path(__file__).parent)
        for role in ["student", "teacher", "teacher_dev"]:
            altered = json.loads(json.dumps(manifest))
            altered["generation_splits"] = {role: "evaluation_test"}
            with self.assertRaises(RuntimeError):
                pilot.generation_split(altered, role)

    def _before_fixture(self, record=None):
        source = record or {"source_dataset": "unit-test", "source_id": 7, "source_line": 1,
                            "split": "evaluation_test", "question": "Fixture question."}
        row = pilot.record_base(source, {"source_dataset": source["source_dataset"]}, source["question"], "student_unmodified")
        raw = json.dumps(self.good)
        row.update(request_status="success", model_id=pilot.MODEL_ID, raw_output=raw, finish_reason="stop",
                   task_specific_adapter=None, parameters_updated=False, before_configuration_sha256="config",
                   prompt_tokens=4, completion_tokens=2, elapsed_seconds=0.01, peak_allocated_gib=7.0)
        row.update(pilot.inspect_output(raw, "stop"))
        return source, row

    def test_before_configuration_follows_original_settings(self):
        root = Path(__file__).parent
        original = json.loads((root / "modeling_challenge" / "config.json").read_text())["configuration"]
        configuration = pilot.eval50_before_configuration(root, {"torch": "2.6.0"}, "unit-test", "12.4", original["model_manifest_sha256"])
        self.assertEqual(configuration["student"], original["student"])
        self.assertEqual(configuration["system_prompt"], original["system_prompt"])
        self.assertFalse(configuration["parameters_updated"])
        self.assertEqual(configuration["teacher_api_calls"], 0)

    def test_before_configuration_rejects_changed_parent(self):
        root = Path(__file__).parent
        parent = json.loads((root / "modeling_challenge" / "config.json").read_text())
        digest = parent["configuration"]["model_manifest_sha256"]
        parent["configuration"]["student"]["max_new_tokens"] = 512
        read_text = Path.read_text
        with patch.object(Path, "read_text", lambda p, **kw: json.dumps(parent) if p.name == "config.json" and p.parent.name == "modeling_challenge" else read_text(p, **kw)):
            with self.assertRaises(RuntimeError):
                pilot.eval50_before_configuration(root, {}, "unit-test", "12.4", digest)

    def test_before_records_keep_frozen_identity(self):
        source, row = self._before_fixture()
        self.assertEqual(pilot.validate_eval50_before_rows([row], [source], "config"), {source["source_id"]})

    def test_before_records_reject_input_or_config_changes(self):
        for field in ["question_sha256", "before_configuration_sha256", "prompt_sha256"]:
            with self.subTest(field=field):
                source, row = self._before_fixture()
                row[field] = "changed"
                with self.assertRaises(RuntimeError):
                    pilot.validate_eval50_before_rows([row], [source], "config")

    def test_before_records_reject_adapter_or_training(self):
        for field, value in [("task_specific_adapter", "unexpected-adapter"), ("parameters_updated", True)]:
            with self.subTest(field=field):
                source, row = self._before_fixture()
                row[field] = value
                with self.assertRaises(RuntimeError):
                    pilot.validate_eval50_before_rows([row], [source], "config")

    def test_before_failed_and_duplicate_records_are_not_retried(self):
        source, row = self._before_fixture()
        with self.assertRaises(RuntimeError):
            pilot.validate_eval50_before_rows([row, row], [source], "config")
        row["request_status"] = "generation_error"
        with self.assertRaises(RuntimeError):
            pilot.validate_eval50_before_rows([row], [source], "config")

    def test_before_ledger_blocks_uncertain_or_repeated_attempts(self):
        event = {"event": "sample_started", "source_id": 7}
        with self.assertRaises(RuntimeError):
            pilot.validate_eval50_before_events([event], set(), {7})
        with self.assertRaises(RuntimeError):
            pilot.validate_eval50_before_events([event, event], {7}, {7})
        pilot.validate_eval50_before_events([event], {7}, {7})

    def test_before_summary_does_not_claim_semantic_accuracy(self):
        manifest, records, _ = pilot.load_frozen_evaluation(Path(__file__).parent)
        rows = [self._before_fixture(record)[1] for record in records]
        summary = pilot.eval50_before_summary(rows, manifest, "raw", "config")
        self.assertEqual(summary["samples"], 50)
        self.assertEqual(summary["strict_schema_valid"], 50)
        self.assertIsNone(summary["semantic_accuracy"])
        self.assertFalse(summary["semantic_review_performed"])
        self.assertFalse(summary["parameters_updated"])
        self.assertEqual(summary["by_modeling_level"]["standard"]["samples"], 30)

    def test_before_summary_rejects_incomplete_baseline(self):
        manifest, records, _ = pilot.load_frozen_evaluation(Path(__file__).parent)
        rows = [self._before_fixture(record)[1] for record in records[:-1]]
        with self.assertRaises(RuntimeError):
            pilot.eval50_before_summary(rows, manifest, "raw", "config")


if __name__ == "__main__":
    unittest.main()
