import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import student_audit as audit


class EvidenceContractTests(unittest.TestCase):
    def setUp(self):
        self.scenario = "A quantity x equals one. Find x without changing its meaning."
        self.reference = "Let x=1. Determine x."
        self.contract = {"source_status": "consistent", "source_issues": [],
                         "variables": [{"symbol": "x", "role": "given quantity", "domain": "real",
                                        "evidence": "quantity x"}],
                         "facts": [{"id": "F01", "kind": "data", "statement": "x=1",
                                    "scenario_quote": "x equals one", "reference_quote": "x=1"},
                                   {"id": "F02", "kind": "target", "statement": "Find x",
                                    "scenario_quote": "Find x", "reference_quote": "Determine x"}],
                         "target": "The quantity x"}
        self.draft = json.dumps({"objects_and_variables": ["x denotes the quantity"],
                                 "domains_and_ranges": ["x is real"],
                                 "relations_and_constraints": ["x=1"], "objective": ["Find x"]})
        self.value = {"verdict": "keep", "source_status": "consistent",
                      "statement_checks": [{"field": row["field"], "index": row["index"],
                                            "status": "supported", "fact_ids": ["F02" if row["field"] == "objective" else "F01"],
                                            "reason": "The source explicitly defines this quantity."}
                                           for row in audit.draft_statements(self.draft)],
                      "missing_fact_ids": [],
                      "global_checks": {name: {"status": "pass", "evidence": "All given roles and conditions are preserved."}
                                        for name in audit.GLOBAL_CHECKS},
                      "issues": [], "guidance": ["Preserve the equivalent formulation."]}

    def test_source_reconstruction_never_sees_student_draft(self):
        messages = audit.contract_messages(self.scenario, self.reference)
        content = json.loads(messages[1]["content"])
        self.assertEqual(set(content), {"scenario", "reference_problem"})
        self.assertEqual(messages[0]["content"], audit.CONTRACT_PROMPT)
        self.assertNotIn("student_draft", content)
        self.assertNotIn("answer", content)

    def test_exact_source_citations_and_target_are_required(self):
        value = audit.parse_contract(json.dumps(self.contract), self.scenario, self.reference)
        self.assertEqual(value, self.contract)
        for invalid in [dict(self.contract, target=""), dict(self.contract, facts=[]),
                        dict(self.contract, source_status="mismatch")]:
            with self.assertRaises(ValueError):
                audit.parse_contract(json.dumps(invalid), self.scenario, self.reference)
        invalid = copy.deepcopy(self.contract)
        invalid["facts"][0]["scenario_quote"] = "invented source quote"
        with self.assertRaises(ValueError):
            audit.parse_contract(json.dumps(invalid), self.scenario, self.reference)

    def test_nonunique_symbols_and_fact_ids_are_rejected(self):
        for field in ["variables", "facts"]:
            invalid = copy.deepcopy(self.contract)
            invalid[field].append(copy.deepcopy(invalid[field][0]))
            with self.assertRaises(ValueError):
                audit.parse_contract(json.dumps(invalid), self.scenario, self.reference)

    def test_source_ambiguity_must_be_retained_not_filled_from_reference(self):
        contract = copy.deepcopy(self.contract)
        contract["source_status"] = "ambiguous"
        contract["source_issues"] = [{"scenario_quote": "quantity x", "reference_quote": "x=1",
                                     "issue": "The scenario does not bind x unambiguously."}]
        self.assertEqual(audit.parse_contract(json.dumps(contract), self.scenario, self.reference), contract)
        with self.assertRaisesRegex(ValueError, "silently erased"):
            audit.parse_audit(json.dumps(self.value), self.draft, contract, self.scenario)
        value = copy.deepcopy(self.value)
        value["source_status"] = "ambiguous"
        value["verdict"] = "uncertain"
        value["global_checks"]["source_sufficiency"] = {"status": "uncertain", "evidence": "The source relation is ambiguous."}
        self.assertEqual(audit.parse_audit(json.dumps(value), self.draft, contract, self.scenario), value)

    def test_every_statement_including_extra_constraints_must_be_checked(self):
        self.assertEqual(audit.parse_audit(json.dumps(self.value), self.draft, self.contract, self.scenario), self.value)
        invalid = copy.deepcopy(self.value)
        invalid["statement_checks"].pop()
        with self.assertRaisesRegex(ValueError, "exactly once"):
            audit.parse_audit(json.dumps(invalid), self.draft, self.contract, self.scenario)
        invalid = copy.deepcopy(self.value)
        invalid["statement_checks"].append(copy.deepcopy(invalid["statement_checks"][0]))
        with self.assertRaisesRegex(ValueError, "exactly once"):
            audit.parse_audit(json.dumps(invalid), self.draft, self.contract, self.scenario)

    def test_keep_cannot_ignore_contradictions_or_missing_facts(self):
        for mutation in ["contradicted", "missing", "global_fail"]:
            value = copy.deepcopy(self.value)
            if mutation == "contradicted":
                value["statement_checks"][2]["status"] = "contradicted"
            elif mutation == "missing":
                value["missing_fact_ids"] = ["F02"]
            else:
                value["global_checks"]["target_identity"]["status"] = "fail"
            with self.assertRaisesRegex(ValueError, "keep verdict"):
                audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario)

    def test_revise_requires_real_error_and_local_evidence(self):
        invalid = copy.deepcopy(self.value)
        invalid["verdict"] = "revise"
        with self.assertRaisesRegex(ValueError, "decidable error evidence"):
            audit.parse_audit(json.dumps(invalid), self.draft, self.contract, self.scenario)
        value = copy.deepcopy(invalid)
        value["statement_checks"][2]["status"] = "contradicted"
        value["issues"] = [{"field": "relations_and_constraints", "index": 0, "quote": "x=1",
                            "scenario_quote": "x equals one",
                            "problem": "This is the defective relation in this synthetic example.",
                            "fix_hint": "Use only the given source relation."}]
        self.assertEqual(audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario), value)
        value["issues"][0]["quote"] = "not in draft"
        with self.assertRaisesRegex(ValueError, "anchored"):
            audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario)

    def test_all_eight_global_checks_and_valid_fact_references_are_required(self):
        value = copy.deepcopy(self.value)
        value["global_checks"].pop("joint_consistency")
        with self.assertRaisesRegex(ValueError, "eight global checks"):
            audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario)
        value = copy.deepcopy(self.value)
        value["statement_checks"][0]["fact_ids"] = ["UNKNOWN"]
        with self.assertRaises(ValueError):
            audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario)

    def test_keep_needs_fact_evidence_not_empty_support_rows(self):
        value = copy.deepcopy(self.value)
        for row in value["statement_checks"]:
            row["fact_ids"] = []
        with self.assertRaisesRegex(ValueError, "actual source fact references"):
            audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario)
        value = copy.deepcopy(self.value)
        for row in value["statement_checks"]:
            row["fact_ids"] = ["F01"]
        with self.assertRaisesRegex(ValueError, "necessary fact"):
            audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario)

    def test_source_sufficiency_failure_cannot_become_a_confident_revision(self):
        value = copy.deepcopy(self.value)
        value["global_checks"]["source_sufficiency"] = {"status": "fail", "evidence": "Source does not determine the requested target."}
        value["verdict"] = "revise"
        with self.assertRaises(ValueError):
            audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario)
        value["verdict"] = "uncertain"
        self.assertEqual(audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario), value)

    def test_undecidable_statement_is_not_forced_to_correct_or_revise(self):
        value = copy.deepcopy(self.value)
        value["statement_checks"][0]["status"] = "ambiguous"
        with self.assertRaises(ValueError):
            audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario)
        value["verdict"] = "uncertain"
        self.assertEqual(audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario), value)

    def test_teacher_full_model_and_long_guidance_cannot_reach_student(self):
        for guidance in [self.draft, "x" * 251]:
            value = copy.deepcopy(self.value)
            value["guidance"] = [guidance]
            with self.assertRaisesRegex(ValueError, "short local commentary"):
                audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario)

    def test_student_gets_local_feedback_not_teacher_model_reference_or_table(self):
        public = audit.student_feedback(self.value)
        self.assertEqual(set(public), {"verdict", "issues", "guidance"})
        messages = audit.revision_messages({"question": self.scenario, "reference": "REFERENCE_PRIVATE"}, self.draft, public)
        content = json.loads(messages[1]["content"])
        self.assertEqual(set(content), {"scenario", "your_draft", "teacher_critique"})
        self.assertNotIn("REFERENCE_PRIVATE", messages[1]["content"])
        self.assertNotIn("independently_recovered_specification", messages[1]["content"])
        self.assertNotIn("statement_checks", messages[1]["content"])
        self.assertEqual(messages[0]["content"], audit.parent.REVISION_PROMPT)

    def test_reference_only_hint_without_scenario_citation_is_rejected(self):
        value = copy.deepcopy(self.value)
        value["verdict"] = "revise"
        value["statement_checks"][2]["status"] = "contradicted"
        value["issues"] = [{"field": "relations_and_constraints", "index": 0, "quote": "x=1",
                            "scenario_quote": "REFERENCE_ONLY_CONDITION",
                            "problem": "A hidden original condition must not be guessed.",
                            "fix_hint": "Do not fill source gaps."}]
        with self.assertRaisesRegex(ValueError, "actual draft and scenario"):
            audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario)

    def test_uncertain_feedback_does_not_inject_suggested_corrections(self):
        value = copy.deepcopy(self.value)
        value["verdict"] = "uncertain"
        value["issues"] = [{"field": "relations_and_constraints", "quote": "x=1",
                            "scenario_quote": "x equals one", "problem": "Unresolved source",
                            "fix_hint": "SUGGESTED_UNVERIFIED_CORRECTION"}]
        feedback = audit.student_feedback(value)
        self.assertEqual(feedback["issues"], [])
        self.assertNotIn("SUGGESTED_UNVERIFIED_CORRECTION", json.dumps(feedback))

    def test_full_model_split_across_guidance_strings_is_rejected(self):
        value = copy.deepcopy(self.value)
        value["guidance"] = list(audit.pilot.FIELDS)
        with self.assertRaisesRegex(ValueError, "short local commentary"):
            audit.parse_audit(json.dumps(value), self.draft, self.contract, self.scenario)

    def test_duplicate_keys_or_invalid_draft_schema_are_not_silently_normalized(self):
        with self.assertRaises(ValueError):
            audit.parse_contract('{"source_status":"consistent","source_status":"ambiguous"}', self.scenario, self.reference)
        with self.assertRaises(ValueError):
            audit.draft_statements('{"objective":["Only the target"]}')


class ArtifactAndBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix=".audit-test-", dir=audit.ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / audit.DIRECTORY
        self.out.mkdir()
        (self.out / "protocol.json").write_text("{}", encoding="utf-8")
        self.settings = {"model": audit.pilot.TEACHER_MODEL, "endpoint": audit.pilot.ENDPOINT,
                         "maximum_calls": 88, "budget_cny": "20.0", "temperature": 0,
                         "estimated_input_price_per_million": "9.0", "estimated_output_price_per_million": "27.0"}
        self.protocol = {"teacher": self.settings}
        self.record = {"source_id": 12, "source_dataset": "ContextMATH/MATH-500/SG"}
        self.messages = [{"role": "system", "content": "synthetic protocol"}, {"role": "user", "content": "synthetic data"}]

    def response(self, model=None, completion_tokens=4):
        data = {"model": model or audit.pilot.TEACHER_MODEL, "id": "synthetic-request",
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": completion_tokens}}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read(self):
                return json.dumps(data).encode()
        return Response()

    def test_stage_and_source_unique_attempts_prevent_duplicate_paid_requests(self):
        with patch.object(audit.urllib.request, "urlopen", return_value=self.response()) as request:
            row = audit.request_teacher(self.root, self.protocol, "contract", self.record, self.messages, 10, "SYNTHETIC_SECRET")
            self.assertEqual(row["request_status"], "success")
            with self.assertRaisesRegex(RuntimeError, "never retry"):
                audit.request_teacher(self.root, self.protocol, "contract", self.record, self.messages, 10, "SYNTHETIC_SECRET")
            self.assertEqual(request.call_count, 1)
        journal = (self.out / "teacher_attempts.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("SYNTHETIC_SECRET", journal)
        self.assertNotIn("Authorization", journal)

    def test_predeclared_budget_is_reserved_before_request(self):
        settings = copy.deepcopy(self.settings)
        settings["budget_cny"] = "0.000001"
        with patch.object(audit.urllib.request, "urlopen") as request:
            with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
                audit.request_teacher(self.root, {"teacher": settings}, "contract", self.record, self.messages, 10, "SYNTHETIC_SECRET")
            request.assert_not_called()
        self.assertFalse((self.out / "teacher_attempts.jsonl").exists())

    def test_model_or_token_mismatch_is_recorded_not_retried(self):
        with patch.object(audit.urllib.request, "urlopen", return_value=self.response(model="unexpected-model")) as request:
            with self.assertRaises(RuntimeError):
                audit.request_teacher(self.root, self.protocol, "audit", self.record, self.messages, 10, "SYNTHETIC_SECRET")
            self.assertEqual(request.call_count, 1)
        saved = audit.pilot.load_jsonl(self.out / "audit_raw.jsonl")
        self.assertEqual(saved[0]["request_status"], "budget_or_model_mismatch")
        self.assertNotIn("SYNTHETIC_SECRET", (self.out / "teacher_failures.jsonl").read_text(encoding="utf-8"))

    def test_failure_does_not_echo_secret_from_exception(self):
        with patch.object(audit.urllib.request, "urlopen", side_effect=RuntimeError("SYNTHETIC_SECRET")):
            with self.assertRaises(RuntimeError) as error:
                audit.request_teacher(self.root, self.protocol, "contract", self.record, self.messages, 10, "SYNTHETIC_SECRET")
        self.assertNotIn("SYNTHETIC_SECRET", str(error.exception))
        self.assertNotIn("SYNTHETIC_SECRET", (self.out / "teacher_failures.jsonl").read_text(encoding="utf-8"))

    def test_corrupt_phase_or_nonprefix_is_rejected(self):
        audit.pilot.append_jsonl(self.out / "audit_raw.jsonl", {"source_id": 24, "request_status": "success"})
        with self.assertRaises(RuntimeError):
            audit.phase_rows(self.root, "audit", [12, 24])

    def test_request_bound_uses_both_new_prompt_and_fixed_output_budget(self):
        short = audit.request_bound(self.messages, 10, self.settings)
        long = audit.request_bound(audit.contract_messages("scenario" * 50, "reference"), 3072, self.settings)
        self.assertGreater(long, short)

    def test_invalid_old_draft_stops_preflight_before_paid_requests(self):
        rows = [{"source_id": i, "raw_output": '{"objective":["incomplete"]}', "finish_reason": "stop"}
                for i in range(44)]
        with patch.object(audit.parent, "existing_phase", return_value=rows):
            with self.assertRaisesRegex(RuntimeError, "Preflight"):
                audit.old_drafts(self.root, list(range(44)))
        self.assertFalse((self.out / "teacher_attempts.jsonl").exists())

    def test_historical_reference_source_change_is_rejected(self):
        protocol = audit.load_json(audit.ROOT / audit.DIRECTORY / "protocol.json")
        (self.out / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
        v2 = self.root / "student_training_v2"
        v2.mkdir()
        (v2 / "protocol.json").write_text(json.dumps({"source_sha256": "unchanged-original"}), encoding="utf-8")
        original_digest = audit.digest

        def modified_digest(path):
            if str(path).replace("\\", "/").endswith("ContextMATH/data/MATH-500/SG.jsonl"):
                return "altered-reference"
            return original_digest(path)

        with patch.object(audit.parent, "check_locked", return_value=({"revision": protocol["revision"]}, [], [], {})), \
                patch.object(audit.parent, "check_training"), patch.object(audit, "digest", side_effect=modified_digest):
            with self.assertRaisesRegex(RuntimeError, "historically frozen"):
                audit.check_protocol(self.root)

    def test_previous_artifacts_are_only_read_and_hashed(self):
        parent_dir = self.root / audit.parent.DIRECTORY
        parent_dir.mkdir()
        old = parent_dir / "draft_raw.jsonl"
        old.write_text("preserved old text", encoding="utf-8")
        before = old.read_bytes()
        files = audit.protected_files(self.root, {"protected_artifact_sha256": {}})
        self.assertEqual(files[old.relative_to(self.root).as_posix()], audit.digest(old))
        self.assertEqual(old.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
