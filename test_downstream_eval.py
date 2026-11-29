import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


with patch.dict(sys.modules, {"fcntl": types.SimpleNamespace()}):
    spec = importlib.util.spec_from_file_location("downstream", Path(__file__).with_name("downstream_eval.py"))
    downstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(downstream)


class DownstreamChecks(unittest.TestCase):
    def test_nested_final_box(self):
        self.assertEqual(downstream.extract_final_boxed(r"Reasoning \boxed{\frac{1}{2}}"), r"\frac{1}{2}")

    def test_last_box_only(self):
        self.assertEqual(downstream.extract_final_boxed(r"\boxed{1} then \boxed{2}"), "2")

    def test_invalid_or_missing_box(self):
        self.assertIsNone(downstream.extract_final_boxed("no final answer"))
        self.assertIsNone(downstream.extract_final_boxed(r"\boxed{\frac{1}{2}"))

    def test_request_reserve_is_bounded(self):
        self.assertGreater(downstream.reserve_cost("Problem"), 0)
        self.assertLess(downstream.reserve_cost("Problem"), downstream.BUDGET_CNY)
        self.assertEqual(downstream.MAX_SOLVER_TOKENS, 4096)

    def test_solver_has_no_answer_instructions_or_external_tools(self):
        self.assertNotIn("ori_question", downstream.SOLVER_PROMPT)
        self.assertNotIn("gold", downstream.SOLVER_PROMPT)
        self.assertEqual(downstream.WORKERS, 4)

    def test_actual_input_conditions_are_isolated(self):
        after = downstream.ROOT / "modeling_eval50" / "student_after_raw.jsonl"
        if not after.exists():
            self.skipTest("The fixed after-training output has not been synchronized")
        _, jobs, _ = downstream.expected_jobs(downstream.ROOT)
        self.assertEqual(len(jobs), 100)
        self.assertEqual(len({(j["source_id"], j["condition"]) for j in jobs}), 100)
        self.assertTrue(all(set(j) == {"source_id", "source_dataset", "condition", "content", "input_sha256"} for j in jobs))
        self.assertLessEqual(sum(downstream.reserve_cost(j["content"]) for j in jobs), downstream.BUDGET_CNY)
        questions = {r["source_id"]: r["question"] for r in downstream.pilot.load_jsonl(downstream.ROOT / "modeling_eval50_questions.jsonl")}
        modeled = {r["source_id"]: r["raw_output"] for r in downstream.pilot.load_jsonl(after)}
        for job in jobs:
            self.assertEqual(job["content"], questions[job["source_id"]] if job["condition"] == "direct_scenario" else modeled[job["source_id"]])

    def test_parse_failure_is_not_a_model_error(self):
        fake = types.SimpleNamespace(parse=lambda text: [], verify=lambda a, b: True)
        with patch.dict(sys.modules, {"math_verify": fake}):
            result = downstream.compare_answers("1", r"\boxed{2}")
        self.assertIsNone(result["automatic_correct"])

    def test_parser_exception_is_recorded(self):
        def broken(text):
            raise ValueError("Malformed fixture")
        with patch.dict(sys.modules, {"math_verify": types.SimpleNamespace(parse=broken, verify=lambda a, b: True)}):
            result = downstream.compare_answers("1", r"\boxed{2}")
        self.assertIsNone(result["automatic_correct"])

    def test_symbolic_false_is_not_parse_failure(self):
        fake = types.SimpleNamespace(parse=lambda text: [object()], verify=lambda a, b: False)
        with patch.dict(sys.modules, {"math_verify": fake}):
            result = downstream.compare_answers("1", r"\boxed{2}")
        self.assertFalse(result["automatic_correct"])

    def test_exact_expression_needs_no_symbolic_repair(self):
        fake = types.SimpleNamespace(parse=lambda text: [], verify=lambda a, b: False)
        with patch.dict(sys.modules, {"math_verify": fake}):
            result = downstream.compare_answers(r"\frac{1}{2}", r"Final \boxed{\frac{1}{2}}")
        self.assertTrue(result["automatic_correct"])


if __name__ == "__main__":
    unittest.main()
