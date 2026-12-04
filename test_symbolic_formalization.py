import itertools
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import symbolic_formalization as formal
import symbolic_retest as retest


class SymbolicContractTests(unittest.TestCase):
    def test_required_sections_and_unicode_round_trip(self):
        source = "x,y ∈ ℤ\n0 ≤ x\n0 ≤ y\n2×x + 3⋅y ≤ 17\nx+y≥4\nmax 5*x+4*y"
        result = formal.inspect_symbolic_output(source)
        self.assertEqual(result, {"status": "valid", "statement": "x,y in Z\n0 <= x\n0 <= y\n2 * x + 3 * y <= 17\nx + y >= 4\nmax 5 * x + 4 * y"})
        self.assertEqual(formal.parse(source), formal.parse(result["statement"]))
        self.assertEqual(formal.solver_messages(source)[1]["content"], result["statement"])

    def test_precedence_negation_and_comparison_chains_survive_rendering(self):
        source = "x,y,z in R\n~(0<x<2)&(y<=3|y>=5)\n? ((x^y)^z,-(x^2),x-(y-z),x/(y*z),x^y^z)"
        output = formal.inspect_symbolic_output(source)["statement"]
        self.assertIn("~(0 < x < 2)", output)
        self.assertIn("(x ^ y) ^ z", output)
        self.assertEqual(formal.parse(output), formal.parse(source))

    def test_long_flat_expressions_fit_the_same_contract_after_rendering(self):
        source = "? " + "+".join(["1"] * 150)
        result = formal.inspect_symbolic_output(source)
        self.assertEqual(result["status"], "valid")
        self.assertEqual(formal.parse(source), formal.parse(result["statement"]))
        self.assertEqual(formal.solver_messages(result["statement"])[1]["content"], result["statement"])
        self.assertEqual(formal.inspect_symbolic_output("? " + "9" * 5000)["status"], "invalid")

    def test_functions_vectors_and_scoped_variables(self):
        source = "n in Z[1,5]\na in R[n]\nf in R^Z\nforall(k in Z[1,n],f(k)=a[k])\n? sum(k in Z[1,n],f(k))"
        result = formal.inspect_symbolic_output(source)
        self.assertEqual(result["status"], "valid")
        self.assertEqual(formal.parse(result["statement"]), formal.parse(source))
        self.assertEqual(formal.parse(source).declarations[1][1].kind, "vector")
        for bad in ("? sum(k in Z[1,2],x)", "x in Z\n? sum(x in Z[1,2],x)", "q in R\n? q(1)",
                    "? sum(k in Z,k)", "k in R\na in R[k]\n? a[1]", "? x\n? y"):
            with self.subTest(bad=bad):
                self.assertEqual(formal.inspect_symbolic_output(bad)["status"], "invalid")

    def test_count_probability_and_format_annotations(self):
        fixtures = (
            "? count(set(k in Z[0,9],k,k^2<30));form=integer",
            "? sum(r in Z[1,6],sum(s in Z[1,6],I(r+s=7)))/36;form=fraction",
            "? sum(k in Z[0,5],choose(5,k)*(1/2)^5*I(k>=3));form=fraction",
            "? set(k in Z[0,9],k,k^2<30);form=set",
            "x,y in R\nx=1\ny=2\n? (x,y);form=tuple",
            "r in R\nr=3\n? pi*r^2;unit=cm^2;form=decimal;precision=2",
        )
        for source in fixtures:
            with self.subTest(source=source):
                result = formal.inspect_symbolic_output(source)
                self.assertEqual(result["status"], "valid", result)
                self.assertEqual(formal.parse(source), formal.parse(result["statement"]))

    def test_wrong_types_and_unbound_probability_are_rejected(self):
        fixtures = ("x in B\n? P(x=1)", "x in R\n? E(x)", "? count(1)", "? {1}+{2}", "{1}<{2}\n? 0",
                    "a in {1,2}\nx in a\n? x", "z in C\nmax z", "a in R[2]\nmax a",
                    "a in R[2]\n? a[0]", "a in R[2]\n? a[3]", "a in R[2]\n? a[1/2]",
                    "? 1/0", "? mod(4,0)", "? 2%0", "? 7;form=set", "? (2,3);form=fraction",
                    "? 3;unit=cm^2;unit=m^2", "? 3;form=natural language")
        for source in fixtures:
            with self.subTest(source=source):
                self.assertEqual(formal.inspect_symbolic_output(source)["status"], "invalid")

    def test_reject_prose_old_json_and_partial_generation(self):
        for source in ('{"objective":["find x"]}', "```\nx in Z\nx=1\n? x\n```", "Let x be a real number.\n? x",
                       "x in Z\n2*x\n? x", "x in Z\nx=1\ny in R\n? y", "x in Z\nx in R\n? x", "x in Z\n? x=1"):
            with self.subTest(source=source), self.assertRaises(formal.FormalizationError):
                formal.solver_messages(source)
        self.assertEqual(formal.inspect_symbolic_output("x in Z\n? x", "length")["reason"], "incomplete_generation")
        self.assertEqual(formal.inspect_symbolic_output("⊥"), {"status": "abstain"})
        with self.assertRaises(formal.FormalizationError):
            formal.solver_messages("⊥")

    def test_exact_finite_target_projection(self):
        source = "x,y in Z[0,8]\n2*x+3*y<=17\nx+y>=4\nmax 5*x+4*y"
        result = formal.inspect_symbolic_output(source)["statement"]
        exact_expected = {5*x + 4*y for x, y in itertools.product(range(9), repeat=2) if 2*x + 3*y <= 17 and x + y >= 4}
        for form in (source, result):
            problem = formal.parse(form)
            axes = [(name, range(int(self.evaluate(domain.args[0], {})), int(self.evaluate(domain.args[1], {})) + 1))
                    for names, domain in problem.declarations for name in names]
            values = set()
            for coordinates in itertools.product(*(axis for _, axis in axes)):
                env = dict(zip((name for name, _ in axes), coordinates))
                if all(self.evaluate(rule, env) for rule in problem.constraints):
                    values.add(self.evaluate(problem.target, env))
            self.assertEqual(values, exact_expected)
            self.assertEqual(max(values), 40)

    @classmethod
    def evaluate(cls, expr, env):
        if expr.kind == "literal":
            return Fraction(expr.value)
        if expr.kind == "symbol":
            return env[expr.value]
        x, y = (cls.evaluate(arg, env) for arg in expr.args)
        if expr.kind == "compare":
            return x <= y if expr.value == "<=" else x >= y
        return {"+": lambda: x + y, "*": lambda: x * y}[expr.value]()


class RetestProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix=".symbolic-test-", dir=retest.ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "run"
        self.suites = (("sample", "test_input.jsonl", 3),)
        old = [{"source_dataset": "source", "source_id": k, "question": f"ORIGINAL {k}",
                "answer": "PRIVATE_ANSWER_SENTINEL", "ori_question": "PRIVATE_REFERENCE_SENTINEL"} for k in range(3)]
        (self.root / "test_input.jsonl").write_text("\n".join(map(json.dumps, old)) + "\n", encoding="utf-8")
        scoped = patch.object(retest, "SUITES", self.suites)
        scoped.start()
        self.addCleanup(scoped.stop)

    def test_run_preparation_is_deterministic_and_projects_question_only(self):
        p = retest.prepare(self.root, self.out)
        q, rows = retest.verify_protocol(self.root, self.out)
        self.assertEqual(p, q)
        self.assertEqual(p["suite_counts"], {"sample": 3})
        self.assertEqual(list(rows[0]), ["suite", "source_id", "source_dataset", "sample_key", "question", "question_sha256"])
        text = (self.out / "inputs.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("PRIVATE_", text)
        self.assertEqual(formal.messages_for(rows[0]["question"])[1], {"role": "user", "content": "ORIGINAL 0"})
        with self.assertRaisesRegex(RuntimeError, "not empty"):
            retest.prepare(self.root, self.out)

    def test_historical_directory_and_frozen_tampering_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "historical"):
            retest.prepare(self.root, self.root / "student_training_v8")
        with self.assertRaises(RuntimeError):
            retest.prepare(self.root, self.root.parent / "outside")
        retest.prepare(self.root, self.out)
        (self.out / "inputs.jsonl").write_bytes(b"tampered\n")
        with self.assertRaisesRegex(RuntimeError, "Frozen inputs"):
            retest.verify_protocol(self.root, self.out)

    def test_no_retry_and_separation_of_formal_statements_from_raw_outputs(self):
        retest.prepare(self.root, self.out)
        model = SimpleNamespace(eval=lambda: None, generation_config=SimpleNamespace(eos_token_id=[1, 2]))
        tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=0)
        fake_torch = SimpleNamespace(float32=object(), cuda=SimpleNamespace(is_available=lambda: False), __version__="test")
        fake_transformers = SimpleNamespace(__version__="test", GenerationConfig=lambda **kwargs: kwargs, set_seed=lambda _: None,
                                            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *args, **kw: model),
                                            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kw: tokenizer))
        outcomes = [("x in R\nx=2\n? x", "stop", 9, 11), ("English prose", "stop", 9, 2), ("⊥", "stop", 9, 2)]
        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}), \
                patch.object(retest, "_verify_model", return_value=self.root), patch.object(retest, "_predict", side_effect=outcomes):
            result = retest.run(self.root, self.out, self.root, device="cpu")
            with self.assertRaisesRegex(RuntimeError, "existing run"):
                retest.run(self.root, self.out, self.root, device="cpu")
        self.assertEqual(result["counts"], {"valid": 1, "abstain": 1, "invalid": 1})
        self.assertFalse(result["semantic_equivalence_evaluated"])
        statements = [json.loads(line) for line in (self.out / "statements.jsonl").read_text(encoding="utf-8").splitlines()]
        raw = [json.loads(line) for line in (self.out / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(statements[0]["statement"], "x in R\nx = 2\n? x")
        self.assertNotIn("statement", statements[1])
        self.assertNotIn("statement", statements[2])
        self.assertEqual(raw[1]["raw_output"], "English prose")
        self.assertNotIn("raw_output", statements[1])

    def test_check_and_solver_cli_without_any_external_call(self):
        def run_cli(cmd, content):
            return subprocess.run([sys.executable, "-B", str(retest.ROOT / "symbolic_retest.py"), cmd],
                                  input=content.encode("utf-8"), capture_output=True, check=False, timeout=15)
        checked = run_cli("check", "x in Z\nx=2\n? x")
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertEqual(checked.stdout.decode().splitlines(), ["x in Z", "x = 2", "? x"])
        solver = run_cli("solver-input", "x in Z\nx=2\n? x")
        self.assertEqual(solver.returncode, 0, solver.stderr)
        self.assertEqual(json.loads(solver.stdout)[1]["content"], "x in Z\nx = 2\n? x")
        refused = run_cli("solver-input", "⊥")
        self.assertNotEqual(refused.returncode, 0)
        self.assertEqual(refused.stdout, b"")


if __name__ == "__main__":
    unittest.main()
