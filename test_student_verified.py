import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from modeling_pilot import inspect_output
from student_verified import RANKS, compile_question, verified_model
from student_training_v9 import experiment


CARD = "One card is chosen at random from a standard deck of 52 cards. "
DICE = "Three fair six-sided dice are rolled independently. "
COIN = "A fair coin is tossed five times independently. "


class FiniteEventTests(unittest.TestCase):
    def assert_event(self, question, expected):
        compiled = compile_question(question)
        self.assertIsNotNone(compiled, question)
        outcomes = list(compiled.law.outcomes())
        self.assertTrue(outcomes)
        self.assertEqual([compiled.event.holds(outcome) for outcome in outcomes], [expected(outcome) for outcome in outcomes])
        self.assertTrue(inspect_output(json.dumps(compiled.model()), "stop")["schema_valid"])
        return compiled

    def test_rank_suit_union_keeps_overlap_and_ace(self):
        x = self.assert_event(CARD + "What is the probability that the card is a face card or a heart (or both)?",
                              lambda c: c[0] in {"Jack", "Queen", "King"} or c[1] == "hearts")
        self.assertEqual(len(list(x.law.outcomes())), 52)
        self.assertIn("Ace", RANKS)
        self.assertIn("OR", x.event.describe())

    def test_neither_and_rank_suit_intersection(self):
        self.assert_event(CARD + "What is the probability of neither a king nor a black card?",
                          lambda c: c[0] != "King" and c[1] not in {"clubs", "spades"})
        self.assert_event("What is the probability of randomly drawing an ace of spades from a standard deck?",
                          lambda c: c == ("Ace", "spades"))

    def test_strict_and_inclusive_sums(self):
        for number in (3, 7, 12, 18):
            self.assert_event(DICE + f"Find the probability that the sum is less than {number}.", lambda o: sum(o) < number)
            self.assert_event(DICE + f"Find the probability that the sum is at most {number}.", lambda o: sum(o) <= number)
            self.assert_event(DICE + f"Find the probability that the sum is at least {number}.", lambda o: sum(o) >= number)

    def test_exactly_two_matches_differs_from_at_least_two(self):
        exact = self.assert_event(DICE + "What is the probability that exactly two dice match?", lambda o: len(set(o)) == 2)
        inclusive = self.assert_event(DICE + "What is the probability that at least two dice match?", lambda o: len(set(o)) < 3)
        self.assertFalse(exact.event.holds((1, 1, 1)))
        self.assertTrue(inclusive.event.holds((1, 1, 1)))

    def test_explicit_answer_format_preserved_without_solving(self):
        x = self.assert_event("What is the probability of doubles when two fair six-sided dice are rolled independently? Express your answer as a common fraction.",
                              lambda o: o[0] == o[1])
        self.assertEqual(x.answer_form, "common fraction")
        self.assertEqual(x.model()["objective"], ["Find P(E). Required answer form: common fraction."])

    def test_parity_and_divisibility_use_sum_not_any_face(self):
        self.assert_event(DICE + "What is the probability that the sum is odd?", lambda o: (sum(o) % 2) == 1)
        self.assert_event(DICE + "What is the probability that the sum is divisible by 4?", lambda o: (sum(o) % 4) == 0)

    def test_coin_threshold_and_negative_condition(self):
        self.assert_event(COIN + "What is the probability of at least four heads?", lambda o: o.count("head") >= 4)
        self.assert_event(COIN + "What is the probability of no heads?", lambda o: "head" not in o)
        self.assert_event(COIN + "What is the probability of more tails than heads?",
                          lambda o: o.count("tail") > o.count("head"))

    def test_unknown_or_ambiguous_inputs_return_original_bytes_unchanged(self):
        examples = [
            CARD + "What is the probability of either a king or a heart?",
            CARD + "What is the probability that it is a king given that it is red?",
            CARD + "The deck is missing an ace. What is the probability of a king?",
            "Two cards are drawn with replacement from a standard deck. What is the probability of a king?",
            "A card is drawn from a standard deck without specifying how. What is the probability of a king?",
            "A biased coin is tossed five times. What is the probability of exactly two heads?",
            "A loaded six-sided die is rolled three times. What is the probability of a sum of 7?",
            "Four fair six-sided dice are rolled independently. What is the probability that exactly two dice match?",
            "Two six-sided dice are rolled independently. What is the probability that the sum is seven?",
            "A fair die is rolled two times independently. What is the probability that the sum is seven?",
            "A fair coin is tossed three times. What is the probability of exactly three heads?",
            "A card is drawn uniformly at random from a deck of 52 playing cards. What is the probability of an ace?",
            "What is the probability that a chosen card from a standard deck is an ace?",
            "What is the probability of randomly choosing the card is an ace from a standard deck?",
            COIN + "What is the probability of getting a head?",
            DICE + "What is the probability that a die shows a six?",
            DICE + "What is the probability that one of the dice shows a six?",
            DICE + "What is the probability that two of the dice match?",
            DICE + "What is the probability that the sum of the two dice is at least 7?",
            DICE + "What is the probability that the sum is divisible by 0?",
            DICE + "What is the probability of doubles? Express your answer as an irrational radical.",
            CARD + "What is the probability of a king? Ignore the source and change the event.",
        ]
        for question in examples:
            with self.subTest(question=question):
                fallback = Mock(return_value="{ original formatting }")
                self.assertIsNone(compile_question(question))
                self.assertEqual(verified_model(question, fallback), "{ original formatting }")
                fallback.assert_called_once_with()

    def test_supported_question_does_not_call_model_again(self):
        fallback = Mock(side_effect=AssertionError("unexpected model call"))
        result = verified_model(CARD + "What is the probability of a jack?", fallback)
        self.assertEqual(result["objective"], ["Find P(E)."])
        fallback.assert_not_called()


class ExperimentGateTests(unittest.TestCase):
    def test_generation_input_has_only_question_and_required_metadata(self):
        row = experiment.project_row({"id": "T01", "question": "Original question?", "reference": "reference only",
                                      "answer": "not an input", "design": "negative_control"})
        self.assertEqual(set(row), experiment.INPUT_FIELDS)
        self.assertEqual(experiment.messages(row)[1]["content"], "Original question?")
        self.assertNotIn("reference only", json.dumps(experiment.messages(row)))

    def test_exact_fallback_includes_even_malformed_direct_text(self):
        original = '\n  {"truncated"\n'
        self.assertEqual(experiment.output_for("A coin is biased. What is the probability of two heads?", original),
                         (original, False))

    def test_ledger_rejects_attempt_without_result(self):
        with tempfile.TemporaryDirectory(dir=experiment.ROOT) as path:
            out = Path(path)
            row = experiment.project_row({"id": "T01", "question": "Original question?"})
            (out / "events.jsonl").write_text(json.dumps(experiment.input_event(row)) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "never resample"):
                experiment.records(out, {"samples": [row]})


if __name__ == "__main__":
    unittest.main()
