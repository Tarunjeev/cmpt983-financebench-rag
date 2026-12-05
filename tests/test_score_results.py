import unittest

from src.score_results import answer_metrics, compare_numbers, page_scores, score_answer


class ScoreResultsTest(unittest.TestCase):
    def test_page_scores_deduplicate_pages_and_include_document(self):
        chunks = {"a": ("first", 0), "b": ("first", 0), "c": ("other", 0)}
        scores = page_scores(["a", "b", "c"], chunks, {("first", 0), ("first", 1)})
        self.assertEqual(scores, {"recall_at_5": 0.5, "precision_at_5": 0.5})

    def test_numeric_units_and_relative_tolerance(self):
        question = "How much cash (in USD millions)?"
        self.assertTrue(compare_numbers("$1000", "$1.01 billion", question))
        self.assertFalse(compare_numbers("$1000", "$1.011 billion", question))
        self.assertIsNone(compare_numbers("$1000", "€1 billion", question))
        self.assertTrue(compare_numbers("50 bps", "0.5 percentage points", "How much?"))
        self.assertFalse(compare_numbers("0", "0.001", "How much?"))
        self.assertIsNone(compare_numbers("5%", "0.05", "What is the result?"))

    def test_factual_and_ambiguous_answers(self):
        question = {"answer": "There are none", "question": "Which securities?"}
        self.assertEqual(score_answer(question, "None."), ("correct", "factual"))
        self.assertEqual(score_answer(question, "I don’t know.")[0], "abstained")
        self.assertEqual(score_answer(question, "Some bonds were registered.")[0], "review")

    def test_quantity_in_explanation(self):
        question = {"answer": "$1000", "question": "How much cash? Answer in USD millions."}
        self.assertEqual(score_answer(question, "Cash was **$1 billion**.")[0], "correct")
        self.assertEqual(score_answer(question, "**$1 billion** or **$2 billion**.")[0], "review")

    def test_pending_answers_keep_denominator_and_bound_accuracy(self):
        rows = [{"outcome": label} for label in ("correct", "incorrect", "abstained", "review")]
        metrics = answer_metrics(rows)
        self.assertIsNone(metrics["accuracy"])
        self.assertEqual(metrics["accuracy_bounds"], {"lower": 0.25, "upper": 0.5})
        self.assertEqual(metrics["abstention_rate"], 0.25)
        self.assertEqual(answer_metrics(rows[:-1])["accuracy"], 1 / 3)
