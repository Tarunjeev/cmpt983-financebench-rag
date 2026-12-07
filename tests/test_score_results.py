import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.score_results import (
    answer_metrics, compare_numbers, load_decisions, page_scores, score_answer, summarize,
)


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

    def test_page_scores_ignore_chunks_below_rank_five(self):
        chunks = {str(rank): ("filing", rank) for rank in range(1, 7)}
        scores = page_scores(list(chunks), chunks, {("filing", 6)})
        self.assertEqual(scores, {"recall_at_5": 0.0, "precision_at_5": 0.0})

    def test_load_decisions_validates_outcomes_reviewers_and_unique_keys(self):
        valid = {
            "system": "B", "question_id": "q1", "outcome": "incorrect",
            "reviewers": ["Sabah", "Tarun"],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "decisions.jsonl"
            path.write_text(json.dumps(valid) + "\n", encoding="utf-8")
            self.assertEqual(load_decisions(path), {("B", "q1"): "incorrect"})
            for rows in (
                [valid, valid],
                [dict(valid, outcome="review")],
                [dict(valid, reviewers=["Sabah", " sabah "])],
                [dict(valid, reviewers=["Sabah"])],
            ):
                with self.subTest(rows=rows):
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Invalid or duplicate review decision"):
                        load_decisions(path)

    def test_summarize_keeps_core_and_full_scopes_separate(self):
        rows = [
            {
                "eval_subset": "core80", "question_category": "lookup", "outcome": "correct",
                "retrieval": {"recall_at_5": 1.0, "precision_at_5": 0.5},
            },
            {
                "eval_subset": "extended", "question_category": "numerical", "outcome": "incorrect",
                "retrieval": {"recall_at_5": 0.0, "precision_at_5": 0.0},
            },
        ]
        result = summarize(rows)
        core = result["core80"]
        full = result["full150"]
        self.assertEqual(core["questions"], 1)
        self.assertEqual(full["questions"], 2)
        self.assertEqual(core["retrieval"], {"recall_at_5": 1.0, "precision_at_5": 0.5})
        self.assertEqual(full["retrieval"], {"recall_at_5": 0.5, "precision_at_5": 0.25})
        self.assertEqual(core["answers"]["overall"]["accuracy"], 1.0)
        self.assertEqual(core["answers"]["numerical"]["questions"], 0)
        self.assertEqual(full["answers"]["overall"]["accuracy"], 0.5)
        self.assertEqual(full["answers"]["numerical"]["accuracy"], 0.0)
