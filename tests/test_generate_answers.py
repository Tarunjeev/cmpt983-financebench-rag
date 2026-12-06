from pathlib import Path
import tempfile
import unittest

from src.generate_answers import build_messages, load_prompt, validate_answer_rows


class TestSharedPrompt(unittest.TestCase):
    def test_shared_prompt_for_baseline_and_retrieval(self):
        path = Path(__file__).resolve().parents[1] / "prompts" / "shared_prompt.md"
        prompt = load_prompt(path)
        base, context = prompt
        self.assertTrue(base.startswith("You are a financial question-answering assistant."))
        self.assertTrue(context.startswith("Use only the financial document excerpts"))
        self.assertNotIn("##", base)
        self.assertNotIn("For RAG systems, append", context)
        self.assertNotIn("## Experimental rule", context)

        question = "What was the reported revenue?"
        baseline = build_messages(prompt, question, [], {})
        self.assertEqual(baseline, [
            {"role": "system", "content": base},
            {"role": "user", "content": question},
        ])

        excerpts = "Excerpt 1:\nSecond passage\n\nExcerpt 2:\nFirst passage"
        retrieval = build_messages(
            prompt, question, ["second", "first"],
            {"first": "First passage", "second": "Second passage"},
        )
        self.assertEqual(retrieval, [
            {"role": "system", "content": base + "\n\n" + context.replace("{context_block}", excerpts)},
            {"role": "user", "content": question},
        ])

    def test_rejects_prompt_without_context_placeholder(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompt.md"
            path.write_text(
                "# Prompt\n\n## Base\n\nBase instructions\n\n## Context\n\n"
                "Setup text\n\nMissing placeholder\n\n## Rules\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Invalid shared prompt"):
                load_prompt(path)


class TestAnswerRows(unittest.TestCase):
    def setUp(self):
        self.path = Path("answers_B.jsonl")
        self.contexts = {"q1": ["first", "second"], "q2": ["third", "fourth"]}
        self.first = {
            "question_id": "q1", "system": "B", "answer": "I don't know.",
            "chunk_ids": ["first", "second"],
        }
        self.second = {
            "question_id": "q2", "system": "B", "answer": "$10.",
            "chunk_ids": ["third", "fourth"],
        }

    def test_accepts_complete_answers_and_valid_partial_checkpoint(self):
        validate_answer_rows([self.first, self.second], self.path, "B", self.contexts)
        validate_answer_rows([self.first], self.path, "B", self.contexts, complete=False)
        with self.assertRaisesRegex(ValueError, "missing 1 answers"):
            validate_answer_rows([self.first], self.path, "B", self.contexts)

    def test_rejects_invalid_answer_rows(self):
        invalid = {
            "duplicate ID": [self.first, self.first],
            "unknown ID": [dict(self.first, question_id="unknown"), self.second],
            "wrong system": [dict(self.first, system="C1"), self.second],
            "reversed chunks": [dict(self.first, chunk_ids=["second", "first"]), self.second],
            "blank answer": [dict(self.first, answer="  "), self.second],
        }
        for case, rows in invalid.items():
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, "invalid answer row"):
                    validate_answer_rows(rows, self.path, "B", self.contexts)


if __name__ == "__main__":
    unittest.main()
