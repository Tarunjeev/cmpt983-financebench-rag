"""Score saved FinanceBench retrieval and answers without calling a model."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from decimal import Decimal
from pathlib import Path
from statistics import mean

from src.build_faiss_index import load_config, resolve_repo_root
from src.generate_answers import (
    RAG_SYSTEMS, load_contexts, load_corpus, read_jsonl, validate_answer_rows, write_atomically,
)
from src.retrieval_utils import load_eval_questions

OUTCOMES = ("correct", "incorrect", "abstained", "review")
ABSTENTIONS = {"i don't know", "i do not know", "i'm not sure", "i am not sure"}
NO_ITEMS = {"none", "there are none", "there were none"}
CURRENCY = r"usd|eur|gbp|cad|aud|jpy|cny|chf|\$|€|£"
SCALE = r"thousand|million|billion|trillion|k|mn|mm|m|bn|b|tn|t"
NUMBER = re.compile(
    rf"(?P<sign>[+\-]?)\s*(?P<currency>{CURRENCY})?\s*"
    r"(?P<value>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    rf"\s*(?:(?P<scale>{SCALE})\s*)?"
    rf"(?P<unit>{CURRENCY}|percentage points?|percent|%|basis points?|bps|times|x|days?)?"
)
CURRENCIES = {"$": "usd", "€": "eur", "£": "gbp"}
SCALES = {
    "thousand": 3, "k": 3, "million": 6, "mn": 6, "mm": 6, "m": 6,
    "billion": 9, "bn": 9, "b": 9, "trillion": 12, "tn": 12, "t": 12,
}
UNITS = {
    "%": "percent", "basis point": "bps", "basis points": "bps",
    "percentage point": "pp", "percentage points": "pp",
    "times": "ratio", "x": "ratio", "day": "days",
}
REQUESTED_UNITS = re.compile(
    rf"\bin\s+(?:(?P<currency>{CURRENCY})\s+)?"
    r"(?P<scale>thousand|million|billion|trillion)s?\b"
    r"|\bin\s+(?P<unit>percent|%|basis points?|percentage points?|days?|times)(?!\w)"
)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans({"’": "'", "−": "-", "‑": "-", "–": "-", "—": "-"}))
    return " ".join(text.split())


def plain(text):
    return normalize(text).replace("**", "").replace("`", "").strip().rstrip(".!").strip()


def parse_quantity(text):
    text = re.sub(r"^(?:approximately|about|around|approx\.?|≈|~)\s*", "", plain(text))
    negative = text.startswith("(") and text.endswith(")")
    match = NUMBER.fullmatch(text[1:-1].strip() if negative else text)
    if match is None:
        return None
    sign, currency, value, scale, unit = match.groups()
    if negative and sign:
        return None
    if unit and re.fullmatch(CURRENCY, unit):
        if currency:
            return None
        currency, unit = unit, None
    currency = CURRENCIES.get(currency, currency)
    unit = UNITS.get(unit, unit)
    if currency and unit:
        return None
    amount = Decimal(value.replace(",", ""))
    return (-amount if negative or sign == "-" else amount), currency, scale, unit


def compare_numbers(reference, prediction, question):
    reference = parse_quantity(reference)
    prediction = parse_quantity(prediction)
    if reference is None or prediction is None:
        return None
    expected, ref_currency, ref_scale, ref_unit = reference
    actual, pred_currency, pred_scale, pred_unit = prediction
    requested = REQUESTED_UNITS.search(normalize(question))
    if requested:
        currency, scale, unit = requested.groups()
        currency = CURRENCIES.get(currency, currency)
        unit = UNITS.get(unit, unit)
        if currency and any(value and value != currency for value in (ref_currency, pred_currency)):
            return None
        ref_currency = ref_currency or currency
        pred_currency = pred_currency or currency
        ref_scale = ref_scale or scale
        pred_scale = pred_scale or scale
        ref_unit = ref_unit or unit
        pred_unit = pred_unit or unit
    if ref_unit is None and pred_unit == "days" and re.search(
        r"\bdays (?:payable|sales|inventory) outstanding\b", normalize(question)
    ):
        ref_unit = "days"
    if {ref_unit, pred_unit} == {"bps", "pp"}:
        expected = expected / 100 if ref_unit == "bps" else expected
        actual = actual / 100 if pred_unit == "bps" else actual
        ref_unit = pred_unit = "pp"
    if ref_currency != pred_currency or ref_unit != pred_unit:
        return None
    if bool(ref_scale) != bool(pred_scale):
        return None
    expected *= Decimal(10) ** SCALES.get(ref_scale, 0)
    actual *= Decimal(10) ** SCALES.get(pred_scale, 0)
    return abs(actual - expected) <= abs(expected) * Decimal("0.01")


def score_answer(question, prediction):
    reference = question["answer"]
    if plain(prediction) in ABSTENTIONS:
        return "abstained", "explicit abstention"
    if plain(reference) in NO_ITEMS and plain(prediction) in NO_ITEMS:
        return "correct", "factual"
    if plain(reference) == plain(prediction):
        # Numeric exact matches also satisfy the tolerance.
        method = "numeric" if parse_quantity(reference) else "factual"
        return "correct", method
    equivalent = compare_numbers(reference, prediction, question["question"])
    if equivalent is not None:
        return ("correct" if equivalent else "incorrect"), "numeric"
    if parse_quantity(reference) is not None:
        emphasized = {
            plain(span) for span in re.findall(r"\*\*([^*]+)\*\*", prediction)
            if parse_quantity(span) is not None
        }
        if len(emphasized) == 1:
            equivalent = compare_numbers(reference, emphasized.pop(), question["question"])
            if equivalent is not None:
                return ("correct" if equivalent else "incorrect"), "numeric (emphasized value)"
    return "review", "semantic or numeric interpretation needed"


def page_scores(chunk_ids, pages_by_chunk, reference_pages):
    retrieved = {pages_by_chunk[chunk_id] for chunk_id in chunk_ids}
    matched = len(retrieved & reference_pages)
    return {
        "recall_at_5": matched / len(reference_pages),
        "precision_at_5": matched / len(retrieved) if retrieved else 0.0,
    }


def answer_metrics(rows):
    counts = dict.fromkeys(OUTCOMES, 0)
    for row in rows:
        counts[row["outcome"]] += 1
    total = len(rows)
    if not total:
        return {"questions": 0, **counts}

    def rate(lower, upper):
        return {"lower": lower / total, "upper": upper / total}

    correct, incorrect, abstained, pending = (counts[label] for label in OUTCOMES)
    return {
        "questions": total,
        **counts,
        "accuracy": correct / total if not pending else None,
        "accuracy_bounds": rate(correct, correct + pending),
        "abstention_rate": abstained / total,
        "confidently_incorrect_rate": incorrect / total if not pending else None,
        "confidently_incorrect_rate_bounds": rate(incorrect, incorrect + pending),
    }


def summarize(rows):
    summary = {}
    for scope in ("core80", "full150"):
        selected = [r for r in rows if scope == "full150" or r["eval_subset"] == scope]
        retrieval = [r["retrieval"] for r in selected if "retrieval" in r]
        answers = [r for r in selected if "outcome" in r]
        metrics = {"questions": len(selected)}
        if retrieval:
            metrics["retrieval"] = {
                key: mean(row[key] for row in retrieval) for key in retrieval[0]
            }
        if answers:
            metrics["answers"] = {
                "overall": answer_metrics(answers),
                **{
                    category: answer_metrics([r for r in answers if r["question_category"] == category])
                    for category in ("lookup", "numerical")
                },
            }
        summary[scope] = metrics
    return summary


def load_decisions(path):
    decisions = {}
    for row in read_jsonl(path) if path else []:
        key = (row["system"], row["question_id"])
        reviewers = row["reviewers"]
        if (
            key in decisions
            or row["outcome"] not in ("correct", "incorrect", "abstained")
            or not isinstance(reviewers, list)
            or len(reviewers) != 2
            or not all(isinstance(name, str) and name.strip() for name in reviewers)
            or len({name.strip().casefold() for name in reviewers}) != 2
        ):
            raise ValueError(f"Invalid or duplicate review decision for {key}")
        decisions[key] = row["outcome"]
    return decisions


def evaluate(root, decisions):
    config = load_config(root)
    rows = read_jsonl(root / config["evaluation"]["dataset_path"])
    question_ids = [row["question_id"] for row in load_eval_questions(root)]
    if len(question_ids) != config["evaluation"]["question_count"]:
        raise ValueError("Evaluation question count does not match the config")
    subsets = config["evaluation"]["evaluation_subsets"]
    for subset, count in subsets.items():
        if sum(row["eval_subset"] == subset for row in rows) != count:
            raise ValueError(f"Unexpected size for evaluation subset {subset}")
    if any(row["question_category"] not in ("lookup", "numerical") for row in rows):
        raise ValueError("Unexpected evaluation question category")
    evidence = {
        row["question_id"]: {(page["doc_name"], page["page_number"]) for page in row["evidence"]}
        for row in rows
    }
    if any(not pages or any(page < 0 for _, page in pages) for pages in evidence.values()):
        raise ValueError("Each question must have valid zero-based evidence pages")
    if config["retrieval"]["top_k"] != 5:
        raise ValueError("Issue #10 scoring expects retrieval top_k=5")
    chunks = load_corpus(root, config)
    pages_by_chunk = {r["chunk_id"]: (r["doc_name"], r["page_number"]) for r in chunks}

    results = {}
    unused_decisions = set(decisions)
    for system in ("A", *RAG_SYSTEMS, "C1_oracle"):
        contexts = load_contexts(root, config, system, question_ids, chunks)
        answers = {}
        if system != "C1_oracle":
            path = root / config["output_paths"]["answers"].format(system=system)
            answer_rows = read_jsonl(path)
            validate_answer_rows(answer_rows, path, system, contexts)
            answers = {row["question_id"]: row["answer"] for row in answer_rows}

        scored = []
        for question in rows:
            qid = question["question_id"]
            row = {
                "system": system,
                "question_id": qid,
                "eval_subset": question["eval_subset"],
                "question_category": question["question_category"],
            }
            if system != "A":
                row["retrieval"] = page_scores(contexts[qid], pages_by_chunk, evidence[qid])
            if qid in answers:
                outcome, method = score_answer(question, answers[qid])
                key = (system, qid)
                if key in decisions:
                    unused_decisions.remove(key)
                    outcome, method = decisions[key], "reviewed"
                row.update(
                    question=question["question"], reference_answer=question["answer"],
                    answer=answers[qid], outcome=outcome, match_method=method,
                )
            scored.append(row)
        results[system] = scored

    if unused_decisions:
        raise ValueError(f"Unknown review decision keys: {sorted(unused_decisions)}")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=Path, help="JSONL of adjudicated answer outcomes.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to results/scoring.")
    args = parser.parse_args(argv)
    root = resolve_repo_root()
    output_dir = args.output_dir or root / "results/scoring"
    try:
        results = evaluate(root, load_decisions(args.decisions))
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "main_systems": {system: summarize(results[system]) for system in ("A", "B", "C1", "C2")},
            "diagnostics": {system: summarize(results[system]) for system in ("B_wrongctx", "C1_oracle")},
        }
        summary_path = output_dir / "summary.json"
        scores_path = output_dir / "per_question.jsonl"
        write_atomically(summary_path, json.dumps(summary, indent=2) + "\n", replace=True)
        content = "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for rows in results.values() for row in rows
        )
        write_atomically(scores_path, content, replace=True)
        for system, rows in results.items():
            pending = sum(row.get("outcome") == "review" for row in rows)
            print(f"{system}: {len(rows)} questions, {pending} answer comparisons pending review")
        print(f"Wrote {summary_path} and {scores_path}")
    except (AssertionError, KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Scoring failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
