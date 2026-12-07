"""Label incorrect B and C2 answers using the issue #11 page-hit rule."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.build_faiss_index import load_config, resolve_repo_root
from src.generate_answers import load_contexts, load_corpus, read_jsonl, write_atomically

SYSTEMS = ("A", "B", "C1", "C2")
OUTCOMES = ("correct", "incorrect", "abstained")
SCOPES = ("core80", "full150")


def page_records(pages):
    return [{"doc_name": doc, "page_number": page} for doc, page in sorted(pages)]


def classify_failure(score, chunk_ids, pages_by_chunk, gold_pages):
    retrieved = {pages_by_chunk[chunk_id] for chunk_id in chunk_ids}
    matched = retrieved & gold_pages
    if score["retrieval"]["recall_at_5"] != len(matched) / len(gold_pages):
        raise ValueError(f"Retrieval evidence disagrees with #10 for {score['question_id']}")
    return {
        "system": score["system"],
        "question_id": score["question_id"],
        "eval_subset": score["eval_subset"],
        "failure_label": "generator_failure" if matched else "retriever_failure",
        "evidence_coverage": ("complete" if matched == gold_pages else
                              "partial" if matched else "none"),
        "chunk_ids": chunk_ids,
        "retrieved_pages": page_records(retrieved),
        "gold_pages": page_records(gold_pages),
        "matched_gold_pages": page_records(matched),
        "missing_gold_pages": page_records(gold_pages - matched),
    }


def load_final_outcomes(path, questions):
    scores = {system: {} for system in SYSTEMS}
    for row in read_jsonl(path):
        system = row["system"]
        if system not in scores:
            continue
        qid = row["question_id"]
        if (
            qid not in questions
            or qid in scores[system]
            or row.get("outcome") not in OUTCOMES
            or row["eval_subset"] != questions[qid]["eval_subset"]
        ):
            raise ValueError(f"Invalid or unresolved #10 outcome for {system} {qid}")
        scores[system][qid] = row
    for system, rows in scores.items():
        if rows.keys() != questions.keys():
            raise ValueError(f"Incomplete #10 outcomes for {system}")
    return scores


def summarize(scores, labels, questions):
    summary = {}
    for scope in SCOPES:
        ids = [qid for qid, row in questions.items()
               if scope == "full150" or row["eval_subset"] == scope]
        outcomes = {
            system: dict(Counter(rows[qid]["outcome"] for qid in ids))
            for system, rows in scores.items()
        }
        failure_counts = {}
        scope_ids = set(ids)
        for system in ("B", "C2"):
            counts = Counter(
                row["failure_label"] for row in labels
                if row["system"] == system and row["question_id"] in scope_ids
            )
            failure_counts[system] = {
                "retriever_failure": counts["retriever_failure"],
                "generator_failure": counts["generator_failure"],
                "partial_gold_coverage": sum(
                    row["system"] == system and row["question_id"] in scope_ids
                    and row["evidence_coverage"] == "partial" for row in labels
                ),
            }
            if sum(counts.values()) != outcomes[system].get("incorrect", 0):
                raise ValueError(f"Incomplete failure labels for {system} in {scope}")

        pairs = {}
        for system in SYSTEMS[1:]:
            counts = Counter((scores["A"][qid]["outcome"], scores[system][qid]["outcome"])
                             for qid in ids)
            pairs[system] = {
                a: {rag: counts[a, rag] for rag in OUTCOMES} for a in OUTCOMES
            }
        summary[scope] = {
            "questions": len(ids),
            "outcomes": {s: {o: counts.get(o, 0) for o in OUTCOMES}
                         for s, counts in outcomes.items()},
            "failure_counts": failure_counts,
            "paired_with_A": pairs,
        }
    return summary


def analyze(root):
    config = load_config(root)
    evaluation = read_jsonl(root / config["evaluation"]["dataset_path"])
    questions = {row["question_id"]: row for row in evaluation}
    if len(questions) != len(evaluation) or len(questions) != config["evaluation"]["question_count"]:
        raise ValueError("Evaluation set has missing or duplicate question IDs")
    scores = load_final_outcomes(root / "results/scoring/per_question.jsonl", questions)
    chunks = load_corpus(root, config)
    pages_by_chunk = {c["chunk_id"]: (c["doc_name"], c["page_number"]) for c in chunks}
    labels = []
    for system in ("B", "C2"):
        contexts = load_contexts(root, config, system, list(questions), chunks)
        for qid, score in scores[system].items():
            if score["outcome"] == "incorrect":
                gold = {(page["doc_name"], page["page_number"])
                        for page in questions[qid]["evidence"]}
                if not gold:
                    raise ValueError(f"Missing gold evidence for {qid}")
                labels.append(classify_failure(score, contexts[qid], pages_by_chunk, gold))
    return labels, summarize(scores, labels, questions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Defaults to results/failure_analysis.")
    args = parser.parse_args(argv)
    root = resolve_repo_root()
    out = args.output_dir or root / "results/failure_analysis"
    try:
        labels, summary = analyze(root)
        out.mkdir(parents=True, exist_ok=True)
        write_atomically(out / "labels.jsonl",
                         "".join(json.dumps(row) + "\n" for row in labels), replace=True)
        write_atomically(out / "summary.json", json.dumps(summary, indent=2) + "\n", replace=True)
    except (AssertionError, KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Failure analysis failed: {error}\n")
    print(f"Wrote {len(labels)} failure labels and paired counts to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
