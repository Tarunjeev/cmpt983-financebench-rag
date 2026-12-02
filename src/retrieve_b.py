"""System B standard vector retrieval and B_wrongctx diagnostic (#6)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.build_faiss_index import load_config, load_shared_index, resolve_repo_root
from src.retrieval_utils import (
    encode_queries,
    load_eval_questions,
    search_faiss,
    validate_retrieval_file,
    write_retrieval_results,
)


def run_system_b(
    repo_root: Path | None = None,
    include_wrongctx: bool = True,
    batch_size: int = 32,
    device: str | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Run System B (unfiltered cosine top-5) and optional B_wrongctx diagnostic."""
    root = resolve_repo_root(repo_root)
    cfg = load_config(root)
    retrieval_cfg = cfg["retrieval"]
    top_k = int(retrieval_cfg["top_k"])
    model_name = retrieval_cfg["embedding_model"]
    query_prefix = retrieval_cfg.get("query_prefix", "")

    index, metadata, _ = load_shared_index(root, verify_sha256=True)

    # Strictly read only question_id and question for main System B (Fairness Rule #6)
    questions = load_eval_questions(root, include_company=False)
    expected_qids = [q["question_id"] for q in questions]

    print(
        f"Encoding {len(questions)} queries with {model_name} "
        f"(query_prefix={query_prefix!r})..."
    )
    query_vecs = encode_queries(
        [q["question"] for q in questions],
        model_name=model_name,
        query_prefix=query_prefix,
        batch_size=batch_size,
        device=device,
    )

    # System B: unfiltered exact cosine top-5 over the shared FAISS index
    b_rows: list[dict[str, Any]] = []
    for i, item in enumerate(questions):
        top_chunks = search_faiss(index, query_vecs[i], metadata, top_k=top_k)
        b_rows.append(
            {
                "question_id": item["question_id"],
                "system": "B",
                "top_chunks": top_chunks,
            }
        )

    b_out = root / cfg["output_paths"]["retrieval"].format(system="B")
    write_retrieval_results(b_out, b_rows)
    print(f"Wrote {len(b_rows)} System B rows to {b_out}")

    summaries: dict[str, Any] = {}
    if verify:
        summaries["B"] = validate_retrieval_file(
            output_path=b_out,
            expected_question_ids=expected_qids,
            metadata=metadata,
            expected_system="B",
            top_k=top_k,
        )
        print("Verified System B:", summaries["B"])

    if include_wrongctx:
        # Diagnostic only: read company solely to exclude same-company chunks
        diag_questions = load_eval_questions(root, include_company=True)
        company_by_qid = {q["question_id"]: q["company"] for q in diag_questions}

        all_companies = sorted({m["company"] for m in metadata})
        other_ids_by_company = {
            comp: [m["faiss_id"] for m in metadata if m["company"] != comp]
            for comp in all_companies
        }

        wrongctx_rows: list[dict[str, Any]] = []
        for i, item in enumerate(questions):
            qid = item["question_id"]
            gold_company = company_by_qid[qid]
            allowed_ids = other_ids_by_company.get(
                gold_company, [m["faiss_id"] for m in metadata]
            )
            top_chunks = search_faiss(
                index,
                query_vecs[i],
                metadata,
                top_k=top_k,
                allowed_faiss_ids=allowed_ids,
            )
            wrongctx_rows.append(
                {
                    "question_id": qid,
                    "system": "B_wrongctx",
                    "top_chunks": top_chunks,
                }
            )

        wrongctx_out = root / cfg["output_paths"]["retrieval"].format(system="B_wrongctx")
        write_retrieval_results(wrongctx_out, wrongctx_rows)
        print(f"Wrote {len(wrongctx_rows)} B_wrongctx rows to {wrongctx_out}")

        if verify:
            summaries["B_wrongctx"] = validate_retrieval_file(
                output_path=wrongctx_out,
                expected_question_ids=expected_qids,
                metadata=metadata,
                expected_system="B_wrongctx",
                top_k=top_k,
                forbidden_company_by_qid=company_by_qid,
            )
            print("Verified B_wrongctx:", summaries["B_wrongctx"])

    return summaries


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for System B and B_wrongctx retrieval."""
    parser = argparse.ArgumentParser(
        description="Run System B standard vector retrieval and optional B_wrongctx diagnostic."
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root path.")
    parser.add_argument("--batch-size", type=int, default=32, help="Query encoding batch size.")
    parser.add_argument("--device", type=str, default=None, help="Torch device ('cpu' or 'cuda').")
    parser.add_argument(
        "--skip-wrongctx",
        action="store_true",
        help="Skip generating the B_wrongctx diagnostic file.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Validate output files after retrieval (enabled by default).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Disable post-retrieval validation.",
    )
    args = parser.parse_args(argv)

    run_system_b(
        repo_root=args.repo_root,
        include_wrongctx=not args.skip_wrongctx,
        batch_size=args.batch_size,
        device=args.device,
        verify=args.verify and not args.no_verify,
    )


if __name__ == "__main__":
    main()
