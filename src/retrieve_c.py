"""System C metadata-filtered retrieval (C1, C2) and C1_oracle diagnostic (#7).

Implements:
- C1: corpus-derived company + fiscal-year filtering with 3-tier fallback (top-5)
- C2: identical metadata filter -> top-20 vector candidates -> cross-encoder rerank
      (BAAI/bge-reranker-base, raw logits) -> top-5
- C1_oracle: gold (company, doc_period) retrieval-only diagnostic (top-5)
"""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from src.build_faiss_index import load_config, load_shared_index, resolve_repo_root
from src.metadata_parser import (
    BASELINE_PARSER_REFINEMENTS,
    DEFAULT_PARSER_REFINEMENTS,
    AliasCatalog,
    FilterDecision,
    ParserRefinements,
    build_company_alias_catalog,
    build_faiss_lookup,
    parse_company,
    parse_fiscal_years,
    select_candidate_faiss_ids,
)
from src.retrieval_utils import (
    encode_queries,
    load_chunk_texts,
    load_eval_questions,
    search_faiss,
    validate_retrieval_file,
    write_retrieval_results,
)


def _format_stage1_diagnostics(
    catalog: AliasCatalog,
    questions: list[dict[str, Any]],
    decisions: list[FilterDecision],
    c2_candidate_count: int,
    oracle_by_qid: dict[str, tuple[str, int]] | None = None,
) -> dict[str, Any]:
    """Compute and print post-hoc Stage 1 diagnostics for Checkpoint 1 review."""
    n = len(decisions)
    tier_counts = Counter(d.tier for d in decisions)
    pool_sizes = [d.pool_size for d in decisions]
    small_pools = [
        {
            "question_id": q["question_id"],
            "tier": d.tier,
            "parsed_company": d.parsed_company,
            "matched_years": d.matched_years,
            "pool_size": d.pool_size,
        }
        for q, d in zip(questions, decisions)
        if d.pool_size < c2_candidate_count
    ]

    cs_aliases = {e.alias for e in catalog.entries if e.case_sensitive}

    print("\n" + "=" * 72)
    print("STAGE 1 DIAGNOSTICS REPORT (CHECKPOINT 1)")
    print("=" * 72)

    print(
        f"\n[1] Corpus-Derived Alias Catalog: {len(catalog.aliases_by_company)} companies, "
        f"{len(catalog.entries)} active aliases, {len(catalog.dropped_collisions)} dropped collisions"
    )
    if catalog.dropped_collisions:
        print("    Dropped collisions:")
        for alias_key, comps in sorted(catalog.dropped_collisions.items()):
            print(f"      - {alias_key!r}: {comps}")
    for company, aliases in sorted(catalog.aliases_by_company.items()):
        tagged = [f"{a}[CS]" if a in cs_aliases else a for a in aliases]
        print(f"    {company:22s}: {', '.join(tagged)}")

    print(f"\n[2] 3-Tier Fallback Breakdown (n={n}):")
    for tier in ("company_and_year", "company_only", "unfiltered"):
        cnt = tier_counts.get(tier, 0)
        pct = 100.0 * cnt / n if n else 0.0
        print(f"    {tier:18s}: {cnt:3d} ({pct:5.1f}%)")

    print(f"\n[3] Candidate Pool Size Distribution (C2 target={c2_candidate_count}):")
    print(
        f"    min={min(pool_sizes)}, median={statistics.median(pool_sizes):.1f}, "
        f"max={max(pool_sizes)}"
    )
    print(f"    Pools < {c2_candidate_count} chunks: {len(small_pools)}")
    for item in small_pools:
        print(f"      - {item}")

    alignment: dict[str, Any] = {}
    if oracle_by_qid is not None:
        company_exact = 0
        company_misses: list[dict[str, Any]] = []
        gold_year_in_pool = 0
        gold_year_exact_tier1 = 0
        year_misses: list[dict[str, Any]] = []

        for q, d in zip(questions, decisions):
            qid = q["question_id"]
            gold_comp, gold_year = oracle_by_qid[qid]
            comp_ok = d.parsed_company == gold_comp
            if comp_ok:
                company_exact += 1
            else:
                company_misses.append(
                    {
                        "question_id": qid,
                        "parsed": d.parsed_company,
                        "alias": d.matched_alias,
                        "gold": gold_comp,
                        "question": q["question"],
                    }
                )

            if comp_ok and d.tier == "company_and_year" and gold_year in d.matched_years:
                gold_year_exact_tier1 += 1
                gold_year_in_pool += 1
            elif comp_ok and d.tier == "company_only":
                # Company-only pool still includes all fiscal years of that company
                gold_year_in_pool += 1
                year_misses.append(
                    {
                        "question_id": qid,
                        "company": gold_comp,
                        "tier": d.tier,
                        "parsed_years": d.parsed_years,
                        "matched_years": d.matched_years,
                        "gold_year": gold_year,
                        "question": q["question"],
                    }
                )
            elif comp_ok:
                year_misses.append(
                    {
                        "question_id": qid,
                        "company": gold_comp,
                        "tier": d.tier,
                        "parsed_years": d.parsed_years,
                        "matched_years": d.matched_years,
                        "gold_year": gold_year,
                        "question": q["question"],
                    }
                )

        alignment = {
            "company_exact": company_exact,
            "company_misses_count": len(company_misses),
            "gold_year_exact_tier1": gold_year_exact_tier1,
            "gold_year_in_pool": gold_year_in_pool,
            "year_misses_count": len(year_misses),
        }

        print(f"\n[4] Post-Hoc Alignment vs. C1_oracle (n={n}):")
        print(f"    Company exact match       : {company_exact}/{n} ({100.0 * company_exact / n:.1f}%)")
        print(
            f"    Gold (company,year) Tier1 : {gold_year_exact_tier1}/{n} "
            f"({100.0 * gold_year_exact_tier1 / n:.1f}%)"
        )
        print(
            f"    Gold (company,year) in pool: {gold_year_in_pool}/{n} "
            f"({100.0 * gold_year_in_pool / n:.1f}%)"
        )

        if company_misses:
            print(f"    Company misses/mismatches ({len(company_misses)}):")
            for m in company_misses:
                snippet = m["question"][:95]
                print(
                    f"      - {m['question_id']}: parsed={m['parsed']!r} (alias={m['alias']!r}) "
                    f"vs gold={m['gold']!r} | {snippet!r}"
                )

        if year_misses:
            print(f"    Year misses or Tier-2 relaxations ({len(year_misses)}):")
            for m in year_misses[:20]:
                snippet = m["question"][:80]
                print(
                    f"      - {m['question_id']} ({m['company']}, {m['tier']}): "
                    f"parsed={m['parsed_years']} matched={m['matched_years']} "
                    f"gold={m['gold_year']} | {snippet!r}"
                )
            if len(year_misses) > 20:
                print(f"      ... and {len(year_misses) - 20} more")

    print("=" * 72 + "\n")

    return {
        "num_companies": len(catalog.aliases_by_company),
        "num_aliases": len(catalog.entries),
        "dropped_collisions": catalog.dropped_collisions,
        "tier_counts": dict(tier_counts),
        "pool_min": min(pool_sizes) if pool_sizes else 0,
        "pool_median": statistics.median(pool_sizes) if pool_sizes else 0,
        "pool_max": max(pool_sizes) if pool_sizes else 0,
        "small_pools": small_pools,
        "oracle_alignment": alignment,
    }


def rerank_candidates_batch(
    questions: list[dict[str, Any]],
    candidate_lists: list[list[dict[str, Any]]],
    chunk_texts: dict[str, str],
    model_name: str,
    top_k: int,
    batch_size: int = 32,
    device: str | None = None,
) -> list[list[dict[str, Any]]]:
    """Rerank filtered candidate lists with a CrossEncoder and return top_k raw logits."""
    import torch
    from sentence_transformers import CrossEncoder

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pairs: list[tuple[str, str]] = []
    offsets: list[tuple[int, int]] = []

    for q_item, cands in zip(questions, candidate_lists):
        start = len(pairs)
        q_text = q_item["question"]
        for cand in cands:
            cid = cand["chunk_id"]
            if cid not in chunk_texts:
                raise KeyError(f"Chunk text missing for candidate chunk_id {cid!r}")
            pairs.append((q_text, chunk_texts[cid]))
        offsets.append((start, len(pairs)))

    print(
        f"Reranking {len(pairs)} (question, chunk) pairs across {len(questions)} queries "
        f"with {model_name} on {selected_device} (batch_size={batch_size})..."
    )
    reranker = CrossEncoder(model_name, device=selected_device)
    raw_scores = reranker.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=True,
    )

    reranked_all: list[list[dict[str, Any]]] = []
    for cands, (start, end) in zip(candidate_lists, offsets):
        q_scores = raw_scores[start:end]
        scored = [
            (float(score), int(cand["rank"]), cand["chunk_id"])
            for cand, score in zip(cands, q_scores)
        ]
        # Descending CrossEncoder logit; tie-break by original dense rank
        scored.sort(key=lambda item: (-item[0], item[1]))
        top_entries = [
            {
                "chunk_id": cid,
                "rank": rank,
                "score": round(score, 6),
            }
            for rank, (score, _orig_rank, cid) in enumerate(scored[:top_k], start=1)
        ]
        reranked_all.append(top_entries)
    return reranked_all


def run_system_c(
    repo_root: Path | None = None,
    include_c1: bool = True,
    include_c2: bool = True,
    include_oracle: bool = True,
    batch_size: int = 32,
    rerank_batch_size: int = 32,
    device: str | None = None,
    verify: bool = True,
    print_diagnostics: bool = True,
    refinements: ParserRefinements = DEFAULT_PARSER_REFINEMENTS,
) -> dict[str, Any]:
    """Run System C1, System C2 (reranked), and C1_oracle diagnostic."""
    root = resolve_repo_root(repo_root)
    cfg = load_config(root)
    retrieval_cfg = cfg["retrieval"]
    top_k = int(retrieval_cfg["top_k"])
    c2_candidate_count = int(retrieval_cfg.get("c2_candidate_count", 20))
    model_name = retrieval_cfg["embedding_model"]
    query_prefix = retrieval_cfg.get("query_prefix", "")
    reranker_model = cfg.get("reranking", {}).get("model", "BAAI/bge-reranker-base")
    chunks_path = root / cfg["documents"]["chunks_path"]

    index, metadata, _ = load_shared_index(root, verify_sha256=True)
    md_index = build_faiss_lookup(metadata)

    # Strictly read only question_id and question for main C1/C2 (Fairness Rule #6)
    questions = load_eval_questions(root, include_company=False, include_doc_period=False)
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

    summaries: dict[str, Any] = {}
    catalog: AliasCatalog | None = None
    decisions: list[FilterDecision] = []

    if include_c1 or include_c2:
        catalog = build_company_alias_catalog(
            metadata, chunks_path=chunks_path, refinements=refinements
        )
        for item in questions:
            q_text = item["question"]
            parsed_comp, matched_alias = parse_company(q_text, catalog)
            parsed_years = parse_fiscal_years(
                q_text,
                allow_attached_quarter=refinements.enable_attached_quarter_years,
            )
            decisions.append(
                select_candidate_faiss_ids(
                    parsed_company=parsed_comp,
                    parsed_years=parsed_years,
                    md_index=md_index,
                    matched_alias=matched_alias,
                    min_candidates=top_k,
                )
            )

    if include_c1:
        c1_rows: list[dict[str, Any]] = []
        for i, (item, decision) in enumerate(zip(questions, decisions)):
            top_chunks = search_faiss(
                index,
                query_vecs[i],
                metadata,
                top_k=top_k,
                allowed_faiss_ids=decision.allowed_faiss_ids,
            )
            c1_rows.append(
                {
                    "question_id": item["question_id"],
                    "system": "C1",
                    "top_chunks": top_chunks,
                }
            )

        c1_out = root / cfg["output_paths"]["retrieval"].format(system="C1")
        write_retrieval_results(c1_out, c1_rows)
        print(f"Wrote {len(c1_rows)} System C1 rows to {c1_out}")

        if verify:
            summaries["C1"] = validate_retrieval_file(
                output_path=c1_out,
                expected_question_ids=expected_qids,
                metadata=metadata,
                expected_system="C1",
                top_k=top_k,
            )
            print("Verified System C1:", summaries["C1"])

    if include_c2:
        # Strict filter parity with C1: retrieve min(c2_candidate_count, pool_size) candidates
        c2_candidate_lists: list[list[dict[str, Any]]] = [
            search_faiss(
                index,
                query_vecs[i],
                metadata,
                top_k=c2_candidate_count,
                allowed_faiss_ids=decision.allowed_faiss_ids,
            )
            for i, decision in enumerate(decisions)
        ]
        chunk_texts = load_chunk_texts(chunks_path)
        reranked_lists = rerank_candidates_batch(
            questions=questions,
            candidate_lists=c2_candidate_lists,
            chunk_texts=chunk_texts,
            model_name=reranker_model,
            top_k=top_k,
            batch_size=rerank_batch_size,
            device=device,
        )

        c2_rows = [
            {
                "question_id": item["question_id"],
                "system": "C2",
                "top_chunks": top_chunks,
            }
            for item, top_chunks in zip(questions, reranked_lists)
        ]
        c2_out = root / cfg["output_paths"]["retrieval"].format(system="C2")
        write_retrieval_results(c2_out, c2_rows)
        print(f"Wrote {len(c2_rows)} System C2 rows to {c2_out}")

        if verify:
            # Raw CrossEncoder logits are unbounded finite floats (Decision 4A)
            summaries["C2"] = validate_retrieval_file(
                output_path=c2_out,
                expected_question_ids=expected_qids,
                metadata=metadata,
                expected_system="C2",
                top_k=top_k,
                score_bounds=None,
            )
            print("Verified System C2:", summaries["C2"])

    oracle_by_qid: dict[str, tuple[str, int]] | None = None
    if include_oracle:
        # Diagnostic only: read gold company + doc_period exclusively for C1_oracle
        diag_questions = load_eval_questions(
            root, include_company=True, include_doc_period=True
        )
        oracle_by_qid = {
            q["question_id"]: (q["company"], int(q["doc_period"])) for q in diag_questions
        }

        oracle_rows: list[dict[str, Any]] = []
        for i, item in enumerate(questions):
            qid = item["question_id"]
            gold_comp, gold_year = oracle_by_qid[qid]
            allowed_ids = md_index.by_company_year.get((gold_comp, gold_year))
            if not allowed_ids or len(allowed_ids) < top_k:
                raise ValueError(
                    f"C1_oracle: insufficient chunks for {qid!r} "
                    f"({gold_comp!r}, {gold_year}): {len(allowed_ids or [])}"
                )
            top_chunks = search_faiss(
                index,
                query_vecs[i],
                metadata,
                top_k=top_k,
                allowed_faiss_ids=allowed_ids,
            )
            oracle_rows.append(
                {
                    "question_id": qid,
                    "system": "C1_oracle",
                    "top_chunks": top_chunks,
                }
            )

        oracle_out = root / cfg["output_paths"]["retrieval"].format(system="C1_oracle")
        write_retrieval_results(oracle_out, oracle_rows)
        print(f"Wrote {len(oracle_rows)} C1_oracle rows to {oracle_out}")

        if verify:
            summaries["C1_oracle"] = validate_retrieval_file(
                output_path=oracle_out,
                expected_question_ids=expected_qids,
                metadata=metadata,
                expected_system="C1_oracle",
                top_k=top_k,
            )
            print("Verified C1_oracle:", summaries["C1_oracle"])

    if print_diagnostics and (include_c1 or include_c2) and catalog is not None:
        summaries["diagnostics"] = _format_stage1_diagnostics(
            catalog=catalog,
            questions=questions,
            decisions=decisions,
            c2_candidate_count=c2_candidate_count,
            oracle_by_qid=oracle_by_qid,
        )

    return summaries


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for System C retrieval."""
    parser = argparse.ArgumentParser(
        description="Run System C metadata-filtered retrieval (C1, C2, and C1_oracle)."
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root path.")
    parser.add_argument(
        "--stage",
        choices=("c1", "all"),
        default="all",
        help="Execution stage: 'c1' runs C1 + C1_oracle; 'all' runs C1 + C2 + C1_oracle.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Query encoding batch size.")
    parser.add_argument(
        "--rerank-batch-size",
        type=int,
        default=32,
        help="Cross-encoder reranking batch size for C2.",
    )
    parser.add_argument("--device", type=str, default=None, help="Torch device ('cpu' or 'cuda').")
    parser.add_argument(
        "--skip-oracle",
        action="store_true",
        help="Skip generating the C1_oracle diagnostic file.",
    )
    parser.add_argument(
        "--no-refinements",
        action="store_true",
        help="Disable Checkpoint 1 parser refinements (cover tickers, XnY, Q-attached years).",
    )
    parser.add_argument(
        "--no-diagnostics",
        action="store_true",
        help="Suppress printing the parser/pool diagnostics report.",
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

    run_system_c(
        repo_root=args.repo_root,
        include_c1=True,
        include_c2=(args.stage == "all"),
        include_oracle=not args.skip_oracle,
        batch_size=args.batch_size,
        rerank_batch_size=args.rerank_batch_size,
        device=args.device,
        verify=args.verify and not args.no_verify,
        print_diagnostics=not args.no_diagnostics,
        refinements=(
            BASELINE_PARSER_REFINEMENTS if args.no_refinements else DEFAULT_PARSER_REFINEMENTS
        ),
    )


if __name__ == "__main__":
    main()
