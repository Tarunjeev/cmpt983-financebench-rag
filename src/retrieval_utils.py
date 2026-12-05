"""Shared retrieval utilities for Systems B, C1, C2, and diagnostics (#6, #7)."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from src.build_faiss_index import load_config, resolve_repo_root


def load_eval_questions(
    repo_root: Path | None = None,
    include_company: bool = False,
    include_doc_period: bool = False,
) -> list[dict[str, Any]]:
    """Load evaluation questions while enforcing Fairness Rule #6.

    By default returns strictly ``{"question_id", "question"}`` for main
    retrieval systems (B, C1, C2). Set ``include_company=True`` and/or
    ``include_doc_period=True`` only for explicitly labelled diagnostics
    (``B_wrongctx``, ``C1_oracle``).
    """
    root = resolve_repo_root(repo_root)
    cfg = load_config(root)
    eval_path = root / cfg["evaluation"]["dataset_path"]

    questions: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with eval_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            qid = record.get("question_id")
            q_text = record.get("question")
            if not isinstance(qid, str) or not qid.strip():
                raise ValueError(f"Missing/invalid question_id at line {line_num}")
            if qid in seen_ids:
                raise ValueError(f"Duplicate question_id at line {line_num}: {qid!r}")
            seen_ids.add(qid)
            if not isinstance(q_text, str) or not q_text.strip():
                raise ValueError(f"Empty question text for {qid!r} at line {line_num}")

            item: dict[str, Any] = {"question_id": qid, "question": q_text}
            if include_company:
                company = record.get("company")
                if not isinstance(company, str) or not company.strip():
                    raise ValueError(f"Missing/invalid company for {qid!r} at line {line_num}")
                item["company"] = company
            if include_doc_period:
                doc_period = record.get("doc_period")
                if not isinstance(doc_period, int) or isinstance(doc_period, bool):
                    raise ValueError(
                        f"Missing/invalid doc_period for {qid!r} at line {line_num}: {doc_period!r}"
                    )
                item["doc_period"] = doc_period
            questions.append(item)

    if not questions:
        raise ValueError(f"No questions loaded from {eval_path}")
    return questions


def load_chunk_texts(chunks_path: Path) -> dict[str, str]:
    """Load chunk_id -> text mapping from data/chunks.jsonl for reranking."""
    texts: dict[str, str] = {}
    with chunks_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            texts[record["chunk_id"]] = record["text"]
    return texts


def encode_queries(
    questions: list[str],
    model_name: str,
    query_prefix: str = "",
    batch_size: int = 32,
    device: str | None = None,
) -> Any:
    """Encode query strings into L2-normalized float32 vectors for cosine search."""
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    prefixed = [f"{query_prefix}{q}" for q in questions]

    model = SentenceTransformer(model_name, device=selected_device)
    raw = model.encode(
        prefixed,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    vecs = np.ascontiguousarray(raw, dtype=np.float32)
    if vecs.ndim == 1:
        vecs = vecs.reshape(1, -1)
    faiss.normalize_L2(vecs)
    return vecs


def search_faiss(
    index: Any,
    query_vec: Any,
    metadata: list[dict[str, Any]],
    top_k: int,
    allowed_faiss_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Query a shared FAISS IndexFlatIP with optional pre-filtered FAISS ID mask."""
    import faiss
    import numpy as np

    q = np.ascontiguousarray(query_vec, dtype=np.float32)
    if q.ndim == 1:
        q = q.reshape(1, -1)

    if allowed_faiss_ids is None:
        scores, ids = index.search(q, top_k)
    else:
        if not allowed_faiss_ids:
            return []
        sel = faiss.IDSelectorBatch(np.asarray(allowed_faiss_ids, dtype=np.int64))
        params = faiss.SearchParameters(sel=sel)
        k_eff = min(top_k, len(allowed_faiss_ids))
        scores, ids = index.search(q, k_eff, params=params)

    results: list[dict[str, Any]] = []
    rank = 1
    for score, fid in zip(scores[0], ids[0]):
        idx = int(fid)
        if idx < 0:
            continue
        results.append(
            {
                "chunk_id": metadata[idx]["chunk_id"],
                "rank": rank,
                "score": round(float(score), 6),
            }
        )
        rank += 1
    return results


def write_retrieval_results(output_path: Path, rows: list[dict[str, Any]]) -> None:
    """Write retrieval results JSONL matching docs/experiment_contract.md section 4."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_retrieval_file(
    output_path: Path,
    expected_question_ids: list[str],
    metadata: list[dict[str, Any]],
    expected_system: str,
    top_k: int,
    forbidden_company_by_qid: dict[str, str] | None = None,
    score_bounds: tuple[float, float] | None = (-1.01, 1.01),
) -> dict[str, Any]:
    """Validate a retrieval JSONL file against the shared contract schema."""
    with output_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    if len(rows) != len(expected_question_ids):
        raise AssertionError(
            f"{output_path}: expected {len(expected_question_ids)} rows, got {len(rows)}"
        )

    expected_keys = {"question_id", "system", "top_chunks"}
    meta_by_chunk_id = {m["chunk_id"]: m for m in metadata}
    seen_qids: set[str] = set()
    top1_scores: list[float] = []
    companies_retrieved: set[str] = set()

    for idx, row in enumerate(rows):
        if set(row.keys()) != expected_keys:
            raise AssertionError(
                f"{output_path} row {idx}: unexpected keys {sorted(row.keys())}"
            )
        qid = row["question_id"]
        if qid in seen_qids:
            raise AssertionError(f"{output_path}: duplicate question_id {qid!r}")
        seen_qids.add(qid)

        if row["system"] != expected_system:
            raise AssertionError(
                f"{output_path} {qid}: expected system {expected_system!r}, got {row['system']!r}"
            )

        top_chunks = row["top_chunks"]
        if not isinstance(top_chunks, list) or len(top_chunks) != top_k:
            raise AssertionError(
                f"{output_path} {qid}: expected {top_k} chunks, got {len(top_chunks)}"
            )

        ranks = [c.get("rank") for c in top_chunks]
        if ranks != list(range(1, top_k + 1)):
            raise AssertionError(f"{output_path} {qid}: invalid ranks {ranks}")

        chunk_ids = [c.get("chunk_id") for c in top_chunks]
        if len(set(chunk_ids)) != top_k:
            raise AssertionError(f"{output_path} {qid}: duplicate chunk_ids {chunk_ids}")

        scores = [float(c["score"]) for c in top_chunks]
        if any(not math.isfinite(s) for s in scores):
            raise AssertionError(f"{output_path} {qid}: non-finite score {scores}")
        for i in range(len(scores) - 1):
            if scores[i] < scores[i + 1] - 1e-6:
                raise AssertionError(
                    f"{output_path} {qid}: scores not descending {scores}"
                )
        if score_bounds is not None:
            lo, hi = score_bounds
            if any(s < lo or s > hi for s in scores):
                raise AssertionError(f"{output_path} {qid}: score out of bounds {scores}")

        top1_scores.append(scores[0])

        for cid in chunk_ids:
            if cid not in meta_by_chunk_id:
                raise AssertionError(f"{output_path} {qid}: unknown chunk_id {cid!r}")
            chunk_company = meta_by_chunk_id[cid]["company"]
            companies_retrieved.add(chunk_company)
            if forbidden_company_by_qid is not None:
                forbidden = forbidden_company_by_qid[qid]
                if chunk_company == forbidden:
                    raise AssertionError(
                        f"{output_path} {qid}: leaked same-company chunk {cid!r} ({chunk_company!r})"
                    )

    if seen_qids != set(expected_question_ids):
        missing = set(expected_question_ids) - seen_qids
        extra = seen_qids - set(expected_question_ids)
        raise AssertionError(
            f"{output_path}: question_id mismatch (missing={len(missing)}, extra={len(extra)})"
        )

    return {
        "system": expected_system,
        "num_rows": len(rows),
        "top_k": top_k,
        "top1_min": round(min(top1_scores), 6),
        "top1_median": round(statistics.median(top1_scores), 6),
        "top1_max": round(max(top1_scores), 6),
        "unique_companies_retrieved": len(companies_retrieved),
    }
