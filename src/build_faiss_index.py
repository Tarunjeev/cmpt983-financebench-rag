"""Build, load, and verify the shared FAISS index over data/chunks.jsonl."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

REQUIRED_CHUNK_KEYS = (
    "chunk_id",
    "text",
    "company",
    "doc_name",
    "fiscal_year",
    "page_number",
)

SANITY_QUERY = "What were the consolidated net sales and gross margin?"


def resolve_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing configs/experiment.json."""
    candidates: list[Path] = []
    if start is not None:
        resolved = start.resolve()
        candidates.extend([resolved, *resolved.parents])
    cwd = Path.cwd().resolve()
    candidates.extend([cwd, *cwd.parents])
    module_root = Path(__file__).resolve().parent.parent
    candidates.extend([module_root, *module_root.parents])

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "configs" / "experiment.json").is_file():
            return candidate

    raise FileNotFoundError(
        "Could not locate configs/experiment.json from start, cwd, or module path."
    )


def load_config(repo_root: Path) -> dict[str, Any]:
    """Load the shared experiment configuration JSON."""
    config_path = repo_root / "configs" / "experiment.json"
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using 1 MiB streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def count_nonempty_lines(path: Path) -> int:
    """Count non-blank lines in a text/JSONL file."""
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _is_valid_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def iter_chunks(chunks_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Stream and validate chunks from chunks_path, optionally stopping at limit."""
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")

    chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with chunks_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            record = json.loads(line)
            missing = [k for k in REQUIRED_CHUNK_KEYS if k not in record]
            if missing:
                raise ValueError(
                    f"Line {line_num} in {chunks_path} missing required keys: {missing}"
                )

            chunk_id = record["chunk_id"]
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(f"Invalid chunk_id at line {line_num}: {chunk_id!r}")
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id at line {line_num}: {chunk_id!r}")
            seen_ids.add(chunk_id)

            text = record["text"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Empty chunk text for {chunk_id!r} at line {line_num}")

            if not isinstance(record["company"], str) or not record["company"].strip():
                raise ValueError(f"Invalid company for {chunk_id!r} at line {line_num}")
            if not isinstance(record["doc_name"], str) or not record["doc_name"].strip():
                raise ValueError(f"Invalid doc_name for {chunk_id!r} at line {line_num}")
            if not _is_valid_int(record["fiscal_year"]):
                raise ValueError(
                    f"Invalid fiscal_year for {chunk_id!r} at line {line_num}: {record['fiscal_year']!r}"
                )
            if not _is_valid_int(record["page_number"]) or record["page_number"] < 0:
                raise ValueError(
                    f"Invalid page_number for {chunk_id!r} at line {line_num}: {record['page_number']!r}"
                )

            chunks.append(record)
            if limit is not None and len(chunks) >= limit:
                break

    if not chunks:
        raise ValueError(f"No chunks loaded from {chunks_path}")
    return chunks


def write_metadata_sidecar(chunks: list[dict[str, Any]], metadata_path: Path) -> None:
    """Write lightweight chunk metadata aligned 1:1 with FAISS row IDs 0..N-1."""
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as f:
        for faiss_id, chunk in enumerate(chunks):
            entry = {
                "faiss_id": faiss_id,
                "chunk_id": chunk["chunk_id"],
                "company": chunk["company"],
                "doc_name": chunk["doc_name"],
                "fiscal_year": chunk["fiscal_year"],
                "page_number": chunk["page_number"],
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_metadata_sidecar(metadata_path: Path) -> list[dict[str, Any]]:
    """Load the aligned chunk metadata sidecar JSONL."""
    with metadata_path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _resolve_device(requested: str | None) -> str:
    import torch

    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_paths(root: Path, cfg: dict[str, Any]) -> tuple[Path, Path, Path, Path]:
    chunks_path = root / cfg["documents"]["chunks_path"]
    retrieval_cfg = cfg["retrieval"]
    index_path = root / retrieval_cfg["index_path"]
    metadata_path = root / retrieval_cfg["metadata_path"]
    manifest_path = root / retrieval_cfg["manifest_path"]
    return chunks_path, index_path, metadata_path, manifest_path


def build_index(
        repo_root: Path | None = None,
        batch_size: int | None = None,
        device: str | None = None,
        limit: int | None = None,
) -> dict[str, Any]:
    """Encode chunks with BGE and write the shared FAISS IndexFlatIP + sidecar."""
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    t_start = time.perf_counter()
    root = resolve_repo_root(repo_root)
    cfg = load_config(root)
    chunks_path, index_path, metadata_path, manifest_path = _resolve_paths(root, cfg)

    embedding_model = cfg["retrieval"]["embedding_model"]
    chunks_sha256 = sha256_file(chunks_path)
    chunks_total = count_nonempty_lines(chunks_path)
    chunks = iter_chunks(chunks_path, limit=limit)

    selected_device = _resolve_device(device)
    selected_batch_size = batch_size or (128 if selected_device.startswith("cuda") else 32)
    passage_prefix = ""

    print(
        f"Building FAISS index for {len(chunks)}/{chunks_total} chunks "
        f"using {embedding_model} on {selected_device} (batch_size={selected_batch_size})..."
    )

    model = SentenceTransformer(embedding_model, device=selected_device)
    texts = [chunk["text"] for chunk in chunks]
    raw_embeddings = model.encode(
        texts,
        batch_size=selected_batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    embeddings = np.ascontiguousarray(raw_embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise RuntimeError(
            f"Unexpected embeddings shape {embeddings.shape} for {len(chunks)} chunks."
        )
    faiss.normalize_L2(embeddings)

    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    write_metadata_sidecar(chunks, metadata_path)

    build_seconds = round(time.perf_counter() - t_start, 2)
    manifest: dict[str, Any] = {
        "embedding_model": embedding_model,
        "dimension": dim,
        "num_chunks": len(chunks),
        "chunks_total_in_file": chunks_total,
        "is_subset_build": len(chunks) != chunks_total,
        "index_type": "IndexFlatIP",
        "similarity": cfg["retrieval"]["similarity"],
        "normalized": True,
        "passage_prefix": passage_prefix,
        "chunks_path": cfg["documents"]["chunks_path"],
        "chunks_sha256": chunks_sha256,
        "device_used": selected_device,
        "batch_size": selected_batch_size,
        "build_seconds": build_seconds,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(f"Saved index to {index_path} ({index.ntotal} vectors, dim={dim}) in {build_seconds}s")
    return manifest


def load_shared_index(
        repo_root: Path | None = None,
        verify_sha256: bool = True,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    """Load the shared FAISS index, aligned metadata sidecar, and manifest."""
    import faiss

    root = resolve_repo_root(repo_root)
    cfg = load_config(root)
    chunks_path, index_path, metadata_path, manifest_path = _resolve_paths(root, cfg)

    index = faiss.read_index(str(index_path))
    metadata = load_metadata_sidecar(metadata_path)
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    if index.ntotal != len(metadata) or index.ntotal != manifest["num_chunks"]:
        raise RuntimeError(
            f"Index/metadata/manifest size mismatch: "
            f"ntotal={index.ntotal}, metadata={len(metadata)}, manifest={manifest['num_chunks']}"
        )

    if verify_sha256 and chunks_path.exists():
        current_sha = sha256_file(chunks_path)
        if current_sha != manifest["chunks_sha256"]:
            raise RuntimeError(
                "data/chunks.jsonl SHA-256 changed since the index was built; "
                "rebuild the shared FAISS index before running retrieval."
            )

    return index, metadata, manifest


def verify_index(
        repo_root: Path | None = None,
        sample_norm_checks: int = 500,
        self_retrieval_checks: int = 5,
        seed: int = 42,
        device: str | None = None,
) -> dict[str, Any]:
    """Verify FAISS count, dimension, unit norms, metadata alignment, and retrieval."""
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    root = resolve_repo_root(repo_root)
    cfg = load_config(root)
    chunks_path, _, _, _ = _resolve_paths(root, cfg)

    index, metadata, manifest = load_shared_index(root, verify_sha256=True)
    ntotal = int(index.ntotal)

    if index.d != manifest["dimension"]:
        raise AssertionError(f"Dimension mismatch: {index.d} != {manifest['dimension']}")
    if not isinstance(index, faiss.IndexFlatIP):
        raise AssertionError(f"Expected faiss.IndexFlatIP, got {type(index).__name__}")

    total_lines = count_nonempty_lines(chunks_path)
    if not manifest["is_subset_build"] and ntotal != total_lines:
        raise AssertionError(f"Index count {ntotal} != chunks line count {total_lines}")

    # 1. Unit-norm check across sampled reconstructed vectors
    rng = random.Random(seed)
    norm_indices = rng.sample(range(ntotal), k=min(sample_norm_checks, ntotal))
    max_norm_err = 0.0
    for idx in norm_indices:
        vec = index.reconstruct(idx)
        err = abs(float(np.linalg.norm(vec)) - 1.0)
        max_norm_err = max(max_norm_err, err)
        if err >= 1e-4:
            raise AssertionError(f"Vector {idx} is not unit-normalized (norm error={err})")

    # 2. 1:1 metadata alignment check against data/chunks.jsonl
    meta_check_indices = {0, ntotal // 2, ntotal - 1}
    meta_check_indices.update(rng.sample(range(ntotal), k=min(100, ntotal)))
    chunks = iter_chunks(chunks_path, limit=ntotal if manifest["is_subset_build"] else None)
    compare_fields = ("chunk_id", "company", "doc_name", "fiscal_year", "page_number")
    for idx in sorted(meta_check_indices):
        meta_row = metadata[idx]
        chunk_row = chunks[idx]
        if meta_row["faiss_id"] != idx:
            raise AssertionError(f"Sidecar faiss_id {meta_row['faiss_id']} != {idx}")
        for field in compare_fields:
            if meta_row[field] != chunk_row[field]:
                raise AssertionError(
                    f"Metadata mismatch at row {idx} field {field}: "
                    f"{meta_row[field]!r} != {chunk_row[field]!r}"
                )

    # 3. Self-retrieval check with the configured embedding model
    selected_device = _resolve_device(device)
    model = SentenceTransformer(manifest["embedding_model"], device=selected_device)
    self_indices = rng.sample(range(ntotal), k=min(self_retrieval_checks, ntotal))
    self_texts = [chunks[idx]["text"] for idx in self_indices]
    q_vecs = np.ascontiguousarray(
        model.encode(self_texts, normalize_embeddings=True, convert_to_numpy=True),
        dtype=np.float32,
    )
    faiss.normalize_L2(q_vecs)
    scores, ids = index.search(q_vecs, 1)

    min_self_score = 1.0
    for row_i, expected_idx in enumerate(self_indices):
        got_id = int(ids[row_i][0])
        got_score = float(scores[row_i][0])
        min_self_score = min(min_self_score, got_score)
        if got_id != expected_idx:
            raise AssertionError(
                f"Self-retrieval failed at index {expected_idx}: got rank-1 id {got_id}"
            )
        if got_score <= 0.999:
            raise AssertionError(
                f"Self-retrieval score too low at index {expected_idx}: {got_score}"
            )

    # 4. Natural-language semantic sanity query
    top_k = min(int(cfg["retrieval"]["top_k"]), ntotal)
    sanity_vec = np.ascontiguousarray(
        model.encode([SANITY_QUERY], normalize_embeddings=True, convert_to_numpy=True),
        dtype=np.float32,
    )
    faiss.normalize_L2(sanity_vec)
    q_scores, q_ids = index.search(sanity_vec, top_k)
    score_list = [float(s) for s in q_scores[0]]
    for i in range(len(score_list) - 1):
        if score_list[i] < score_list[i + 1] - 1e-6:
            raise AssertionError(f"Returned scores are not descending: {score_list}")
    if any(s < -1.01 or s > 1.01 for s in score_list):
        raise AssertionError(f"Cosine scores out of bounds: {score_list}")

    print(
        f"Verification passed ({ntotal} vectors, dim={index.d}, max_norm_err={max_norm_err:.2e}, min_self_score={min_self_score:.6f})")
    print(f"Sanity query: {SANITY_QUERY!r}")
    for rank, (score, cid_idx) in enumerate(zip(score_list, q_ids[0]), start=1):
        m = metadata[int(cid_idx)]
        print(
            f"  [{rank}] score={score:.4f} | {m['chunk_id']} | "
            f"{m['company']} FY{m['fiscal_year']} p.{m['page_number']}"
        )

    return {
        "ntotal": ntotal,
        "dimension": int(index.d),
        "norm_checks": len(norm_indices),
        "max_norm_err": max_norm_err,
        "metadata_checks": len(meta_check_indices),
        "self_retrieval_checks": len(self_indices),
        "min_self_score": min_self_score,
        "sanity_scores": score_list,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for building and verifying the shared FAISS index."""
    parser = argparse.ArgumentParser(description="Build and verify the shared FAISS index.")
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root path.")
    parser.add_argument("--batch-size", type=int, default=None, help="Embedding batch size.")
    parser.add_argument("--device", type=str, default=None, help="Torch device ('cuda' or 'cpu').")
    parser.add_argument("--limit", type=int, default=None, help="Optional chunk limit for smoke tests.")
    parser.add_argument("--verify", action="store_true", help="Run verification after building.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify an existing index.")
    args = parser.parse_args(argv)

    if not args.verify_only:
        build_index(
            repo_root=args.repo_root,
            batch_size=args.batch_size,
            device=args.device,
            limit=args.limit,
        )
    if args.verify or args.verify_only:
        verify_index(repo_root=args.repo_root, device=args.device)


if __name__ == "__main__":
    main()
