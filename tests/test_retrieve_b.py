"""Unit tests for System B, B_wrongctx, and shared retrieval utilities (#6)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

from src.build_faiss_index import resolve_repo_root, sha256_file, write_metadata_sidecar
from src.retrieval_utils import load_eval_questions, validate_retrieval_file
from src.retrieve_b import run_system_b


class TestRetrieveSystemB(unittest.TestCase):
    """Tests using real FAISS IndexFlatIP + numpy (SentenceTransformer mocked)."""

    def test_load_eval_questions_strict_leakage_guard(self) -> None:
        root = resolve_repo_root()
        rows = load_eval_questions(root, include_company=False)
        self.assertEqual(len(rows), 150)
        for row in rows:
            self.assertEqual(set(row.keys()), {"question_id", "question"})

        diag_rows = load_eval_questions(root, include_company=True)
        self.assertEqual(len(diag_rows), 150)
        for row in diag_rows:
            self.assertEqual(set(row.keys()), {"question_id", "question", "company"})

    def test_system_b_and_wrongctx_real_faiss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "data").mkdir()
            (root / "index").mkdir()
            (root / "results").mkdir()

            query_prefix = "Represent this sentence for searching relevant passages: "
            cfg = {
                "evaluation": {"dataset_path": "data/eval_set.jsonl"},
                "documents": {"chunks_path": "data/chunks.jsonl"},
                "retrieval": {
                    "embedding_model": "BAAI/bge-small-en-v1.5",
                    "query_prefix": query_prefix,
                    "vector_index": "FAISS",
                    "similarity": "cosine",
                    "index_path": "index/faiss.index",
                    "metadata_path": "index/chunk_metadata.jsonl",
                    "manifest_path": "index/index_meta.json",
                    "top_k": 5,
                },
                "output_paths": {"retrieval": "results/retrieval_{system}.jsonl"},
            }
            (root / "configs" / "experiment.json").write_text(
                json.dumps(cfg), encoding="utf-8"
            )

            # Build 12 chunks across 3 companies (4 chunks each) in 4D vector space
            companies = ["Alpha", "Beta", "Gamma"]
            chunks = []
            vectors = []
            for ci, comp in enumerate(companies):
                for j in range(4):
                    cid = f"{comp.upper()}_2022_10K_p{j}_c0"
                    chunks.append(
                        {
                            "chunk_id": cid,
                            "text": f"{comp} revenue metric {j}",
                            "company": comp,
                            "doc_name": f"{comp.upper()}_2022_10K",
                            "fiscal_year": 2022,
                            "page_number": j,
                        }
                    )
                    vec = np.zeros(4, dtype=np.float32)
                    vec[ci] = 1.0 - 0.05 * j
                    vec[3] = 0.2 + 0.1 * j
                    vectors.append(vec)

            chunks_path = root / "data" / "chunks.jsonl"
            chunks_path.write_text(
                "\n".join(json.dumps(c) for c in chunks) + "\n", encoding="utf-8"
            )

            mat = np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
            faiss.normalize_L2(mat)
            index = faiss.IndexFlatIP(4)
            index.add(mat)
            faiss.write_index(index, str(root / "index" / "faiss.index"))
            write_metadata_sidecar(chunks, root / "index" / "chunk_metadata.jsonl")

            manifest = {
                "embedding_model": "BAAI/bge-small-en-v1.5",
                "dimension": 4,
                "num_chunks": len(chunks),
                "chunks_sha256": sha256_file(chunks_path),
            }
            (root / "index" / "index_meta.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            eval_rows = [
                {
                    "question_id": "q_alpha",
                    "question": "What was Alpha revenue?",
                    "company": "Alpha",
                    "answer": "$100M",
                    "evidence": [{"doc_name": "ALPHA_2022_10K", "page_number": 0}],
                },
                {
                    "question_id": "q_beta",
                    "question": "What was Beta revenue?",
                    "company": "Beta",
                    "answer": "$200M",
                    "evidence": [{"doc_name": "BETA_2022_10K", "page_number": 0}],
                },
            ]
            (root / "data" / "eval_set.jsonl").write_text(
                "\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8"
            )

            seen_prefixed_queries: list[str] = []

            class _FakeST:
                def __init__(self, model_name: str, device: str = "cpu"):
                    self.model_name = model_name

                def encode(self, texts, **kwargs):
                    seen_prefixed_queries.extend(texts)
                    out = []
                    for t in texts:
                        v = np.zeros(4, dtype=np.float32)
                        if "Alpha" in t:
                            v[0] = 1.0
                            v[3] = 0.2
                        else:
                            v[1] = 1.0
                            v[3] = 0.2
                        out.append(v)
                    arr = np.ascontiguousarray(np.vstack(out), dtype=np.float32)
                    faiss.normalize_L2(arr)
                    return arr

            with patch("sentence_transformers.SentenceTransformer", _FakeST):
                summaries = run_system_b(
                    repo_root=root, include_wrongctx=True, batch_size=2, device="cpu", verify=True
                )

            # Confirm query_prefix was prepended to every query
            self.assertEqual(len(seen_prefixed_queries), 2)
            self.assertTrue(all(q.startswith(query_prefix) for q in seen_prefixed_queries))

            # System B retrieves matching company at rank 1
            with (root / "results" / "retrieval_B.jsonl").open(encoding="utf-8") as f:
                b_rows = [json.loads(l) for l in f]
            self.assertEqual(b_rows[0]["top_chunks"][0]["chunk_id"], "ALPHA_2022_10K_p0_c0")
            self.assertEqual(b_rows[1]["top_chunks"][0]["chunk_id"], "BETA_2022_10K_p0_c0")

            # B_wrongctx retrieves zero chunks from the question's own company
            with (root / "results" / "retrieval_B_wrongctx.jsonl").open(encoding="utf-8") as f:
                w_rows = [json.loads(l) for l in f]
            self.assertTrue(
                all(not c["chunk_id"].startswith("ALPHA_") for c in w_rows[0]["top_chunks"])
            )
            self.assertTrue(
                all(not c["chunk_id"].startswith("BETA_") for c in w_rows[1]["top_chunks"])
            )
            self.assertEqual(summaries["B"]["num_rows"], 2)
            self.assertEqual(summaries["B_wrongctx"]["num_rows"], 2)

    def test_validate_retrieval_file_rejects_bad_inputs(self) -> None:
        metadata = [
            {"faiss_id": i, "chunk_id": f"C{i}", "company": "Alpha" if i == 0 else "Beta"}
            for i in range(6)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.jsonl"

            # 1. Extra leaked field
            p.write_text(
                json.dumps(
                    {
                        "question_id": "q1",
                        "system": "B",
                        "answer": "leaked",
                        "top_chunks": [{"chunk_id": f"C{i}", "rank": i + 1, "score": 0.9 - 0.1 * i} for i in range(5)],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "unexpected keys"):
                validate_retrieval_file(p, ["q1"], metadata, "B", 5)

            # 2. Same-company chunk in B_wrongctx
            p.write_text(
                json.dumps(
                    {
                        "question_id": "q1",
                        "system": "B_wrongctx",
                        "top_chunks": [{"chunk_id": f"C{i}", "rank": i + 1, "score": 0.9 - 0.1 * i} for i in range(5)],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "leaked same-company chunk"):
                validate_retrieval_file(
                    p, ["q1"], metadata, "B_wrongctx", 5, forbidden_company_by_qid={"q1": "Alpha"}
                )


if __name__ == "__main__":
    unittest.main()
