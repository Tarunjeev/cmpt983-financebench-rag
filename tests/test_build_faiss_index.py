"""Pure-Python unit tests for src/build_faiss_index.py (zero ML dependencies)."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from src import build_faiss_index as bfi


def _hash_embed(text: str, dim: int = 8) -> list[float]:
    """Deterministic unit-normalized vector from text bytes."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i] / 255.0) * 2.0 - 1.0) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


class _FakeArray:
    """Minimal 2D/1D array stand-in supporting shape, ndim, float32, and iteration."""

    def __init__(self, rows):
        self._rows = [list(r) for r in rows] if rows and isinstance(rows[0], (list, tuple, _FakeArray)) else [list(rows)] if not rows else list(rows)
        if rows and isinstance(rows[0], (list, tuple, _FakeArray)):
            self._is_2d = True
            self.shape = (len(self._rows), len(self._rows[0]) if self._rows else 0)
            self.ndim = 2
        else:
            self._is_2d = False
            self.shape = (len(self._rows),)
            self.ndim = 1

    def __iter__(self):
        return iter(self._rows)

    def __getitem__(self, idx):
        return self._rows[idx]

    def __len__(self):
        return len(self._rows)


def _make_mock_ml_modules(dim: int = 8) -> dict[str, types.ModuleType]:
    """Build lightweight in-memory mocks for numpy, faiss, torch, sentence_transformers."""
    fake_np = types.ModuleType("numpy")
    fake_np.float32 = "float32"

    def ascontiguousarray(arr, dtype=None):
        if isinstance(arr, _FakeArray):
            return arr
        return _FakeArray(arr)

    class _Linalg:
        @staticmethod
        def norm(vec) -> float:
            vals = list(vec)
            return math.sqrt(sum(float(x) * float(x) for x in vals))

    fake_np.ascontiguousarray = ascontiguousarray
    fake_np.linalg = _Linalg()

    fake_faiss = types.ModuleType("faiss")

    class IndexFlatIP:
        def __init__(self, d: int):
            self.d = d
            self._vectors: list[list[float]] = []

        @property
        def ntotal(self) -> int:
            return len(self._vectors)

        def add(self, arr: _FakeArray) -> None:
            for row in arr:
                vals = [float(x) for x in row]
                if len(vals) != self.d:
                    raise ValueError(f"Expected dim {self.d}, got {len(vals)}")
                self._vectors.append(vals)

        def reconstruct(self, idx: int) -> list[float]:
            return list(self._vectors[idx])

        def search(self, queries: _FakeArray, k: int):
            all_scores = []
            all_ids = []
            for q in queries:
                q_vals = [float(x) for x in q]
                scored = [
                    (sum(a * b for a, b in zip(q_vals, v)), idx)
                    for idx, v in enumerate(self._vectors)
                ]
                scored.sort(key=lambda item: (-item[0], item[1]))
                top = scored[:k]
                all_scores.append([s for s, _ in top])
                all_ids.append([i for _, i in top])
            return all_scores, all_ids

    def normalize_L2(arr: _FakeArray) -> None:
        for i, row in enumerate(arr._rows):
            norm = math.sqrt(sum(float(x) * float(x) for x in row)) or 1.0
            arr._rows[i] = [float(x) / norm for x in row]

    def write_index(index: IndexFlatIP, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"d": index.d, "vectors": index._vectors}, f)

    def read_index(path: str) -> IndexFlatIP:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        idx = IndexFlatIP(payload["d"])
        idx._vectors = payload["vectors"]
        return idx

    fake_faiss.IndexFlatIP = IndexFlatIP
    fake_faiss.normalize_L2 = normalize_L2
    fake_faiss.write_index = write_index
    fake_faiss.read_index = read_index

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)

    fake_st = types.ModuleType("sentence_transformers")

    class SentenceTransformer:
        def __init__(self, model_name: str, device: str = "cpu"):
            self.model_name = model_name
            self.device = device

        def encode(
            self,
            texts,
            batch_size: int = 32,
            normalize_embeddings: bool = True,
            convert_to_numpy: bool = True,
            show_progress_bar: bool = False,
        ):
            return _FakeArray([_hash_embed(t, dim=dim) for t in texts])

    fake_st.SentenceTransformer = SentenceTransformer

    return {
        "numpy": fake_np,
        "faiss": fake_faiss,
        "torch": fake_torch,
        "sentence_transformers": fake_st,
    }


class TestBuildFaissIndex(unittest.TestCase):
    """Test suite for Issue #5 shared FAISS index builder."""

    def test_config_has_index_paths(self) -> None:
        root = bfi.resolve_repo_root()
        cfg = bfi.load_config(root)
        retrieval = cfg["retrieval"]
        self.assertEqual(retrieval["embedding_model"], "BAAI/bge-small-en-v1.5")
        self.assertEqual(retrieval["index_path"], "index/faiss.index")
        self.assertEqual(retrieval["metadata_path"], "index/chunk_metadata.jsonl")
        self.assertEqual(retrieval["manifest_path"], "index/index_meta.json")

    def test_iter_chunks_real_sample_and_validation(self) -> None:
        root = bfi.resolve_repo_root()
        chunks_path = root / "data" / "chunks.jsonl"
        sample = bfi.iter_chunks(chunks_path, limit=50)
        self.assertEqual(len(sample), 50)
        for row in sample:
            self.assertTrue(all(k in row for k in bfi.REQUIRED_CHUNK_KEYS))

        with tempfile.TemporaryDirectory() as tmp:
            bad_dup = Path(tmp) / "dup.jsonl"
            rec = {
                "chunk_id": "DOC_p0_c0",
                "text": "Sample revenue text",
                "company": "Acme",
                "doc_name": "ACME_2022_10K",
                "fiscal_year": 2022,
                "page_number": 0,
            }
            bad_dup.write_text(
                json.dumps(rec) + "\n" + json.dumps(rec) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Duplicate chunk_id"):
                bfi.iter_chunks(bad_dup)

            bad_empty = Path(tmp) / "empty.jsonl"
            rec_empty = dict(rec, text="   ")
            bad_empty.write_text(json.dumps(rec_empty) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Empty chunk text"):
                bfi.iter_chunks(bad_empty)

    def test_no_eval_set_leakage(self) -> None:
        src_text = Path(bfi.__file__).read_text(encoding="utf-8").lower()
        self.assertNotIn("eval_set", src_text)
        self.assertNotIn("evidence", src_text)

    def test_build_load_verify_end_to_end_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "data").mkdir()

            cfg = {
                "documents": {"chunks_path": "data/chunks.jsonl"},
                "retrieval": {
                    "embedding_model": "BAAI/bge-small-en-v1.5",
                    "vector_index": "FAISS",
                    "similarity": "cosine",
                    "index_path": "index/faiss.index",
                    "metadata_path": "index/chunk_metadata.jsonl",
                    "manifest_path": "index/index_meta.json",
                    "top_k": 5,
                },
            }
            (root / "configs" / "experiment.json").write_text(
                json.dumps(cfg), encoding="utf-8"
            )

            sample_chunks = [
                {
                    "chunk_id": f"CORP_2022_10K_p{i}_c0",
                    "text": f"Consolidated net sales and gross margin for period {i} were ${100 + i} million.",
                    "company": "Corp" if i % 2 == 0 else "Beta",
                    "doc_name": "CORP_2022_10K" if i % 2 == 0 else "BETA_2023_10K",
                    "fiscal_year": 2022 if i % 2 == 0 else 2023,
                    "page_number": i,
                }
                for i in range(12)
            ]
            chunks_file = root / "data" / "chunks.jsonl"
            chunks_file.write_text(
                "\n".join(json.dumps(c) for c in sample_chunks) + "\n",
                encoding="utf-8",
            )

            mocks = _make_mock_ml_modules(dim=8)
            with patch.dict(sys.modules, mocks):
                manifest = bfi.build_index(repo_root=root, batch_size=4, device="cpu")
                self.assertEqual(manifest["num_chunks"], 12)
                self.assertEqual(manifest["dimension"], 8)
                self.assertEqual(manifest["index_type"], "IndexFlatIP")
                self.assertFalse(manifest["is_subset_build"])
                self.assertEqual(manifest["passage_prefix"], "")

                index, metadata, loaded_manifest = bfi.load_shared_index(repo_root=root)
                self.assertEqual(index.ntotal, 12)
                self.assertEqual(len(metadata), 12)
                self.assertNotIn("text", metadata[0])
                self.assertEqual(loaded_manifest["chunks_sha256"], manifest["chunks_sha256"])

                summary = bfi.verify_index(repo_root=root, device="cpu")
                self.assertEqual(summary["ntotal"], 12)
                self.assertGreater(summary["min_self_score"], 0.999)

                # Mutating chunks.jsonl must trigger SHA-256 mismatch failure
                chunks_file.write_text(
                    chunks_file.read_text(encoding="utf-8")
                    + json.dumps(
                        dict(sample_chunks[0], chunk_id="CORP_2022_10K_p99_c0")
                    )
                    + "\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(RuntimeError, "SHA-256 changed"):
                    bfi.load_shared_index(repo_root=root, verify_sha256=True)


if __name__ == "__main__":
    unittest.main()
