"""Unit tests for System C metadata parser, C1, and C1_oracle (#7)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

from src.build_faiss_index import (
    load_metadata_sidecar,
    resolve_repo_root,
    sha256_file,
    write_metadata_sidecar,
)
from src.metadata_parser import (
    BASELINE_PARSER_REFINEMENTS,
    DEFAULT_PARSER_REFINEMENTS,
    build_company_alias_catalog,
    build_faiss_lookup,
    parse_company,
    parse_fiscal_years,
    select_candidate_faiss_ids,
)
from src.retrieval_utils import load_eval_questions, validate_retrieval_file
from src.retrieve_c import run_system_c


class TestMetadataParser(unittest.TestCase):
    """Tests for corpus-derived alias building, collision safety, and year parsing."""

    def test_real_corpus_alias_catalog(self) -> None:
        root = resolve_repo_root()
        metadata = load_metadata_sidecar(root / "index" / "chunk_metadata.jsonl")
        catalog = build_company_alias_catalog(
            metadata, chunks_path=root / "data" / "chunks.jsonl"
        )

        # Every one of the 32 corpus companies has at least its canonical name
        self.assertEqual(len(catalog.aliases_by_company), 32)
        for comp, aliases in catalog.aliases_by_company.items():
            self.assertGreaterEqual(len(aliases), 1, f"No aliases for {comp}")

        # No surviving alias maps to more than one company
        seen_keys: dict[str, str] = {}
        for entry in catalog.entries:
            key = entry.alias.casefold()
            if key in seen_keys:
                self.assertEqual(
                    seen_keys[key], entry.company, f"Cross-company collision for {key!r}"
                )
            seen_keys[key] = entry.company

        # Cover-page, ticker, and general-rule discoveries (corpus-derived)
        self.assertEqual(
            parse_company("What was Square's revenue in FY2020?", catalog)[0], "Block"
        )
        self.assertEqual(
            parse_company("What was Advanced Micro Devices gross margin in 2022?", catalog)[0],
            "AMD",
        )
        self.assertEqual(
            parse_company("Did JP Morgan increase deposits in 2022?", catalog)[0],
            "JPMorgan",
        )
        self.assertEqual(
            parse_company("Which of JPM's business segments had the lowest net revenue?", catalog)[0],
            "JPMorgan",
        )
        self.assertEqual(
            parse_company("What was J&J's net earnings in FY2022?", catalog)[0],
            "Johnson & Johnson",
        )
        self.assertEqual(
            parse_company("Are JnJ's FY2022 financials strong?", catalog)[0],
            "Johnson & Johnson",
        )
        self.assertEqual(
            parse_company("What was JNJ operating margin in FY2022?", catalog)[0],
            "Johnson & Johnson",
        )
        self.assertEqual(
            parse_company("What is AES operating income for FY2022?", catalog)[0],
            "AES Corporation",
        )
        self.assertEqual(
            parse_company("What was CVS net revenue in FY2022?", catalog)[0],
            "CVS Health",
        )
        self.assertEqual(
            parse_company("What were nike revenues in FY2023?", catalog)[0],
            "Nike",
        )

        # Case-sensitive short acronym/ticker guard: lowercase prose must NOT match
        self.assertIsNone(parse_company("Does the aes algorithm affect results?", catalog)[0])
        self.assertIsNone(parse_company("Check cvs formatting in the table.", catalog)[0])
        self.assertIsNone(parse_company("Check jpm and jnj lowercase prose.", catalog)[0])

        # Decoupled toggle: disabling Checkpoint 1 refinements cleanly removes tickers & XnY
        base_catalog = build_company_alias_catalog(
            metadata,
            chunks_path=root / "data" / "chunks.jsonl",
            refinements=BASELINE_PARSER_REFINEMENTS,
        )
        self.assertIsNone(parse_company("Which of JPM's segments grew?", base_catalog)[0])
        self.assertIsNone(parse_company("Are JnJ's financials strong?", base_catalog)[0])
        # Core corpus aliases still work with refinements disabled
        self.assertEqual(
            parse_company("What was Square's revenue in FY2020?", base_catalog)[0], "Block"
        )

    def test_collision_elimination_drops_ambiguous_aliases(self) -> None:
        metadata = [
            {"faiss_id": 0, "chunk_id": "A_0", "company": "APEX Alpha", "doc_name": "APEX_2022_10K", "fiscal_year": 2022},
            {"faiss_id": 1, "chunk_id": "B_0", "company": "APEX Beta", "doc_name": "APEX_2022_10K", "fiscal_year": 2022},
        ]
        catalog = build_company_alias_catalog(metadata, chunks_path=None)
        self.assertIn("apex", catalog.dropped_collisions)
        self.assertEqual(catalog.dropped_collisions["apex"], ["APEX Alpha", "APEX Beta"])
        # Ambiguous 'APEX' does not match either company
        self.assertIsNone(parse_company("What was APEX revenue in 2022?", catalog)[0])
        # Specific full names still match cleanly
        self.assertEqual(parse_company("What was APEX Alpha revenue?", catalog)[0], "APEX Alpha")
        self.assertEqual(parse_company("What was APEX Beta revenue?", catalog)[0], "APEX Beta")

    def test_parse_fiscal_years_single_multi_and_ranges(self) -> None:
        self.assertEqual(parse_fiscal_years("What was revenue in FY2022?"), [2022])
        self.assertEqual(parse_fiscal_years("Compare FY21 and FY'22 revenue."), [2021, 2022])
        self.assertEqual(parse_fiscal_years("3-year average from 2019-2021"), [2019, 2020, 2021])
        self.assertEqual(parse_fiscal_years("Growth from FY2020 to FY2022"), [2020, 2021, 2022])
        self.assertEqual(parse_fiscal_years("Metrics for FY19–FY21"), [2019, 2020, 2021])
        self.assertEqual(parse_fiscal_years("As of FY2023Q1, guidance rose."), [2023])
        self.assertEqual(parse_fiscal_years("Biggest drop in Q22023 YoY."), [2023])
        self.assertEqual(
            parse_fiscal_years("As of FY2023Q1 and Q22023", allow_attached_quarter=False), []
        )
        self.assertEqual(parse_fiscal_years("What products does the company sell?"), [])

    def test_three_tier_fallback_cascade(self) -> None:
        metadata = []
        fid = 0
        for comp, years in [("Alpha", [2020, 2022]), ("Beta", [2022])]:
            for yr in years:
                for j in range(6):
                    metadata.append(
                        {
                            "faiss_id": fid,
                            "chunk_id": f"{comp}_{yr}_{j}",
                            "company": comp,
                            "doc_name": f"{comp.upper()}_{yr}_10K",
                            "fiscal_year": yr,
                            "page_number": j,
                        }
                    )
                    fid += 1
        md_index = build_faiss_lookup(metadata)

        # Tier 1: union of parsed years where at least one matches (2021 absent, 2022 present)
        d1 = select_candidate_faiss_ids("Alpha", [2021, 2022], md_index, min_candidates=5)
        self.assertEqual(d1.tier, "company_and_year")
        self.assertEqual(d1.matched_years, [2022])
        self.assertEqual(d1.pool_size, 6)

        # Tier 1: union of two available years
        d1_multi = select_candidate_faiss_ids("Alpha", [2020, 2022], md_index, min_candidates=5)
        self.assertEqual(d1_multi.tier, "company_and_year")
        self.assertEqual(d1_multi.matched_years, [2020, 2022])
        self.assertEqual(d1_multi.pool_size, 12)

        # Tier 2: parsed year not in corpus -> company_only
        d2 = select_candidate_faiss_ids("Alpha", [2019], md_index, min_candidates=5)
        self.assertEqual(d2.tier, "company_only")
        self.assertEqual(d2.pool_size, 12)

        # Tier 2: no year parsed -> company_only
        d2_noyear = select_candidate_faiss_ids("Beta", [], md_index, min_candidates=5)
        self.assertEqual(d2_noyear.tier, "company_only")
        self.assertEqual(d2_noyear.pool_size, 6)

        # Tier 3: unknown company -> unfiltered
        d3 = select_candidate_faiss_ids(None, [2022], md_index, min_candidates=5)
        self.assertEqual(d3.tier, "unfiltered")
        self.assertIsNone(d3.allowed_faiss_ids)
        self.assertEqual(d3.pool_size, 18)


class TestRetrieveSystemCStage1(unittest.TestCase):
    """End-to-end Stage 1 tests using real FAISS IndexFlatIP (SentenceTransformer mocked)."""

    def test_load_eval_questions_doc_period_leakage_guard(self) -> None:
        root = resolve_repo_root()
        strict_rows = load_eval_questions(root)
        self.assertEqual(len(strict_rows), 150)
        for row in strict_rows:
            self.assertEqual(set(row.keys()), {"question_id", "question"})

        oracle_rows = load_eval_questions(root, include_company=True, include_doc_period=True)
        self.assertEqual(len(oracle_rows), 150)
        for row in oracle_rows:
            self.assertEqual(
                set(row.keys()), {"question_id", "question", "company", "doc_period"}
            )
            self.assertIsInstance(row["doc_period"], int)

    def test_stage1_c1_and_oracle_real_faiss(self) -> None:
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
                    "c2_candidate_count": 20,
                },
                "output_paths": {"retrieval": "results/retrieval_{system}.jsonl"},
            }
            (root / "configs" / "experiment.json").write_text(
                json.dumps(cfg), encoding="utf-8"
            )

            # Build 20 chunks: Alpha (2020: 5 chunks, 2022: 5 chunks), Beta (2022: 10 chunks)
            # Beta vectors intentionally score higher globally than Alpha so we verify filtering!
            chunks = []
            vectors = []
            specs = [("Alpha", 2020, 5, 0.4), ("Alpha", 2022, 5, 0.5), ("Beta", 2022, 10, 0.99)]
            for comp, yr, count, sim_x in specs:
                for j in range(count):
                    cid = f"{comp.upper()}_{yr}_10K_p{j}_c0"
                    text = (
                        f"Commission File Number 001-12345\n{comp.upper()} HOLDINGS, INC.\n"
                        f"(Exact name of registrant as specified in its charter)\n"
                        if j == 0
                        else f"{comp} {yr} financial table row {j}"
                    )
                    chunks.append(
                        {
                            "chunk_id": cid,
                            "text": text,
                            "company": comp,
                            "doc_name": f"{comp.upper()}_{yr}_10K",
                            "fiscal_year": yr,
                            "page_number": j,
                        }
                    )
                    vec = np.array([sim_x, 1.0 - 0.05 * j, 0.1, 0.0], dtype=np.float32)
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
                    "question_id": "q1_tier1",
                    "question": "What was Alpha revenue in FY2020?",
                    "company": "Alpha",
                    "doc_period": 2020,
                    "answer": "$10M",
                },
                {
                    "question_id": "q2_tier2_noyear",
                    "question": "Describe Alpha operating segments.",
                    "company": "Alpha",
                    "doc_period": 2022,
                    "answer": "Segments A & B",
                },
                {
                    "question_id": "q3_tier3_unparsed",
                    "question": "What was the total revenue?",
                    "company": "Alpha",
                    "doc_period": 2020,
                    "answer": "$10M",
                },
            ]
            (root / "data" / "eval_set.jsonl").write_text(
                "\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8"
            )

            class _FakeST:
                def __init__(self, model_name: str, device: str = "cpu"):
                    self.model_name = model_name

                def encode(self, texts, **kwargs):
                    arr = np.tile(np.array([[1.0, 0.2, 0.0, 0.0]], dtype=np.float32), (len(texts), 1))
                    faiss.normalize_L2(arr)
                    return arr

            with patch("sentence_transformers.SentenceTransformer", _FakeST):
                summaries = run_system_c(
                    repo_root=root,
                    include_c1=True,
                    include_c2=False,
                    include_oracle=True,
                    batch_size=3,
                    device="cpu",
                    verify=True,
                    print_diagnostics=False,
                )

            with (root / "results" / "retrieval_C1.jsonl").open(encoding="utf-8") as f:
                c1_rows = {r["question_id"]: r for r in map(json.loads, f)}
            with (root / "results" / "retrieval_C1_oracle.jsonl").open(encoding="utf-8") as f:
                oracle_rows = {r["question_id"]: r for r in map(json.loads, f)}

            # q1_tier1: C1 filters strictly to Alpha 2020 (even though Beta vectors score higher!)
            self.assertTrue(
                all(c["chunk_id"].startswith("ALPHA_2020_") for c in c1_rows["q1_tier1"]["top_chunks"])
            )
            # q2_tier2_noyear: C1 falls back to Alpha (2020+2022), never pulling Beta
            self.assertTrue(
                all(c["chunk_id"].startswith("ALPHA_") for c in c1_rows["q2_tier2_noyear"]["top_chunks"])
            )
            # q3_tier3_unparsed: C1 falls back to unfiltered (pulls Beta), while C1_oracle stays Alpha 2020
            self.assertTrue(
                all(c["chunk_id"].startswith("BETA_") for c in c1_rows["q3_tier3_unparsed"]["top_chunks"])
            )
            self.assertTrue(
                all(
                    c["chunk_id"].startswith("ALPHA_2020_")
                    for c in oracle_rows["q3_tier3_unparsed"]["top_chunks"]
                )
            )
            self.assertEqual(summaries["C1"]["num_rows"], 3)
            self.assertEqual(summaries["C1_oracle"]["num_rows"], 3)

    def test_stage2_c2_reranking_and_small_pool_real_faiss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "data").mkdir()
            (root / "index").mkdir()
            (root / "results").mkdir()

            cfg = {
                "evaluation": {"dataset_path": "data/eval_set.jsonl"},
                "documents": {"chunks_path": "data/chunks.jsonl"},
                "retrieval": {
                    "embedding_model": "BAAI/bge-small-en-v1.5",
                    "query_prefix": "Represent this sentence for searching relevant passages: ",
                    "vector_index": "FAISS",
                    "similarity": "cosine",
                    "index_path": "index/faiss.index",
                    "metadata_path": "index/chunk_metadata.jsonl",
                    "manifest_path": "index/index_meta.json",
                    "top_k": 5,
                    "c2_candidate_count": 20,
                },
                "reranking": {"model": "BAAI/bge-reranker-base"},
                "output_paths": {"retrieval": "results/retrieval_{system}.jsonl"},
            }
            (root / "configs" / "experiment.json").write_text(
                json.dumps(cfg), encoding="utf-8"
            )

            # Alpha 2022 has only 7 chunks (< c2_candidate_count=20) to verify min(20, len) parity!
            # Chunk p6 has lowest dense similarity but contains TARGET_GOLD so reranker promotes it to #1.
            chunks = []
            vectors = []
            for j in range(7):
                cid = f"ALPHA_2022_10K_p{j}_c0"
                text = (
                    "TARGET_GOLD exact revenue answer $42B"
                    if j == 6
                    else f"Alpha 2022 boilerplate paragraph {j}"
                )
                chunks.append(
                    {
                        "chunk_id": cid,
                        "text": text,
                        "company": "Alpha",
                        "doc_name": "ALPHA_2022_10K",
                        "fiscal_year": 2022,
                        "page_number": j,
                    }
                )
                vec = np.array([1.0 - 0.1 * j, 0.2 + 0.1 * j, 0.0, 0.0], dtype=np.float32)
                vectors.append(vec)
            # Also add Beta 2022 chunks with higher dense vectors to confirm C2 stays filtered to Alpha
            for j in range(5):
                chunks.append(
                    {
                        "chunk_id": f"BETA_2022_10K_p{j}_c0",
                        "text": "TARGET_GOLD wrong company trap",
                        "company": "Beta",
                        "doc_name": "BETA_2022_10K",
                        "fiscal_year": 2022,
                        "page_number": j,
                    }
                )
                vectors.append(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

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
                    "question_id": "q_c2",
                    "question": "What was Alpha revenue in FY2022?",
                    "company": "Alpha",
                    "doc_period": 2022,
                    "answer": "$42B",
                }
            ]
            (root / "data" / "eval_set.jsonl").write_text(
                "\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8"
            )

            class _FakeST:
                def __init__(self, model_name: str, device: str = "cpu"):
                    self.model_name = model_name

                def encode(self, texts, **kwargs):
                    arr = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1))
                    faiss.normalize_L2(arr)
                    return arr

            seen_pairs: list[tuple[str, str]] = []

            class _FakeCrossEncoder:
                def __init__(self, model_name: str, device: str = "cpu"):
                    self.model_name = model_name

                def predict(self, pairs, **kwargs):
                    seen_pairs.extend(pairs)
                    # Unbounded raw logits outside [-1, 1] promoting TARGET_GOLD to rank 1
                    return np.array(
                        [8.75 if "TARGET_GOLD" in chunk else -2.5 - 0.1 * idx for idx, (_, chunk) in enumerate(pairs)],
                        dtype=np.float32,
                    )

            with (
                patch("sentence_transformers.SentenceTransformer", _FakeST),
                patch("sentence_transformers.CrossEncoder", _FakeCrossEncoder),
            ):
                summaries = run_system_c(
                    repo_root=root,
                    include_c1=True,
                    include_c2=True,
                    include_oracle=False,
                    batch_size=2,
                    rerank_batch_size=4,
                    device="cpu",
                    verify=True,
                    print_diagnostics=False,
                    refinements=DEFAULT_PARSER_REFINEMENTS,
                )

            # Exactly min(20, 7) = 7 filtered Alpha chunks were passed to CrossEncoder
            self.assertEqual(len(seen_pairs), 7)

            with (root / "results" / "retrieval_C1.jsonl").open(encoding="utf-8") as f:
                c1_row = json.loads(f.readline())
            with (root / "results" / "retrieval_C2.jsonl").open(encoding="utf-8") as f:
                c2_row = json.loads(f.readline())

            # C1 dense top-1 is p0 (p6 didn't even make C1 top-5), whereas C2 promotes p6 to rank 1
            self.assertEqual(c1_row["top_chunks"][0]["chunk_id"], "ALPHA_2022_10K_p0_c0")
            self.assertEqual(c2_row["top_chunks"][0]["chunk_id"], "ALPHA_2022_10K_p6_c0")
            self.assertAlmostEqual(c2_row["top_chunks"][0]["score"], 8.75, places=5)
            self.assertTrue(
                all(c["chunk_id"].startswith("ALPHA_2022_") for c in c2_row["top_chunks"])
            )
            self.assertEqual(summaries["C2"]["num_rows"], 1)

    def test_validate_retrieval_file_unbounded_logits_and_nonfinite(self) -> None:
        metadata = [
            {"faiss_id": i, "chunk_id": f"C{i}", "company": "Alpha"} for i in range(5)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c2.jsonl"
            p.write_text(
                json.dumps(
                    {
                        "question_id": "q1",
                        "system": "C2",
                        "top_chunks": [
                            {"chunk_id": f"C{i}", "rank": i + 1, "score": 6.5 - 3.0 * i}
                            for i in range(5)
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            # Default cosine bounds reject logits > 1.01
            with self.assertRaisesRegex(AssertionError, "score out of bounds"):
                validate_retrieval_file(p, ["q1"], metadata, "C2", 5)

            # score_bounds=None accepts unbounded finite descending logits
            summary = validate_retrieval_file(
                p, ["q1"], metadata, "C2", 5, score_bounds=None
            )
            self.assertEqual(summary["top1_max"], 6.5)

            # Non-finite scores (NaN/inf) are still rejected even with score_bounds=None
            p.write_text(
                json.dumps(
                    {
                        "question_id": "q1",
                        "system": "C2",
                        "top_chunks": [
                            {"chunk_id": "C0", "rank": 1, "score": float("nan")},
                            *[{"chunk_id": f"C{i}", "rank": i + 1, "score": -float(i)} for i in range(1, 5)],
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "non-finite score"):
                validate_retrieval_file(p, ["q1"], metadata, "C2", 5, score_bounds=None)


if __name__ == "__main__":
    unittest.main()
