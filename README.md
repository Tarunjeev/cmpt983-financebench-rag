# cmpt983-financebench-rag

Financial document question answering using standard and enhanced Retrieval-Augmented Generation (RAG) on FinanceBench (`PatronusAI/financebench`).

All shared paths, models, and experimental controls live in [`configs/experiment.json`](configs/experiment.json), [`docs/experiment_contract.md`](docs/experiment_contract.md), and [`prompts/shared_prompt.md`](prompts/shared_prompt.md).

## Local Environment Setup (`.venv`)

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install faiss-cpu sentence-transformers tqdm numpy transformers
```

Run all unit tests locally:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Pipeline & How to Run

| Stage (Issue) | Owner | How to Run | Recommended Environment | Output Artifact(s) |
|---|---|---|---|---|
| **Contract & Config (#2)** | Tarun | Reference `configs/experiment.json` & `prompts/shared_prompt.md` | Repo | `configs/experiment.json`, `docs/experiment_contract.md` |
| **Eval Set (#3)** | Tarun | `notebooks/prepare_evaluation_set.ipynb` | Colab / Local | `data/eval_set.jsonl` (150 rows: `core80` + `extended`) |
| **PDF Extraction & Chunking (#4)** | Tarun | `notebooks/extract_and_chunk_pdfs.ipynb` | Colab | `data/chunks.jsonl` (29,752 chunks, 84 PDFs) |
| **Shared FAISS Index (#5)** | Kevin | Already committed in `index/` (re-run `notebooks/build_faiss_index.ipynb` or `.venv/bin/python src/build_faiss_index.py --verify` only if `data/chunks.jsonl` changes) | Colab GPU (~4.5 min) | `index/faiss.index`, `index/chunk_metadata.jsonl`, `index/index_meta.json` |
| **System B + `B_wrongctx` (#6)** | Kevin | `.venv/bin/python -m src.retrieve_b --verify` (or `notebooks/run_system_b.ipynb`) | Local CPU (~10 s) or Colab | `results/retrieval_B.jsonl`, `results/retrieval_B_wrongctx.jsonl` |
| **System C1/C2 + `C1_oracle` (#7)** | Kevin | `.venv/bin/python -m src.retrieve_c --stage all --verify` (or `notebooks/run_system_c.ipynb`) | Colab GPU (~30 s) or Local CPU (~3–6 min) | `results/retrieval_C1.jsonl`, `results/retrieval_C2.jsonl`, `results/retrieval_C1_oracle.jsonl` |
| **System A Baseline (#8)** | Tarun | `notebooks/no_rag_baseline.ipynb` | Colab + Groq API | `results/answers_A.jsonl` (150 answers) |
| **RAG Answer Generation (#9)** | Sabah | Uses `configs/experiment.json`, `prompts/shared_prompt.md`, and `results/retrieval_*.jsonl` | Colab + Groq API | `results/answers_{B,C1,C2,B_wrongctx}.jsonl` |
| **Scoring & Failure Analysis (#10–#11)** | Sabah | Evaluates `results/retrieval_*.jsonl` & `results/answers_*.jsonl` against `data/eval_set.jsonl` | Colab / Local | Recall@5, Precision@5, accuracy, failure taxonomy |
