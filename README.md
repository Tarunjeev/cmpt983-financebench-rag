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
| **RAG Answer Generation (#9)** | Sabah | `python -m src.generate_answers` | Colab + Groq API | `results/answers_{B,C1,C2,B_wrongctx,C1_oracle}.jsonl` |
| **Scoring & Failure Analysis (#10–#11)** | Sabah | Evaluates `results/retrieval_*.jsonl` & `results/answers_*.jsonl` against `data/eval_set.jsonl` | Colab / Local | Recall@5, Precision@5, accuracy, failure taxonomy |


## Generate answers (#9)

Run from the repository root. Check the saved inputs and the existing
System A baseline without using the API:

```bash
python3 -m src.generate_answers --check
```

Install the Groq SDK in your Python environment with `python3 -m pip install groq`
and set `GROQ_API_KEY` in that environment. In Colab, load the key from Colab
Secrets into the environment before invoking the module.

```bash
python3 -m src.generate_answers --system B --sample 1
python3 -m src.generate_answers
python3 -m src.generate_answers --check
```

The sample prints model responses without writing answer files. The full run
uses the checked-in retrieval output for B, C1, C2, and the two diagnostics.
To generate only the oracle answers, run `python3 -m src.generate_answers --system C1_oracle`. It sends the unchanged question and five excerpts in retrieval rank
order. Pass `--system` to run an individual condition. The runner also supports
`--system A` without context and reuses the committed baseline when present.

The runner saves each successful answer in a per-system checkpoint under
`results/.answer-checkpoints/`. If Groq returns a rate-limit error or the run
is interrupted, wait until quota is available and rerun the same command.
The runner verifies that the prompt, settings, questions, and excerpts still
match the checkpoint, then starts at the first unanswered question.
`--check` reports checkpoint progress without using the API.

The final JSONL appears after all 150 answers for a system pass validation.
Keep the checkpoint directory between runs. It is ignored by Git and the
runner removes each completed checkpoint after publishing the final file.
Check that all five retrieval-based answer files exist before scoring.
