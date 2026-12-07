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
| **Scoring (#10)** | Sabah | `python -m src.score_results` | Local / Colab | `results/scoring/summary.json`, `results/scoring/per_question.jsonl` |
| **Failure Analysis (#11)** | Sabah | `python -m src.analyze_failures` | Local / Colab | `results/failure_analysis/` and [failure analysis](docs/failure_analysis.md) |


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


## Score retrieval and answers (#10)

Run `python3 -m src.score_results` from the repository root after answer
generation. Scoring runs offline. It reports the core 80 and full 150 separately,
with answer scores for A, B, C1, C2, and both diagnostics (
`B_wrongctx` and `C1_oracle`). The full set contains 76 lookup and 74 numerical
questions. System A has no retrieval scores because it retrieves no pages.

- `summary.json` reports mean page Recall@5 and Precision@5, plus overall,
  lookup, and numerical answer metrics where applicable. Page metrics use
  distinct zero-based document/page pairs from the five highest-ranked chunks.
  Recall divides the number of matched pages by the number of reference pages.
  Precision divides by the number of distinct retrieved pages, which can be less than five.
- `per_question.jsonl` records each question's scores and answer outcome.
  Filter for `"outcome": "review"` to find the comparisons that need adjudication.

The automatic pass recognizes explicit abstentions and direct factual matches.
It compares standalone quantities and a uniquely emphasized quantity in an
explanation at ±1% relative tolerance when the units are compatible. This
includes numeric lookup answers. For reference zero, a numeric
match must equal zero. Explanatory, multipart, or ambiguous answers go to
review. The denominator includes all questions in each group. A confident
error means an answer given as incorrect rather than an abstention.
While reviews are pending, the summary shows possible accuracy and confident
error rate bounds. A single rate appears once every answer in the group has a
verdict.

After two teammates agree on a verdict, add it to a decisions JSONL file and
rerun `python3 -m src.score_results --decisions path/to/decisions.jsonl`.
Each line identifies the system, question, agreed outcome, and both reviewers:

```json
{"system":"B","question_id":"<question ID>","outcome":"incorrect","reviewers":["Reviewer one","Reviewer two"]}
```

The example illustrates the file format. Enter a verdict after both reviewers
have checked the answer. The accepted outcomes are `correct`, `incorrect`, and
`abstained`.
