
# CMPT 983 — FinanceBench RAG Experiment Contract

## 1. Purpose

This document defines the shared data formats and experimental
settings for our FinanceBench RAG project.

All team members must follow these specifications to ensure fair
and reproducible comparisons.

We will evaluate four configurations:
- A: No-RAG LLM baseline
- B: Standard vector RAG
- C1: RAG with company/year metadata filtering
- C2: RAG with metadata filtering and cross-encoder reranking

## 2. Evaluation Dataset

File: `data/eval_set.jsonl`

Our study uses all 150 public FinanceBench questions,
evaluated in two stages:

- Stage 1 (core80): The existing frozen set of 80 questions,
  selected through stratified random sampling with seed 42.
- Stage 2 (extended): The remaining 70 FinanceBench questions.

The original 80 questions remain unchanged.
Results will be reported separately for the core 80 questions
and the complete 150-question evaluation set.
Each JSONL row must contain:

| Field | Description |
|---|---|
| question_id | Unique question identifier |
| question | Financial question text |
| company | Company associated with the question |
| answer | Gold reference answer |
| question_type | Original FinanceBench category: `domain-relevant`, `metrics-generated`, or `novel-generated` |
| question_category | Our classification: `lookup` or `numerical` |
| evidence | List of gold supporting document pages |
The original FinanceBench `question_type` values remain unchanged.
We derive `question_category` from `question_reasoning`, with manual
review for missing or ambiguous annotations. Lookup questions require
information extraction or interpretation without new arithmetic.
Numerical questions require calculations such as ratios, percentages,
or financial metrics.


Each evidence entry contains:
- `doc_name`: SEC document identifier
- `page_number`: Zero-indexed supporting PDF page number (first page = 0)

### Data Leakage Prevention

Retrieval and generation code must receive only the following fields
from each evaluation question:

- `question_id`
- `question`

The following fields are strictly evaluation-only and must never be
used to retrieve documents or generate answers:

- `company`
- `answer`
- `evidence`
- `doc_name`
- `doc_period`
- `question_type`
- `question_category`
- `question_reasoning`

FinanceBench's original `evidence_text`, `evidence_text_full_page`,
and `justification` fields must not be included in evaluation rows
or LLM prompts.

For Systems C1 and C2, company and fiscal-year metadata must be
extracted from the question text itself, never from the evaluation
dataset's gold metadata fields.

Gold answers and supporting pages may only be accessed by evaluation
code after predictions have been generated.

## 3. Document Chunks

File: `data/chunks.jsonl`

Each extracted document chunk must contain:

| Field | Description |
|---|---|
| chunk_id | Unique chunk identifier |
| text | Extracted financial document text |
| company | Company associated with the document |
| doc_name | Source SEC document identifier |
| fiscal_year | Fiscal year of the report |
| page_number | Zero-indexed PDF page number (first page = 0) |

PDF extraction will use PyMuPDF.

Document extraction and chunking use the following fixed settings:

- PDF extraction library: PyMuPDF
- Tokenizer: `BAAI/bge-small-en-v1.5`
- Maximum chunk size: 384 tokens
- Chunk overlap: 64 tokens
### Stage 1 — Core 80 Questions

- Source PDFs: 58
- Total chunks: 19,802
- Maximum chunk size: 384 tokens
- Chunk overlap: 64 tokens

### Stage 2 — Extended Evaluation

The document corpus has been expanded to include all additional
source PDFs required by the remaining 70 FinanceBench questions
(PR #14):

- Source PDFs: 84 (preserving the original 58 PDFs)
- Total chunks: 29,752
- Maximum chunk size: 384 tokens
- Chunk overlap: 64 tokens

New documents use the same extraction and chunking settings, and
all 168 unique gold evidence pages are represented.

Extracted chunk text preserves original PDF casing and number formatting via tokenizer character offsets.
All chunks retain their original document and page metadata.

The chunking process must preserve document and page metadata.

## 4. Retrieval Output

File: `results/retrieval_{system}.jsonl`

Applicable systems: B, C1, C2.

Each row contains:
- `question_id`
- `system`: B, C1, or C2
- `top_chunks`: Ranked list of the top five retrieved chunks

Each retrieved chunk entry contains:
- `chunk_id`
- `rank`
- `score`

Ranks start at 1, with the most relevant chunk first.
Scores are system-specific and should not be directly compared
between vector search and cross-encoder reranking.

All page numbers in evaluation evidence, document chunks, and
retrieval outputs use zero-based indexing. Page numbers must satisfy
0 <= page_number < total PDF page count.

## 5. Generated Answer Output

File: `results/answers_{system}.jsonl`

Applicable systems: A, B, C1, C2.

Each row contains:
- `question_id`
- `system`
- `answer`: Generated answer text
- `chunk_ids`: IDs of chunks provided to the LLM

For System A, `chunk_ids` must be an empty list.

For Systems B, C1, and C2, `chunk_ids` records the
retrieved context used to generate the answer.

## 6. Experimental Configurations

### System A — No RAG

Pass the question and standardized instruction prompt
directly to the generator LLM.

No financial document context is supplied.

### System B — Standard Vector RAG

Use dense embeddings stored in a shared FAISS index.

Retrieve the top 5 chunks using cosine similarity.

No company/year metadata filtering or reranking is applied.

### System C1 — Metadata Filtering

Use company and fiscal-year metadata extracted from the question
text to restrict document retrieval.

Company names and aliases must be identified using information
derived from the document corpus, never gold evaluation metadata.

If the fiscal year cannot be identified or does not match available
documents, use a documented fallback strategy.

Retrieve the top 5 chunks from the filtered candidates.

### System C2 — Metadata Filtering + Reranking

Apply the same metadata filtering as C1.

Retrieve up to 20 candidate chunks from the filtered pool (returning all available filtered chunks when a company/year pool has fewer than 20, e.g., Amcor FY2022 with 19 chunks).

Use the cross-encoder reranker to reorder candidates.

Pass the 5 highest-ranked chunks to the generator.

### Additional Diagnostic Experiments

The following experiments supplement the four main systems
(A, B, C1, C2). Their results are reported separately.

#### B_wrongctx — Wrong-Context Control

Use the same generator, prompt structure, and top-5 context
format as System B, but provide five excerpts from a
different company.

This diagnostic tests whether the model can produce correct
answers despite receiving irrelevant context, potentially
indicating reliance on memorized knowledge or guessing.

Kevin prepares the diagnostic retrieval results.
Sabah generates and evaluates the answers.

#### C1_oracle — Oracle Metadata Filtering

Use gold company and fiscal-year metadata to evaluate how
well metadata filtering performs without parsing errors.

Generate diagnostic answers with the same settings and shared prompt as C1.
The generator receives the question and the five retrieved excerpts in rank order.
Only the retrieval filter receives the gold company and fiscal year.

Gold metadata is permitted only for this diagnostic and
must never be used by the main A/B/C1/C2 systems.

Kevin implements this diagnostic as part of Issue #7.


## 7. Fixed Model Settings

| Setting | Value |
|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Reranker | `BAAI/bge-reranker-base` |
| Vector index | FAISS |
| Retrieval top-k | 5 |
| C2 candidate count | 20 |
| Generator provider | GroqCloud |
| Generator LLM | `openai/gpt-oss-120b` |
| Temperature | 0.0 |
| Reasoning effort | `low` |
| Maximum completion tokens | 800 |
| Include reasoning in output | False |
| Evaluation set | 150 FinanceBench questions (core80: 80 + extended: 70) |
| Prompt | Shared standardized prompt with optional retrieved context |

All four systems (A, B, C1, C2) must use the same generator
model and settings.

System A receives no retrieved context. Systems B, C1, and C2
use the same base instructions with an additional context block.

Temperature 0.0 does not guarantee identical outputs from
GPT-OSS 120B. Therefore, generated answers must be saved
for reproducibility.

The selected generator model, version, and prompt text
must be recorded before running the experiments.

## 8. Experimental Fairness Rules

1. All systems use the same generator LLM and fixed settings.
2. All four main systems use the same evaluation questions.
   The study covers 150 FinanceBench questions in two stages:
   core80 (80 questions) and extended (70 additional questions).
   The original core80 questions must remain unchanged.
   Results must be reported for both core80 and the complete
   150-question evaluation set.
3. Temperature remains 0.0 for all systems.
4. All systems use identical base instructions. System A receives
   no context; B, C1, and C2 receive an additional context block.
5. Gold answers and supporting evidence are evaluation-only.
6. Retrieval and generation receive only `question_id` and `question`
   from each evaluation row.
7. Company and fiscal-year filters must be derived from question text,
   never from gold evaluation metadata.
8. Only the retrieval strategy changes between B, C1, and C2.
9. All system outputs follow the shared JSONL schemas.
10. Do not change the evaluation questions after experiments begin.
11. Store all generated answers for reproducibility.

## 9. Evaluation Metrics

### Retrieval Quality

Retrieval performance is evaluated using the top 5 retrieved
chunks for each question.

A retrieved chunk is considered relevant when its `doc_name`
and zero-indexed `page_number` match a gold evidence page.

Page-level Recall@5:
- Convert the top 5 chunks into unique (doc_name, page_number) pairs.
- Recall@5 = Number of unique gold pages retrieved /
  Total number of unique gold evidence pages.
- If a question has multiple gold evidence pages, each page
  contributes equally to recall.

Page-level Precision@5:
- Convert the top 5 chunks into unique (doc_name, page_number) pairs.
- Precision@5 = Number of relevant unique retrieved pages /
  Total number of unique retrieved pages.

Report mean Recall@5 and Precision@5 across all questions.

Gold evidence is accessed only during evaluation, never retrieval.

### Answer Quality

Evaluate generated answers against the FinanceBench gold answers.

Report the following metrics:
- Overall answer accuracy
- Lookup question accuracy
- Numerical question accuracy
- Abstention rate ("I don't know")
- Confidently incorrect answer rate

For numerical answers:
- Convert values into comparable units before evaluation.
- Apply a ±1% relative tolerance where appropriate.
- Accept mathematically equivalent answers with different formatting.
- Check that percentages, currencies, and units are interpreted correctly.

For factual answers:
- Accept semantically equivalent answers that preserve the correct meaning.
- Do not require exact wording.

Ambiguous or borderline answers should be manually reviewed by
two team members, with disagreements resolved through discussion.

### Failure Analysis

Incorrect RAG answers are classified as:

- Retriever failure: Required supporting evidence was not retrieved.
- Generator failure: Relevant evidence was retrieved, but the
  generated answer was incorrect.
- Abstention: The model explicitly declined to answer.

Report correct, incorrect, and abstained answers separately.

For paired comparisons, report:
- System A incorrect / RAG correct
- Both systems correct
- System A correct / RAG incorrect
- Both systems incorrect

A context-support diagnostic may additionally check whether key
numerical values in generated answers appear in retrieved passages.

## 10. Team Responsibilities

### Tarunjeev Juneja
- Issue #2: Shared experiment contract
- Issue #3: Evaluation dataset
- Issue #4: PDF extraction and chunking
- Issue #8: System A — No-RAG baseline

### Kevin Gonzalez Castro
- Issue #5: FAISS vector index
- Issue #6: System B — Standard RAG
- Issue #7: Systems C1 and C2 — Metadata filtering and reranking

### Sabah Shaikh
- Issue #9: RAG answer generation
- Issue #10: Evaluation and scoring
- Issue #11: Failure analysis and classification

All team members must follow the shared experiment contract.
GitHub issue assignments are the source of truth for responsibilities.

All members must use the schemas and experiment settings
defined in this document.

## 11. Contract Status

Status: Accepted (PR #12 merged).

All dependent GitHub issues follow the schemas and settings frozen
in this document and in `configs/experiment.json`.

Related issue: #2
