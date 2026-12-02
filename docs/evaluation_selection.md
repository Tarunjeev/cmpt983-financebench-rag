
# FinanceBench Evaluation Set — Selection Methodology

## 1. Purpose

This document describes how we selected the evaluation questions for our CMPT 983 project, "Improving Financial Document Question Answering Through Retrieval-Augmented Generation (RAG)."

Our goal is to create a representative and reproducible evaluation set for comparing four experimental configurations:

- System A: No-RAG LLM baseline
- System B: Standard Vector RAG
- System C1: RAG with metadata filtering
- System C2: RAG with metadata filtering and cross-encoder reranking

All configurations will use the same evaluation questions.

## 2. Dataset

We use the publicly available FinanceBench dataset (PatronusAI/financebench), containing 150 annotated financial questions and associated SEC financial filings.

The dataset includes questions, reference answers, company names, document identifiers, reporting periods, and supporting evidence.

## 3. Sample Size

We selected 80 questions from the 150 publicly available questions.

This sample size is consistent with our original project proposal, which specified 60–80 questions to manage free-tier LLM API usage and computational requirements.

## 4. Selection Criteria

We used the following criteria:

1. Question-type coverage: Include all three original FinanceBench question categories.
2. Company diversity: Include questions covering different companies.
3. Reporting-period diversity: Include questions from different fiscal years.
4. Reasoning diversity: Include both factual lookup and numerical reasoning questions.
5. Document availability: Verify that source PDFs are available.
6. Reproducibility: Use a fixed random seed and record selected question IDs.

Questions were not selected based on the performance of any RAG system.

## 5. Sampling Procedure

We used stratified random sampling based on FinanceBench's original `question_type` column.

A fixed random seed of 42 was used.

| Original FinanceBench category | Selected questions |
|---|---:|
| Domain-relevant | 27 |
| Metrics-generated | 27 |
| Novel-generated | 26 |
| **Total** | **80** |

Within each category, questions were randomly sampled without replacement using Pandas.

The selected questions were then shuffled using the same random seed.

Company, fiscal-year and reasoning diversity were assessed after sampling rather than enforced as separate sampling quotas.

## 6. Dataset Coverage

The final selection contains:

| Characteristic | Result |
|---|---:|
| Selected questions | 80 |
| Unique companies | 31 |
| Unique reporting years | 10 |
| Unique financial documents | 58 |
| Duplicate question IDs | 0 |
| Missing required values | 0 |

### Representativeness of the Core 80 Questions

The original 80 questions were selected using stratified random
sampling (seed 42), preserving coverage across FinanceBench's
three original question types.

| Characteristic | Core 80 | Full FinanceBench | Coverage |
|---|---:|---:|---:|
| Questions | 80 | 150 | 53.3% |
| Unique companies | 31 | 32 | 96.9% |
| Unique source documents | 58 | 84 | 69.0% |

The selected questions cover the following filing types:

| Filing type | Questions |
|---|---:|
| 10-K | 60 |
| Earnings releases | 9 |
| 10-Q | 8 |
| 8-K | 3 |
| **Total** | **80** |

We stratified using FinanceBench's original `question_type` rather
than our lookup/numerical categories because `question_reasoning`
is missing for all 50 original novel-generated questions.

This preserves the original dataset's question-type diversity
without manually classifying all 150 questions before sampling.

## 7. Research Evaluation Categories

In addition to the original FinanceBench `question_type` categories, we introduced two research-specific classifications:

- **Lookup:** Questions answered by extracting or interpreting reported information without performing new arithmetic.
- **Numerical:** Questions requiring arithmetic, ratios, percentages, or other numerical calculations.

Direct extraction of a reported financial figure is classified as lookup if no new calculation is required.

The finalized classification for the original 80 questions is:

| Evaluation category | Questions |
|---|---:|
| Numerical | 43 |
| Lookup | 37 |
| **Total** | **80** |

Classifications were derived from FinanceBench's `question_reasoning` annotations and manual review of missing or ambiguous labels.

The following cases received additional review:

- `financebench_id_00206` (JPMorgan): Lookup, because the answer requires conceptual interpretation rather than calculation.
- `financebench_id_00720` (American Express): Lookup, because the answer requires conceptual interpretation rather than calculation.
- `financebench_id_01930` (Amcor): Numerical, retained following evidence review of the financial growth adjustments.

These classifications are finalized for the original 80-question evaluation subset.


## 8. Source Document Availability

The 80 selected questions reference 58 unique financial documents.

All 58 document filenames were matched against the official FinanceBench GitHub PDF collection.

- Required documents: 58
- Matched PDF filenames: 58
- Missing PDF filenames: 0

The initial automated test of original source URLs successfully identified 42 PDFs. The remaining 16 original links returned access restrictions, HTML responses, or connection errors.

The official FinanceBench PDF collection provides matching filenames for all 58 required reports.

## 9. Evaluation Data Format

The evaluation file is stored as:

`data/eval_set.jsonl`

The file contains all **150** public FinanceBench questions (`80` in `core80` followed by `70` in `extended`). Each JSONL record includes:

- `question_id`
- `question`
- `company`
- `doc_name`
- `doc_period`
- `question_type`
- `question_category`
- `question_reasoning`
- `answer`
- `evidence`
- `eval_subset` (`core80` or `extended`)

Supporting evidence is stored as a list of deduplicated `{doc_name, page_number}` objects using zero-based page indexing.

## 10. Data Leakage Prevention

In accordance with `docs/experiment_contract.md` and `configs/experiment.json`, retrieval and generation code must receive only:

- `question_id`
- `question`

All remaining fields (`company`, `doc_name`, `doc_period`, `question_type`, `question_category`, `question_reasoning`, `eval_subset`, `answer`, and `evidence`) are strictly evaluation-only and must never be supplied to the main retrieval or generation systems (A, B, C1, C2).

## 11. Reproducibility and Full-Set Coverage

The `core80` selection uses a fixed random seed of 42 and a documented proportional allocation (`27 / 27 / 26`) across the original FinanceBench categories.

All 80 `core80` question IDs are preserved unchanged in `data/eval_set.jsonl`, together with the remaining 70 FinanceBench questions tagged `"eval_subset": "extended"` (150 total). Systems can be evaluated and reported on `core80` alone and on the complete 150-question set using the same file.

## 12. Related Issues

- Issue #2: Define the shared experiment contract
- Issue #3: Freeze the stratified evaluation set
- Issue #4: Extract text and write metadata chunks
