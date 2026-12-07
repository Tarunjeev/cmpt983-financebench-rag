# FinanceBench failure analysis

Issue #11 labels all answers that the finalized #10 scores marked incorrect for B and C2. A retriever failure has no FinanceBench reference page among the pages represented by the top five chunks. A generator failure has at least one reference page among those pages and an incorrect answer. The labels use exact pairs of filing ID and zero-based PDF page number. Abstentions are counted separately.

| Evaluation set | System | Correct | Incorrect | Abstained | Retriever failures | Generator failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Core 80 | B | 18 | 14 | 48 | 10 | 4 |
| Core 80 | C2 | 30 | 13 | 37 | 7 | 6 |
| Full 150 | B | 45 | 18 | 87 | 12 | 6 |
| Full 150 | C2 | 65 | 18 | 67 | 11 | 7 |

On the full evaluation set, 23 of 36 incorrect answers came from runs with no reference page in the top five. C2 gave 20 more correct answers than B overall and abstained on 20 fewer questions.

## Examples

- **B, Corning days payable outstanding (`financebench_id_10130`).** FinanceBench points to pages 69 and 71 of the 2020 10-K. B retrieved neither and returned 50.00 days against the 63.86 reference. Two of the five excerpts came from the 2022 filing and one came from the 2021 filing.
- **B and C2, Best Buy store count (`financebench_id_00460`).** Both retrieved the reference page and the excerpt containing 982 and 969 total stores. Both answered with 930 and 907 from the domestic Best Buy row. This is a wrong-table-row error.
- **B, Lockheed Martin revenue CAGR (`financebench_id_03718`).** B retrieved the reference page and used the correct sales figures. Taking the square root of 65,984 divided by 65,398 gives a growth rate of about 0.447%. Rounding directly to one decimal place gives 0.4%. The answer gave 0.5% after first approximating the result to 0.45%.
- **C2, Netflix EBITDA margin (`financebench_id_04458`).** C2 retrieved reference page 41 and missed reference page 39. Another retrieved page still supplied revenue and operating income. The answer added streaming and DVD content amortization to the depreciation and amortization used for the reference calculation, yielding 56.9% against 5.4%. The row records partial coverage and a generator failure under the page-hit rule.
- **C2, American Water Works cash dividends (`financebench_id_05718`).** C2 retrieved a chunk from reference page 85, but the dividends-paid row is in a different chunk from that page. The model used the $327 million declared-dividends figure from the statement of shareholders’ equity. The page-hit rule labels the case a generator failure. At the excerpt level, the missing cash-flow row limits what the model could use.

A page hit can come from a chunk that does not include the decisive row. Use the page-based labels to reproduce the issue’s counts and the examples to interpret the underlying failure.

## Paired comparison with System A

Each column counts the same questions across the two systems. “Incorrect” means an attempted answer judged wrong. The summary JSON also includes all pairings involving abstentions.

| Evaluation set | RAG system | A incorrect, RAG correct | Both correct | A correct, RAG incorrect | Both incorrect |
| --- | --- | ---: | ---: | ---: | ---: |
| Core 80 | B | 4 | 5 | 2 | 3 |
| Core 80 | C1 | 6 | 8 | 2 | 1 |
| Core 80 | C2 | 8 | 6 | 1 | 2 |
| Full 150 | B | 8 | 11 | 3 | 4 |
| Full 150 | C1 | 10 | 17 | 2 | 4 |
| Full 150 | C2 | 13 | 15 | 2 | 5 |

## Reproduce

From the repository root, run `python3 -m src.analyze_failures` after finalizing issue #10. The command reads the scored outcomes, saved retrieval IDs, and chunk corpus. It writes `results/failure_analysis/labels.jsonl` and `results/failure_analysis/summary.json` without API calls.
