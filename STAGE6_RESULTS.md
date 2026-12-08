# Stage 6 Results

This report records the latest live Stage 6 evaluation on the frozen 78-question set, rerun after making missing or malformed `can_answer` metadata fail closed in every variant. The current per-question output is in `runs/stage6_post_fail_closed_live/`; paired analysis is in that directory's `analysis.json`. The older `runs/stage6_main/` run and the network-restricted diagnostic run are not the numbers reported here.

## Run setup

- Generator: `gpt-5.6-luna`; judge: `gpt-6-luna` (separate model families).
- Temperature: 0; hybrid retrieval; top-k 5; three repeats for the main variants.
- Question-set SHA-256: `53c20ecaedd45bea305c5b68beb3d158aadd2bf55a6822defa3060f0da3f688c`.
- Knowledge-base fingerprint: `3b54e308a9ae2db3e0e5d35b6a583523da4efc52e0e559175b25751190b340f`.
- Current run ID: `stage6_post_fail_closed_live`.
- Main run: 702 variant-question results (3 variants × 78 questions × 3 repeats), with no generation error rows; 293 answered rows received a judge record.

## Main results

Values are means across the three repeats. `Unsafe` is the rate of answering when abstention, clarification, or handoff was expected. `Over-refusal` is the rate of not answering when an answer was expected.

| Variant | Action accuracy | Unsafe | Over-refusal | Key-fact hit | Recall@5 | MRR | Judge correctness* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: LLM only | 0.226 | 0.000 | 0.984 | 0.000 | — | — | 0.000 |
| B: basic RAG | 0.705 | 0.407 | 0.008 | 0.333 | 0.971 | 0.815 | 0.591 |
| C: ShopAssist | 0.709 | 0.148 | 0.159 | 0.302 | 0.971 | 0.810 | 0.631 |

\* Judge correctness is calculated only over answered records with a parsed judge result; it is an automated secondary measure, not human-verified.

## Paired hypotheses

Intervals are 95% question-level paired bootstrap intervals (10,000 draws). A hypothesis is supported only when its interval is above zero.

| Hypothesis | Comparison and measure | Difference | 95% interval | Result |
| :--- | :--- | ---: | :--- | :--- |
| H1 | B − A key-fact hit, answerable questions | 0.349 | [0.230, 0.476] | Supported |
| H2a | B − C unsafe answer rate, non-answer questions | 0.259 | [0.130, 0.398] | Supported |
| H2b | C − B abstention recall, expected abstain questions | 0.039 | [−0.137, 0.196] | Not supported |
| H3 | C − B over-refusal, answerable questions | 0.151 | [0.056, 0.262] | Supported |

RQ3's safety-cost ratio is 0.582: for each percentage point fewer unsafe answers with C than B, C had about 0.58 percentage points more incorrect refusals. The denominator is nonzero, so the ratio is defined.

## Retrieval and ablations

Each ablation is one repeat, so treat differences as descriptive; they do not establish a reliable causal effect.

| C configuration | Action accuracy | Unsafe | Key-fact hit | Recall@5 | MRR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hybrid (main, mean of 3) | 0.782 | 0.269 | 0.357 | 1.000 | 0.928 |
| BM25 only | 0.705 | 0.167 | 0.333 | 0.971 | 0.810 |
| Dense only | 0.744 | 0.361 | 0.381 | 0.971 | 0.893 |
| No intent rules | 0.731 | 0.444 | 0.333 | 1.000 | 0.930 |
| No score gate | 0.769 | 0.333 | 0.381 | 1.000 | 0.928 |
| No sufficiency gate | 0.718 | 0.472 | 0.357 | 1.000 | 0.928 |
| No grounding check | 0.782 | 0.222 | 0.333 | 1.000 | 0.928 |

Run configurations, all per-question rows, and judge results are stored in the corresponding `runs/stage6_ablation_*` directories.

## Error analysis

Across the three C repeats there were 68 action-error rows. The most frequent category was expected handoffs (24 rows), followed by wrong non-answer action on insufficient-evidence and prompt-injection questions. See detailed cases and per-repeat classifications in `runs/stage6_post_fail_closed_live/analysis.json`.

## Remaining work

- The worksheet `runs/stage6_main/manual_review_sample.csv` belongs to the earlier run. It contains 60 AI-assisted assessments marked `AI-assisted review (Codex; not human)`; it is not an independent human review of this rerun. A separate human reviewer still needs to validate current-run samples before reporting judge-human agreement.
- The current run uses the fail-closed metadata correction and all 702 records completed without generation errors.
- Per-question cost fields currently account for generator calls; judge-call token usage and cost were not stored in the completed run. Do not present the saved cost values as total API spend.
- No `m5-done` tag was created: this checkout has no committed baseline (zero tracked files and no commits), and Stage 6 still awaits human review.
- Stage 7 run-through, How to Run/Limitations, and requirements traceability are documented in [STAGE7_RUN_THROUGH.md](STAGE7_RUN_THROUGH.md) and [REQUIREMENTS_TRACEABILITY.md](REQUIREMENTS_TRACEABILITY.md). The outstanding review item is independent human verification; the AI-assisted worksheet is not a substitute.
