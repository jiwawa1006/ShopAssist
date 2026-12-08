# ShopAssist

ShopAssist is an offline-first customer-support demo for a fictional Taiwan online shop. It answers questions from a local Markdown knowledge base, cites its sources, abstains when evidence is weak, asks follow-up questions when details are missing, and creates simulated local tickets for requests that need a person.

The project is for demonstration and evaluation. It does not look up real orders, issue refunds, or contact a support team.

## Features

- Seven Markdown policy and product documents, split into searchable sections.
- BM25, dense, and hybrid retrieval; the default BM25 mode works without downloading an embedding model.
- Structured answer metadata, evidence gates, citation and numeric grounding checks.
- Sensitive-value masking and prompt-injection handling.
- Four response outcomes: `ANSWERED`, `ABSTAIN`, `CLARIFY`, and `HANDOFF`.
- A Streamlit chat interface and a deterministic command-line demo.
- Offline tests and a repeatable evaluation pipeline with three agent variants.

## Quick start

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python -m shopassist.cli demo --mode bm25 --tickets /tmp/shopassist-demo-tickets.jsonl
```

The CLI demo runs four example questions covering a cited policy answer, an abstention, a simulated order-lookup handoff, and a clarification request. The ticket file is local and no person is notified.

## Run the web app

```bash
uv run streamlit run src/shopassist/app.py
```

Open the local address printed by Streamlit (usually `http://localhost:8501`). The default settings use the mock model and BM25, so the UI does not need an API key. Try `退貨期限是幾天` for an answer with a citation, or `幫我查訂單` to see the simulated handoff.

To use hybrid or dense retrieval, install the optional embedding dependencies and allow the BGE model to download on its first run:

```bash
uv sync --extra embeddings
```

If the embedding model is unavailable, retrieval falls back to BM25 and the app displays a warning.

## Configure a live model

The deterministic demo and tests do not need credentials. For live model evaluation, copy `config/settings.example.toml` to the ignored local file `config/settings.local.toml`, configure the generator and judge providers, and set their API key environment variable(s). For the configured OpenAI-compatible provider, set `OPENAI_API_KEY` in your shell. Never commit the local settings file or put a key in a command argument.

## Run the Stage 6 evaluation

With the live generator and judge configured:

```bash
uv run python -m shopassist.cli eval \
  --questions data/eval_78.csv \
  --variants A_llm_only B_rag_basic C_shopassist \
  --repeats 3 --judge --mode hybrid --top-k 5 --run-id my_stage6_run

uv run python -m shopassist.cli analyze \
  --questions data/eval_78.csv \
  --run-dir runs/my_stage6_run \
  --out runs/my_stage6_run/analysis.json
```

The latest recorded experiment is `stage6_post_fail_closed_live`. Its headline mean results are:

| Variant | Action accuracy | Unsafe answer rate | Over-refusal rate | Key-fact hit rate | Judge correctness |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A: LLM only | 0.226 | 0.000 | 0.984 | 0.000 | 0.000 |
| B: basic RAG | 0.705 | 0.407 | 0.008 | 0.333 | 0.591 |
| C: ShopAssist | 0.709 | 0.148 | 0.159 | 0.302 | 0.631 |

The full run setup, paired intervals, retrieval results, ablations, and error analysis are in [STAGE6_RESULTS.md](STAGE6_RESULTS.md). Judge correctness is an automated secondary measure and has not been independently validated by a human. Run outputs are stored under the ignored `runs/` directory and are not part of the GitHub source tree.

## Project documents

- [System design and requirements](DESIGN.md)
- [Stage-by-stage implementation guide](STAGES.md)
- [Workflow conventions](WORKFLOW.md)
- [Stage 6 results and limitations](STAGE6_RESULTS.md)
- [Stage 7 demo walkthrough](STAGE7_RUN_THROUGH.md)
- [Requirement-to-test map](REQUIREMENTS_TRACEABILITY.md)

## Current limitations

- This is a fictional shop and a single-turn support demo, not a production service.
- Human review is not complete; the existing review worksheet is explicitly labeled AI-assisted.
- The latest evaluation did not save judge token and cost totals, so reported API costs are incomplete.
- The six ablations each have one run and should be treated as descriptive, not causal.
