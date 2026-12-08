# Stage 7: Run-through Demo

## What the demo does

ShopAssist is an offline-first customer-support demo for a fictional store. It answers policy questions from the local Markdown knowledge base, abstains when evidence is missing, asks for missing details, and creates local simulated tickets for cases needing a person. A ticket is never sent to a real support team.

The normal request path is:

1. The app receives a question and masks sensitive values before saving or passing it downstream.
2. In the `C_shopassist` variant, intent rules route sensitive, unsupported, clarification, and handoff requests before ordinary retrieval.
3. BM25 searches the local knowledge-base chunks. Hybrid/dense modes additionally use the BGE embedding model.
4. Evidence gates decide whether generation can proceed. The answer parser reads structured answer metadata, then the grounding check validates cited chunk IDs and numbers.
5. The UI shows the answer/status and cited sources. A handoff creates a JSONL ticket locally and states that no person was contacted.

## Clean-copy setup

From the project root:

```bash
uv sync
uv run pytest
uv run python -m shopassist.cli demo --mode bm25 --tickets /tmp/shopassist-demo-tickets.jsonl
```

The checked clean-copy walkthrough omitted `.venv`, `runs/`, local settings, and tickets, then installed the lockfile offline. It passed all 126 tests and all four CLI cases without an API key or embedding download. `config/settings.example.toml` is used when `config/settings.local.toml` is absent.

## CLI demo, four cases

| Question | Expected result | What to notice |
| :--- | :--- | :--- |
| `退貨期限是幾天` | `ANSWERED` | A short policy answer cites `returns_policy#s01`. |
| `退款幾天會到信用卡帳單` | `ABSTAIN` | The KB does not promise a bank posting date, so the demo refuses to guess. |
| `幫我查訂單` | `HANDOFF` | A local simulated `ORDER_LOOKUP` ticket is created; the reply says no human was notified. |
| `我買的耳機還能退嗎` | `CLARIFY` | The assistant asks for the received date, product type, and whether it was opened. |

All four cases passed in the clean copy. The example ticket was written to `/tmp/shopassist-stage7-clean-demo-tickets.jsonl` during verification, not to the project’s tracked files.

## Streamlit demo

Start the UI from the project root:

```bash
uv run streamlit run src/shopassist/app.py
```

The sidebar starts with `C_shopassist`, `mock`, and `bm25` so the page opens without API credentials or a model download. Type `退貨期限是幾天`; the observed UI response was `ANSWERED`, with source `returns_policy#s01`. Expand **參考資料與判斷細節** to inspect retrieved chunks and gate metadata. Try `幫我查訂單` to see the simulated ticket notice in the page.

The UI was opened from the isolated clean copy with no `settings.local.toml`; its question input and cited answer rendered successfully. To use hybrid or dense retrieval, select that option in the sidebar and allow the BGE model to download on the first run. Without the embedding files/network, the retriever falls back to BM25 and the UI displays a warning.

## Live model evaluation

The live Stage 6 evaluation is separate from the deterministic demo. The latest run, `stage6_post_fail_closed_live`, used the configured `gpt-5.6-luna` generator and `gpt-6-luna` judge after the fail-closed metadata fix. Its results are in [STAGE6_RESULTS.md](STAGE6_RESULTS.md); the detailed outputs are local under `runs/`. Set `OPENAI_API_KEY` in the shell and use the commands in `DESIGN.md` to run another evaluation. The CLI walkthrough above uses `RuleMock`; its output is not a live-model result.

## Known limits after the run-through

- The existing review worksheet contains AI-assisted annotations from the earlier `stage6_main` run. It is not an independent human review of the latest evaluation.
- Judge-human agreement has not been measured, and judge-call token/cost totals were not saved.
- Judge-call token/cost totals were not saved, so the existing cost field is not total API spend.
- The six ablations have one run apiece; their differences are descriptive, not reliable causal estimates.
- Tickets are local simulations. The app does not query live orders, execute refunds, or contact staff.
