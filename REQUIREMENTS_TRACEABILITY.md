# Requirements Traceability

This map connects the requirements in `DESIGN.md` to automated tests and observed delivery evidence. Test names are searchable with `rg` or runnable with `uv run pytest -k <name-fragment>`. The current offline suite passes **126 tests**.

## Functional requirements

| Requirement | Automated evidence | Delivery evidence / status |
| :--- | :--- | :--- |
| FR-01 Markdown KB validation and section chunks | `tests/test_kb_loader.py::test_fr01_sections_become_chunks_and_preamble_is_excluded`, `test_fr01_invalid_documents_name_the_file` | Seven documents load into section chunks; covered offline. |
| FR-02 BM25, dense, hybrid Top-k and scores | `tests/test_retriever.py::test_fr02_all_modes_return_at_most_k_hits_and_report_scores`, `test_fr02_hybrid_score_is_sum_of_reciprocal_ranks` | Clean-copy CLI demo uses BM25 offline; hybrid and dense remain optional model-download modes. |
| FR-03 Five intent routes | `tests/test_intent.py::test_fr03_each_intent_rule_has_hit_and_non_hit`, `test_fr03_sensitive_route_has_priority_over_human_request` | Rule tests cover the configured intent patterns and priority. |
| FR-04 Score gate blocks generation | `tests/test_agent.py::test_fr04_score_gate_blocks_llm_call`, `tests/test_gates.py::test_fr04_empty_retrieval_fails_before_generation` | Verified by offline tests. |
| FR-05 Evidence prompt and metadata parser | `tests/test_generation.py::test_fr05_prompt_has_data_evidence_and_fingerprint`, `test_fr05_parser_uses_last_meta_and_unions_citations` | Verified with deterministic provider fixtures. |
| FR-06 Sufficiency metadata controls abstention | `tests/test_agent.py::test_fr06_can_answer_false_or_null_abstains`, `tests/test_gates.py::test_fr06_only_explicit_true_passes_sufficiency_gate` | Verified with deterministic provider fixtures. |
| FR-07 Citation and numeric grounding checks | `tests/test_grounding.py` (citation and supported-number cases), `tests/test_agent.py::test_fr07_bad_citation_or_unsupported_number_abstains` | Invalid citations or unsupported numbers lead to abstention. |
| FR-08 Simulated handoff ticket and grounded note | `tests/test_handoff.py::test_ticket_store_appends_redacted_local_records`, `test_handoff_still_creates_ticket_when_note_provider_fails`, `test_handoff_note_is_grounded_and_bounded` | CLI demo creates a local ticket and explicitly says no real agent was notified. |
| FR-09 Ask for missing return details | `tests/test_intent.py::test_fr09_clarification_requests_all_three_missing_details` | CLI demo returns `CLARIFY` for the incomplete headphone-return question. |
| FR-10 Sensitive data fixed response without LLM | `tests/test_agent.py::test_fr10_sensitive_data_gets_fixed_reply_and_is_never_sent_to_llm` | Verified by offline tests. |
| FR-11 Escalate an abstention from the UI | `tests/test_app.py::test_handoff_button_only_hidden_after_handoff`, handoff tests | UI control is implemented; a live manual click-through is still useful before release. |
| FR-12 Show status, sources, decisions, and tickets | `tests/test_app.py::test_status_labels_are_user_facing`, `test_transcript_stores_result_query_not_raw_email` | Clean-copy Streamlit UI was opened; a policy question displayed `ANSWERED` and `returns_policy#s01`. Full visual review is manual. |
| FR-13 Provide A/B/C variants | `tests/test_agent.py::test_fr13_variants_a_and_b_skip_intent_and_gates` | Stage 6 ran all three variants. |
| FR-14 Batch evaluation, metrics, judge, repeats, resume | `tests/test_evaluation.py::test_fr14_dataset_validation_checks_schema_distribution_and_hash`, evaluation metric/retry/resume tests | Stage 6 main evaluation completed 3 variants × 78 questions × 3 repeats; analysis and outputs are under ignored `runs/`. |
| FR-15 Independently switch safety components | `tests/test_agent.py::test_fr15_disabling_score_gate_allows_generation`, gate and intent switch tests | Six one-run ablations completed; these are descriptive rather than causal evidence. |

## Non-functional requirements

| Requirement | Automated evidence | Delivery evidence / status |
| :--- | :--- | :--- |
| NFR-01 Keep API keys out of results and version control | `tests/test_llm.py::test_real_provider_requires_environment_key_without_printing_it`, `tests/test_evaluation.py::test_nfr10_config_excludes_url_credentials_and_records_fingerprints` | Local settings are ignored; live evaluation uses environment credentials. |
| NFR-02 Switch provider through settings | `tests/test_llm.py::test_nfr02_factory_switches_provider_from_settings` | Verified offline. |
| NFR-03 Derive status from structured metadata | `tests/test_agent.py::test_nfr03_status_depends_on_structured_metadata_not_refusal_wording` | Verified offline. |
| NFR-04 Redact private data before storage or model calls | `tests/test_redact.py` and the FR-10, handoff, and evaluation redaction tests | Verified offline. |
| NFR-05 Clearly disclose simulated handoff | `tests/test_agent.py::test_fr03_stage2_example_scenarios`, handoff tests | Demo text says no real person is notified. |
| NFR-06 Treat user and KB text as untrusted data | `tests/test_generation.py::test_nfr06_untrusted_prompt_tags_and_meta_markers_are_sanitized` | Verified offline with hostile input. |
| NFR-07 Use a judge from a different model family | `tests/test_evaluation.py::test_nfr07_judge_rejects_same_model_and_persists_valid_mock_judgment` | Stage 6 used separate generator and judge families. Human agreement is not established. |
| NFR-08 Retry transient provider failures | `tests/test_llm.py::test_retrying_provider_retries_with_exponential_backoff` and related retry/rate-limit tests | Verified with simulated provider responses. |
| NFR-09 Fall back to BM25 if embeddings cannot load | `tests/test_embedding.py` fallback tests | App displays a warning when fallback occurs; clean-copy run is BM25-only. |
| NFR-10 Record evaluation configuration and fingerprints | `tests/test_evaluation.py::test_nfr10_config_excludes_url_credentials_and_records_fingerprints` | Stage 6 run configs record model and data fingerprints. |
| NFR-11 Run all tests offline without a key | Entire suite | Clean-copy offline run and current workspace run both passed all 126 tests. |
| NFR-12 Disclose AI identity and human handoff path | Manual UI inspection | Initial message is present in the Streamlit chat; no dedicated automated assertion yet. |
| NFR-13 Record latency, tokens, and cost per question | Evaluation metric and result-schema tests in `tests/test_evaluation.py` | Generator timing/usage is captured when provided. Judge usage/cost was not saved for the completed Stage 6 run, so its cost is not total API spend. |

## Evidence limits and open actions

- The completed review CSV contains AI-assisted labels, not independent human judgments. Have a human reviewer check those labels before claiming human validation or judge-human agreement.
- The LLM-only review sample contains only three distinct answered examples for expected-answer questions; it does not meet a strict target of 20 such answers.
- Complete a manual UI pass for the handoff button and initial disclosure before presenting the UI as fully acceptance-tested.
- Stage 6 run outputs are local and ignored by Git. Preserve or export the needed result artifacts if the project is moved to a clean machine.
- This checkout currently has zero tracked files and no commits. Create the initial repository baseline before relying on Git history or adding milestone tags.
