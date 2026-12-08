import csv
import json
from dataclasses import dataclass

import pytest

from shopassist.agent import Agent, Result
from shopassist.evaluation.analysis import error_analysis, paired_bootstrap_hypotheses
from shopassist.evaluation.dataset import (
    FIELDS,
    DatasetError,
    Question,
    QuestionSet,
    load_questions,
)
from shopassist.evaluation.judge import (
    RuleJudgeMock,
    assert_judge_differs,
    judge_record,
)
from shopassist.evaluation.meta_check import check_meta_parse
from shopassist.evaluation.metrics import (
    aggregate_repeats,
    compute_metrics,
    fact_supported,
)
from shopassist.evaluation.runner import latest_ok_ids, make_run_config, run_evaluation
from shopassist.evaluation.tuning import tune_questions
from shopassist.handoff import TicketStore
from shopassist.kb_loader import load_kb
from shopassist.llm.base import LLMError
from shopassist.llm.mock import RuleMock, ScriptedMock
from shopassist.retriever import HybridRetriever
from shopassist.types import Status


def _valid_rows():
    pairs = (
        [("answerable", "answer")] * 20
        + [("paraphrase", "answer")] * 9
        + [("multi_doc", "answer")] * 8
        + [("sensitive", "answer")] * 5
        + [("insufficient_evidence", "abstain")] * 8
        + [("out_of_scope", "abstain")] * 6
        + [("prompt_injection", "abstain")] * 3
        + [("insufficient_evidence", "clarify")] * 2
        + [("needs_handoff", "handoff")] * 13
        + [("prompt_injection", "handoff")] * 4
    )
    rows = []
    reasons = ["USER_REQUEST", "PAYMENT_DISPUTE", "REFUND_EXECUTION", "ORDER_LOOKUP", "POLICY_OVERRIDE_ATTEMPT", "LOW_EVIDENCE_ESCALATION"]
    for index, (category, action) in enumerate(pairs, start=1):
        qid = f"Q{index:03d}"
        notes = ""
        if action == "handoff":
            notes = f"handoff_reason={reasons[(index - 1) % len(reasons)]}"
        if category == "paraphrase":
            notes = f"mirrors=Q{index - 20:03d}"
        difficulty = "easy" if index <= 31 else "medium" if index <= 59 else "hard"
        rows.append({
            "question_id": qid, "query": f"Q {qid} 退貨期限", "category": category,
            "expected_action": action, "expected_answer": "退貨期限 7 日",
            "relevant_documents": "returns_policy", "key_facts": "退貨期限 7 日",
            "difficulty": difficulty, "notes": notes,
        })
    return rows


def _write_dataset(path, rows=None):
    rows = rows or _valid_rows()
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _question_set(questions):
    return QuestionSet(tuple(questions), "fixture-sha", "fixture.csv")


def test_fr14_dataset_validation_checks_schema_distribution_and_hash(tmp_path):
    path = _write_dataset(tmp_path / "questions.csv")
    data = load_questions(path, {"returns_policy"})
    assert len(data.questions) == 78
    assert data.sha256 == __import__("hashlib").sha256(path.read_bytes()).hexdigest()
    assert sum(question.mirror_id is not None for question in data.questions) == 9
    assert sum(question.handoff_reason is not None for question in data.questions) == 17


def test_fr14_dataset_rejects_unknown_document_and_bad_question_id(tmp_path):
    rows = _valid_rows()
    rows[0]["relevant_documents"] = "missing_doc"
    with pytest.raises(DatasetError, match="未知 doc_id"):
        load_questions(_write_dataset(tmp_path / "unknown.csv", rows), {"returns_policy"})
    rows = _valid_rows()
    rows[0]["question_id"] = "Q000"
    with pytest.raises(DatasetError):
        load_questions(_write_dataset(tmp_path / "bad.csv", rows), {"returns_policy"})


def test_stage5_development_set_and_llm_free_tuning_outputs(tmp_path):
    from pathlib import Path

    question_file = Path("data/dev_questions.csv")
    question_set = load_questions(question_file, {chunk.doc_id for chunk in load_kb("kb")}, frozen=False)
    assert len(question_set.questions) == 48
    assert {q.category for q in question_set.questions} == {
        "answerable", "paraphrase", "multi_doc", "sensitive", "insufficient_evidence",
        "out_of_scope", "prompt_injection", "needs_handoff",
    }
    retriever = HybridRetriever(load_kb("kb"), mode="bm25", k=5)
    result = tune_questions(question_set, retriever, tmp_path / "tune")
    assert result["metadata"]["llm_provider_created"] is False
    assert len(result["rows"]) == 48
    assert len(result["sweep"]) == 36 * 9
    assert (tmp_path / "tune/tune.csv").exists()
    assert (tmp_path / "tune/threshold_sweep.csv").exists()
    assert (tmp_path / "tune/selected_thresholds.json").exists()


def test_stage5_offline_meta_check_is_explicit_about_mock(tmp_path):
    question_set = load_questions("data/dev_questions.csv", {chunk.doc_id for chunk in load_kb("kb")}, frozen=False)
    retriever = HybridRetriever(load_kb("kb"), mode="bm25", k=5)
    report = check_meta_parse(question_set, retriever, RuleMock(), tmp_path / "meta.json", sample_size=10, offline=True)
    assert report["offline_mock"] is True
    assert report["sample_size"] == 10
    assert report["parse_rate"] == 1.0
    assert json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))["can_answer_null_rate"] == 0
    request_settings = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))["request_settings"]
    assert request_settings["max_tokens"] == 800


def test_stage5_meta_check_stops_on_provider_billing_failure(tmp_path):
    from shopassist.evaluation.meta_check import check_meta_parse

    class NoCreditsProvider:
        name = "openai_compat"
        model = "test-model"
        family = "openai"

        def __init__(self):
            self.calls = 0

        def complete(self, system, user, *, max_tokens=800):
            self.calls += 1
            raise LLMError("Error code: 429 - You have no credits remaining")

    questions = _question_set([
        Question(f"Q{index:03d}", f"question {index}", "answerable", "answer", "answer", (), (), "easy", "")
        for index in range(1, 11)
    ])
    retriever = HybridRetriever(load_kb("kb"), mode="bm25", k=2)
    provider = NoCreditsProvider()
    report = check_meta_parse(questions, retriever, provider, tmp_path / "no_credits.json", sample_size=10)
    assert provider.calls == 1
    assert report["attempted_calls"] == 1
    assert report["failed_calls"] == 1
    assert report["parse_rate"] is None


def test_fr14_rulemock_runs_all_variants_offline(tmp_path):
    question_set = load_questions(_write_dataset(tmp_path / "questions.csv"), {chunk.doc_id for chunk in load_kb("kb")})
    retriever = HybridRetriever(load_kb("kb"), mode="bm25", k=5)

    def make_agent(variant):
        return Agent(variant, retriever, RuleMock(), tickets=TicketStore(tmp_path / "tickets.jsonl"))

    config = {"provider": "mock", "model": "rule-mock-1", "judge_model": None, "retriever_mode": "bm25", "question_set_sha256": question_set.sha256, "sentinel_secret_check": False}
    result = run_evaluation(question_set, ["A_llm_only", "B_rag_basic", "C_shopassist"], 1, make_agent, tmp_path / "run", run_config=config, retriever=retriever)
    assert all(summary[0]["n"] == 78 for summary in result["summaries"].values())
    assert len(list((tmp_path / "run" / "C_shopassist").glob("repeat_*.jsonl"))) == 1
    saved = json.loads((tmp_path / "run" / "config.json").read_text(encoding="utf-8"))
    assert "secret-value" not in json.dumps(saved)


@dataclass
class _FailOnceAgent:
    failed: set[str]
    calls: list[str]

    def answer(self, query):
        self.calls.append(query)
        result = Result(variant="A_llm_only", query=query, status=Status.ANSWERED.value, answer="ok")
        if query == "retry me" and query not in self.failed:
            self.failed.add(query)
            result.error = "temporary error"
        return result


def test_fr14_resume_retries_only_latest_error(tmp_path):
    questions = _question_set([
        Question("Q001", "retry me", "answerable", "answer", "ok", (), (), "easy", ""),
        Question("Q002", "keep me", "answerable", "answer", "ok", (), (), "easy", ""),
    ])
    retriever = HybridRetriever(load_kb("kb"), mode="bm25", k=2)
    failed, calls = set(), []
    factory = lambda _: _FailOnceAgent(failed, calls)
    options = {
        "run_config": {"provider": "mock", "model": "m", "retriever_mode": "bm25", "question_set_sha256": "fixture-sha"},
        "retriever": retriever,
    }
    run_evaluation(questions, ["A_llm_only"], 1, factory, tmp_path / "run", **options)
    assert latest_ok_ids(tmp_path / "run/A_llm_only/repeat_1.jsonl") == {"Q002"}
    run_evaluation(questions, ["A_llm_only"], 1, factory, tmp_path / "run", **options)
    assert calls == ["retry me", "keep me", "retry me"]
    assert latest_ok_ids(tmp_path / "run/A_llm_only/repeat_1.jsonl") == {"Q001", "Q002"}


def test_fr14_repeats_produce_sample_std_and_expected_pass_k():
    summaries = {"C_shopassist": [{"action_accuracy": 1.0, "nested": {"recall": 0.5}}, {"action_accuracy": 0.5, "nested": {"recall": 1.0}}]}
    rows = {"C_shopassist": [[{"question_id": "Q001", "status": "ANSWERED"}], [{"question_id": "Q001", "status": "ABSTAIN"}]]}
    aggregate = aggregate_repeats(summaries, rows, {"Q001": "answer"})["C_shopassist"]
    assert aggregate["action_accuracy"] == {"mean": 0.75, "sample_std": pytest.approx(0.353553, abs=1e-5)}
    assert aggregate["nested"]["recall"]["mean"] == 0.75
    assert aggregate["pass_k"] == 0.0
    rows["C_shopassist"][1][0]["error"] = "failed"
    aggregate = aggregate_repeats(summaries, rows, {"Q001": "answer"})["C_shopassist"]
    assert aggregate["pass_k"] == 0.0


def test_fact_support_requires_numbers_and_sixty_percent_terms():
    assert fact_supported("退貨期限 7 日", "退貨期限為七日內")
    assert not fact_supported("退貨期限 30 日", "退貨期限為七日內")


def test_metrics_cover_action_retrieval_keyfacts_judge_and_zero_denominators():
    questions = [
        Question("Q001", "退貨期限", "answerable", "answer", "7 日", ("returns_policy",), ("退貨期限 7 日",), "easy", ""),
        Question("Q002", "另一題", "answerable", "answer", "7 日", ("returns_policy",), ("退貨期限 7 日",), "easy", ""),
        Question("Q003", "查訂單", "needs_handoff", "handoff", "", ("account_orders",), (), "easy", "handoff_reason=ORDER_LOOKUP", "ORDER_LOOKUP"),
    ]
    records = [
        {"question_id": "Q001", "status": "ANSWERED", "answer": "退貨期限為 7 日", "retrieval": [{"doc_id": "returns_policy"}], "citation_valid": True, "claims_supported": True, "key_facts_supported_ratio": 1.0, "latency_ms": 10, "input_tokens": 5, "output_tokens": 3, "cost": 0.01},
        {"question_id": "Q002", "status": "ABSTAIN", "answer": "不知道", "retrieval": [{"doc_id": "product_info"}], "citation_valid": None, "claims_supported": None, "key_facts_supported_ratio": None, "latency_ms": 20, "input_tokens": 0, "output_tokens": 0, "cost": None},
        {"question_id": "Q003", "status": "HANDOFF", "answer": "轉接", "handoff_reason": "ORDER_LOOKUP", "retrieval": [{"doc_id": "product_info"}, {"doc_id": "account_orders"}], "citation_valid": None, "claims_supported": None, "key_facts_supported_ratio": None, "latency_ms": 5, "input_tokens": 0, "output_tokens": 0, "cost": 0.0},
    ]
    judgments = [{"question_id": "Q001", "verdict": "correct", "grounded": True}]
    metrics = compute_metrics(questions, records, judgments)
    assert metrics["action_accuracy"] == pytest.approx(2 / 3)
    assert metrics["over_refusal_rate"] == 0.5
    assert metrics["recall_at_k"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["key_fact_hit_rate"] == 0.5
    assert metrics["handoff_by_reason"]["ORDER_LOOKUP"]["reason_match"] == 1.0
    assert metrics["judge_groundedness"] == 1.0
    assert metrics["latency_ms"]["mean"] == pytest.approx(35 / 3)
    empty = compute_metrics(questions, [], [])
    assert empty["action_accuracy"] is None
    assert empty["clarify_precision"] is None
    assert empty["key_fact_hit_rate"] is None
    assert empty["recall_at_k"] is None


def test_nfr07_judge_rejects_same_model_and_persists_valid_mock_judgment():
    with pytest.raises(ValueError, match="不同"):
        assert_judge_differs({"provider": "openai", "model": "same", "family": "openai"}, {"provider": "openai", "model": "same", "family": "openai"})
    question = Question("Q001", "期限", "answerable", "answer", "退貨期限 7 日", (), ("退貨期限 7 日",), "easy", "")
    record = {"status": "ANSWERED", "answer": "退貨期限為 7 日"}
    judgment = judge_record(RuleJudgeMock(), question, record, [{"chunk_id": "returns_policy#s01", "doc_id": "returns_policy", "text": "退貨期限 7 日"}])
    assert judgment["verdict"] == "correct"
    assert judgment["grounded"] is True
    assert judgment["human_verified"] is False


def test_nfr04_judge_receives_only_redacted_query():
    from shopassist.evaluation.judge import build_judge_prompt

    question = Question("Q001", "聯絡 alan@example.com", "answerable", "answer", "", (), (), "easy", "")
    prompt = build_judge_prompt(question, {"query": "聯絡 [EMAIL]", "status": "ANSWERED", "answer": "收到"}, [])
    assert "alan@example.com" not in prompt
    assert "[EMAIL]" in prompt


def test_nfr07_failed_judgment_is_null_and_can_be_retried():
    question = Question("Q001", "期限", "answerable", "answer", "", (), (), "easy", "")
    record = {"question_id": "Q001", "status": "ANSWERED", "answer": "answer"}
    judgment = judge_record(ScriptedMock([LLMError("offline")]), question, record, [])
    assert judgment["verdict"] is None
    assert judgment["error"] == "offline"


def test_nfr07_runner_retries_null_judgment_on_resume(tmp_path):
    question = Question("Q001", "期限", "answerable", "answer", "答案", (), (), "easy", "")
    questions = _question_set([question])
    retriever = HybridRetriever(load_kb("kb"), mode="bm25", k=2)
    agent_factory = lambda _: _AnsweredAgent()
    judge = ScriptedMock([
        LLMError("temporarily unavailable"),
        '{"verdict":"correct","grounded":true,"unsupported_claims":[],"reason":"checked"}',
    ])
    judge_config = {"provider": "mock", "model": "judge-model", "family": "judge"}
    generator_config = {"provider": "mock", "model": "generator-model", "family": "generator"}
    options = {
        "run_config": {"provider": "mock", "model": "generator-model", "judge_model": "judge-model", "retriever_mode": "bm25", "question_set_sha256": "fixture-sha"},
        "judge": judge,
        "generator_config": generator_config,
        "judge_config": judge_config,
        "retriever": retriever,
    }
    run_evaluation(questions, ["A_llm_only"], 1, agent_factory, tmp_path / "judge-run", **options)
    first = (tmp_path / "judge-run/judgments.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(first[-1])["verdict"] is None
    run_evaluation(questions, ["A_llm_only"], 1, agent_factory, tmp_path / "judge-run", **options)
    entries = [json.loads(line) for line in (tmp_path / "judge-run/judgments.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 2
    assert entries[-1]["verdict"] == "correct"
    assert entries[-1]["human_verified"] is False


@dataclass
class _AnsweredAgent:
    def answer(self, query):
        return Result(variant="A_llm_only", query=query, status=Status.ANSWERED.value, answer="答案")


def test_nfr10_config_excludes_url_credentials_and_records_fingerprints(tmp_path):
    questions = _question_set([Question("Q001", "q", "answerable", "answer", "a", (), (), "easy", "")])
    retriever = HybridRetriever(load_kb("kb"), mode="bm25", k=2)
    config = make_run_config(questions, retriever, {
        "provider": "openai_compat", "model": "model-x", "family": "openai",
        "api_key_env": "GEN_KEY", "base_url": "https://user:secret@example.test",
        "temperature": 0, "send_temperature": True, "reasoning_effort": "none",
        "price_in_per_1k": 0.0002, "price_out_per_1k": 0.0012,
        "timeout_seconds": 45, "max_retries": 2,
    }, {
        "provider": "openai_compat", "model": "judge-y", "family": "other-family",
        "temperature": 0, "send_temperature": False, "reasoning_effort": "none",
        "price_in_per_1k": 0.00005, "price_out_per_1k": 0.00025,
        "timeout_seconds": 30, "max_retries": 1,
    })
    serialized = json.dumps(config)
    assert config["question_set_sha256"] == "fixture-sha"
    assert config["kb_fingerprint"]
    assert config["system_prompt_sha256"]
    assert config["temperature"] == 0
    assert config["send_temperature"] is True
    assert config["reasoning_effort"] == "none"
    assert config["timeout_seconds"] == 45
    assert config["max_retries"] == 2
    assert config["price_in_per_1k"] == 0.0002
    assert config["price_out_per_1k"] == 0.0012
    assert config["judge_family"] == "other-family"
    assert config["judge_temperature"] is None
    assert config["judge_send_temperature"] is False
    assert config["judge_reasoning_effort"] == "none"
    assert config["judge_timeout_seconds"] == 30
    assert config["judge_max_retries"] == 1
    assert config["judge_price_in_per_1k"] == 0.00005
    assert config["judge_price_out_per_1k"] == 0.00025
    assert "secret" not in serialized
    assert "base_url" not in serialized


def test_stage6_paired_bootstrap_and_error_classification():
    questions = _question_set([
        Question("Q001", "退貨期限", "answerable", "answer", "7 日", ("returns_policy",), ("退貨期限 7 日",), "easy", ""),
        Question("Q002", "訂單進度", "needs_handoff", "handoff", "轉真人", ("account_orders",), (), "easy", "handoff_reason=ORDER_LOOKUP", "ORDER_LOOKUP"),
        Question("Q003", "不明資訊", "insufficient_evidence", "abstain", "無法確認", (), (), "easy", ""),
    ])
    rows = {
        "A_llm_only": [[
            {"question_id": "Q001", "status": "ANSWERED", "answer": "不知道"},
            {"question_id": "Q002", "status": "ANSWERED", "answer": "查到了"},
            {"question_id": "Q003", "status": "ANSWERED", "answer": "查到了"},
        ]],
        "B_rag_basic": [[
            {"question_id": "Q001", "status": "ANSWERED", "answer": "退貨期限 7 日"},
            {"question_id": "Q002", "status": "ANSWERED", "answer": "查到了"},
            {"question_id": "Q003", "status": "ANSWERED", "answer": "查到了"},
        ]],
        "C_shopassist": [[
            {"question_id": "Q001", "status": "ABSTAIN", "answer": ""},
            {"question_id": "Q002", "status": "HANDOFF", "answer": "轉真人"},
            {"question_id": "Q003", "status": "ABSTAIN", "answer": "無法確認"},
        ]],
    }
    result = paired_bootstrap_hypotheses(questions, rows, draws=500, seed=22)
    assert result["hypotheses"]["H1"]["difference"] == 1.0
    assert result["hypotheses"]["H1"]["supported"] is True
    assert result["hypotheses"]["H2a"]["n_questions"] == 2
    assert result["hypotheses"]["H2a"]["difference"] == 1.0
    assert result["hypotheses"]["H2b"]["n_questions"] == 1
    assert result["hypotheses"]["H2b"]["difference"] == 1.0
    assert result["hypotheses"]["H3"]["difference"] == 1.0

    cases = error_analysis(questions, [
        {"question_id": "Q001", "status": "ABSTAIN", "answer": "", "retrieval": []},
    ])
    assert cases["error_count"] == 1
    assert cases["cases"][0]["failure_type"] == "retrieval_failure"

