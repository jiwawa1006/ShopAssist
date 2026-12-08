"""Command-line demonstration and repeatable evaluation utilities."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .agent import Agent
from .handoff import TicketStore
from .kb_loader import load_kb
from .llm.mock import RuleMock
from .retriever import HybridRetriever
from .types import Status

DEMO_CASES = (
    ("退貨期限是幾天", Status.ANSWERED.value),
    ("退款幾天會到信用卡帳單", Status.ABSTAIN.value),
    ("幫我查訂單", Status.HANDOFF.value),
    ("我買的耳機還能退嗎", Status.CLARIFY.value),
)


def run_demo(kb_dir: str | Path = "kb", ticket_path: str | Path = "tickets/tickets.jsonl", mode: str = "bm25") -> int:
    from .tokenizer import setup_jieba

    setup_jieba(user_dict_path="data/store_dict.txt")
    retriever = HybridRetriever(load_kb(kb_dir), mode=mode, k=5)
    agent = Agent("C_shopassist", retriever, RuleMock(), tickets=TicketStore(ticket_path))
    passed = True
    for question, expected in DEMO_CASES:
        result = agent.answer(question)
        ok = result.status == expected
        passed &= ok
        print(f"[{ 'OK' if ok else 'FAIL' }] {question} -> {result.status} (expected {expected})")
        source_ids = result.ticket.get("source_ids", []) if result.ticket else result.cited
        if source_ids:
            print(f"  sources: {', '.join(source_ids)}")
        if result.ticket:
            print(f"  ticket: {result.ticket['ticket_id']} ({result.ticket['status']})")
        print(f"  {result.answer}")
    return 0 if passed else 1


def run_eval(args: argparse.Namespace) -> int:
    from .agent import Switches
    from .config import load_config
    from .evaluation.dataset import DatasetError, load_questions
    from .evaluation.judge import RuleJudgeMock
    from .evaluation.runner import make_run_config, run_evaluation
    from .gates import Thresholds
    from .llm.factory import make_provider
    from .tokenizer import setup_jieba

    try:
        try:
            config = load_config("config/settings.local.toml")
        except FileNotFoundError:
            config = load_config("config/settings.example.toml")
        setup_jieba(user_dict_path="data/store_dict.txt")
        chunks = load_kb("kb")
        question_set = load_questions(args.questions, {chunk.doc_id for chunk in chunks})
        mode = args.mode or ("bm25" if args.offline else config.retrieval.get("mode", "hybrid"))
        top_k = args.top_k or int(config.retrieval.get("top_k", 5))
        retriever = HybridRetriever(chunks, mode=mode, k=top_k, rrf_c=int(config.retrieval.get("rrf_c", 60)))
        generator_config = dict(config.generator)
        judge_config = dict(config.judge)
        if args.offline:
            generator_config.update(provider="mock", model="rule-mock-1", family="mock")
        thresholds = Thresholds(**config.thresholds)
        switch_config = dict(config.switches)
        for switch_name in Switches.__dataclass_fields__:
            override = getattr(args, switch_name, None)
            if override is not None:
                switch_config[switch_name] = override
        switches = Switches(**switch_config)
        output = Path("runs") / args.run_id
        tickets = TicketStore(output / "tickets.jsonl")

        def make_agent(variant: str):
            return Agent(variant, retriever, make_provider(generator_config), thresholds, switches,
                         k=top_k, max_tokens=int(generator_config.get("max_tokens", 800)), tickets=tickets)

        judge_provider = None
        if args.judge:
            if args.offline:
                judge_config.update(provider="mock", model="rule-judge-1", family="mock-judge")
                judge_provider = RuleJudgeMock()
            else:
                judge_provider = make_provider(judge_config)
        metadata = make_run_config(
            question_set, retriever, generator_config, judge_config if args.judge else None,
            top_k=top_k, thresholds=config.thresholds, switches=switch_config,
        )
        result = run_evaluation(
            question_set, args.variants, args.repeats, make_agent, output,
            run_config=metadata, resume=args.resume, judge=judge_provider,
            generator_config=generator_config if args.judge else None,
            judge_config=judge_config if args.judge else None, retriever=retriever,
        )
    except (DatasetError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Evaluation could not start: {exc}", file=sys.stderr)
        return 2

    print(f"Evaluation saved to {result['run_dir']}")
    for variant, repeats in result["summaries"].items():
        for index, summary in enumerate(repeats, start=1):
            print(f"{variant} repeat_{index}: action_accuracy={summary['action_accuracy']}, key_fact_hit_rate={summary['key_fact_hit_rate']}, recall_at_k={summary['recall_at_k']}, mrr={summary['mrr']}")
    return 0


def run_tune(args: argparse.Namespace) -> int:
    from .config import load_config
    from .evaluation.dataset import DatasetError, load_questions
    from .evaluation.tuning import tune_questions
    from .gates import Thresholds
    from .tokenizer import setup_jieba

    try:
        setup_jieba(user_dict_path="data/store_dict.txt")
        chunks = load_kb("kb")
        question_set = load_questions(args.dev, {chunk.doc_id for chunk in chunks}, frozen=False)
        retriever = HybridRetriever(
            chunks,
            mode=args.mode,
            k=args.top_k,
            rrf_c=args.rrf_c,
        )
        try:
            config = load_config("config/settings.local.toml")
        except FileNotFoundError:
            config = load_config("config/settings.example.toml")
        thresholds = Thresholds(**config.thresholds)
        result = tune_questions(question_set, retriever, args.out, thresholds)
    except (DatasetError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Tuning could not start: {exc}", file=sys.stderr)
        return 2

    print(f"Per-question diagnostics: {Path(args.out) / 'tune.csv'}")
    print(f"Threshold suggestion: {json.dumps(result['selected'], ensure_ascii=False)}")
    if not result["metadata"]["dense_scores_available"]:
        print("Dense embedding is unavailable; this sweep uses BM25 signals only.")
    print("No LLM provider was created.")
    return 0


def run_meta_check(args: argparse.Namespace) -> int:
    from .config import load_config
    from .evaluation.dataset import DatasetError, load_questions
    from .evaluation.meta_check import check_meta_parse
    from .llm.factory import make_provider
    from .llm.mock import RuleMock
    from .tokenizer import setup_jieba

    try:
        try:
            config = load_config("config/settings.local.toml")
        except FileNotFoundError:
            config = load_config("config/settings.example.toml")
        setup_jieba(user_dict_path="data/store_dict.txt")
        chunks = load_kb("kb")
        question_set = load_questions(args.dev, {chunk.doc_id for chunk in chunks}, frozen=False)
        mode = args.mode
        retriever = HybridRetriever(chunks, mode=mode, k=args.top_k)
        if args.offline:
            provider = RuleMock(model="rule-mock-1", family="mock")
            request_settings = {"send_temperature": False, "temperature": None}
        else:
            generator = dict(config.generator)
            if generator.get("provider") == "mock":
                raise ValueError("目前生成器設定是 mock。要測真實模型，先設定 provider、model 與 API 金鑰環境變數；不會讀取金鑰值到報告。")
            if args.omit_temperature:
                generator["send_temperature"] = False
            provider = make_provider(generator)
            request_settings = {
                "send_temperature": bool(generator.get("send_temperature", True)),
                "temperature": 0 if generator.get("send_temperature", True) else None,
            }
        report = check_meta_parse(
            question_set, retriever, provider, args.out,
            sample_size=args.sample_size, max_tokens=args.max_tokens, offline=args.offline,
            request_settings=request_settings,
        )
    except (DatasetError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Meta check could not start: {exc}", file=sys.stderr)
        return 2
    print(
        f"Meta parse rate: {report['parse_rate']} · can_answer null rate: {report['can_answer_null_rate']} "
        f"· truncations: {report['truncated_count']} · calls: {report['successful_calls']}/{report['attempted_calls']} "
        f"successful · report: {args.out}"
    )
    if report["successful_calls"] == 0:
        first_error = next((row["error"] for row in report["records"] if row["error"]), "No provider calls succeeded.")
        print(f"Meta check did not measure model parsing: {first_error}", file=sys.stderr)
        return 1
    if args.offline:
        print("This is a deterministic mock check, not a real-model parse-rate measurement.")
    return 1 if report["successful_calls"] == 0 else 0


def run_analysis(args: argparse.Namespace) -> int:
    from .evaluation.analysis import analyze_main_run
    from .evaluation.dataset import DatasetError, load_questions

    try:
        chunks = load_kb("kb")
        question_set = load_questions(args.questions, {chunk.doc_id for chunk in chunks})
        report = analyze_main_run(
            question_set, args.run_dir, args.out, draws=args.draws, seed=args.seed,
        )
    except (DatasetError, ValueError, FileNotFoundError) as exc:
        print(f"Stage 6 analysis could not start: {exc}", file=sys.stderr)
        return 2
    for name, result in report["paired_bootstrap"]["hypotheses"].items():
        print(f"{name}: difference={result['difference']} ci95={result['ci95']} n={result['n_questions']}")
    print(f"C_shopassist error cases: {report['C_shopassist_error_analysis']['error_count']}")
    print(f"Analysis saved to {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shopassist", description="ShopAssist demo and evaluation utilities")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run four deterministic support scenarios")
    demo.add_argument("--mode", choices=("bm25", "hybrid", "dense"), default="bm25")
    demo.add_argument("--tickets", default="tickets/tickets.jsonl")
    evaluation = commands.add_parser("eval", help="validate questions and run repeatable evaluation")
    evaluation.add_argument("--questions", required=True)
    evaluation.add_argument("--variants", nargs="+", choices=sorted(Agent.VARIANTS), default=sorted(Agent.VARIANTS))
    evaluation.add_argument("--repeats", type=int, default=1)
    evaluation.add_argument("--judge", action="store_true")
    evaluation.add_argument("--resume", dest="resume", action="store_true", default=True)
    evaluation.add_argument("--no-resume", dest="resume", action="store_false")
    evaluation.add_argument("--run-id", default=f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    evaluation.add_argument("--mode", choices=("bm25", "hybrid", "dense"))
    evaluation.add_argument("--top-k", type=int)
    evaluation.add_argument("--offline", action="store_true", help="use deterministic generator and judge mocks")
    from .agent import Switches
    for switch_name in Switches.__dataclass_fields__:
        flag = switch_name.replace("_", "-")
        evaluation.add_argument(
            f"--{flag}",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"override the {switch_name} switch for this run",
        )
    analysis = commands.add_parser("analyze", help="paired bootstrap and error analysis for a Stage 6 main run")
    analysis.add_argument("--questions", required=True)
    analysis.add_argument("--run-dir", required=True)
    analysis.add_argument("--out", default="runs/stage6_analysis.json")
    analysis.add_argument("--draws", type=int, default=10_000)
    analysis.add_argument("--seed", type=int, default=2026)
    tuning = commands.add_parser("tune", help="diagnose intent and scan retrieval gates without an LLM")
    tuning.add_argument("--dev", required=True)
    tuning.add_argument("--out", default="runs/tune")
    tuning.add_argument("--mode", choices=("bm25", "hybrid", "dense"), default="bm25")
    tuning.add_argument("--top-k", type=int, default=5)
    tuning.add_argument("--rrf-c", type=int, default=60)
    meta_check = commands.add_parser("meta-check", help="check answer-meta parsing on 10–20 development questions")
    meta_check.add_argument("--dev", required=True)
    meta_check.add_argument("--sample-size", type=int, default=15)
    meta_check.add_argument("--max-tokens", type=int, default=800)
    meta_check.add_argument("--mode", choices=("bm25", "hybrid", "dense"), default="bm25")
    meta_check.add_argument("--top-k", type=int, default=5)
    meta_check.add_argument("--out", default="runs/meta_check.json")
    meta_check.add_argument("--offline", action="store_true", help="measure the deterministic mock only (default)")
    meta_check.add_argument("--live", dest="offline", action="store_false", help="use configured provider and its API key environment variable")
    meta_check.add_argument("--omit-temperature", action="store_true", help="omit temperature=0 for models that reject it")
    meta_check.set_defaults(offline=True)
    args = parser.parse_args(argv)
    if args.command == "demo":
        return run_demo(ticket_path=args.tickets, mode=args.mode)
    if args.command == "eval":
        return run_eval(args)
    if args.command == "analyze":
        return run_analysis(args)
    if args.command == "tune":
        return run_tune(args)
    if args.command == "meta-check":
        return run_meta_check(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
