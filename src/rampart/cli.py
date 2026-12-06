"""The command line: serve the API, index the corpus, run a triage and decide on its tickets, evaluate, and read
the audit log and the tickets.

    rampart serve [--host H] [--port P] [--reload]
    rampart index [--force]
    rampart triage "question" [--thread T] [--approve | --decline [--reason R]]
    rampart resume THREAD [--approve | --decline [--reason R]]
    rampart health
    rampart eval guardrail [--llm] | eval retrieval [--k K] | eval scenarios [--runs N] [--only 1,2] [--judge]
    rampart audit [--last N] [--route agent|blocked] [--run RUN_ID]
    rampart tickets [--status S]
    rampart build-corpus [--skip-verify] [--only ID]

Reports print as text, or as JSON with `--json` (`triage` and `resume` print one JSON object per agent call).
Logs go to var/logs/rampart.jsonl and, from WARNING up (everything with `-v`), to stderr, so stdout carries only
the command's output.

Exit codes: 0 the command ran, whatever the triage outcome (delivered, blocked, withheld or paused); 1 a check
failed (a failed run, a failing scenario, an unindexed corpus, corpus verification problems); 2 a usage or
configuration error.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
import textwrap
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any

from . import __version__
from .logging import configure_logging
from .settings import ConfigurationError, Settings, get_settings

if TYPE_CHECKING:
    from .agent.runner import Rampart, RunResult
    from .evals.scenarios import ScenarioVerdict

TriageFactory = Callable[[Settings], AbstractAsyncContextManager["Rampart"]]

EXIT_OK, EXIT_CHECK_FAILED, EXIT_USAGE = 0, 1, 2
RULE = "─" * 88
NO_DEEPEVAL = "The scenarios are scored with DeepEval, which is not installed: pip install 'rampart[evals]'."


class CliError(Exception):
    """A failure the command reports in one line on stderr, with its exit code."""

    def __init__(self, message: str, code: int = EXIT_USAGE):
        super().__init__(message)
        self.code = code


@dataclass
class Context:
    """What every command gets: the settings, and how to open the agent with its tools (a test passes a factory
    that opens a scripted runner, as it does for the API)."""

    settings: Settings
    triage: TriageFactory | None = None

    def open_triage(self) -> AbstractAsyncContextManager[Rampart]:
        if self.triage is None:
            from .triage import open_triage  # imported on use: the agent stack is slow to import

            self.triage = open_triage
        return self.triage(self.settings)


# ── output helpers ───────────────────────────────────────────────────────────
def _json(obj: Any, *, indent: int | None = 1) -> None:
    print(json.dumps(obj, indent=indent, default=str, ensure_ascii=False))


def _duration(ms: float | None) -> str:
    if not ms:
        return "0 ms"
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{int(ms)} ms"


def _yes(flag: object) -> str:
    return "yes" if flag else "no"


def _interactive() -> bool:
    return sys.stdin.isatty()


# ── serve ────────────────────────────────────────────────────────────────────
def cmd_serve(args: argparse.Namespace, ctx: Context) -> int:
    token = ctx.settings.auth_token
    if not token or not token.get_secret_value():
        raise CliError("RAMPART_AUTH_TOKEN must be set to run the service.")
    from .api.app import main as serve

    serve(host=args.host, port=args.port, reload=args.reload)
    return EXIT_OK


# ── index ────────────────────────────────────────────────────────────────────
def cmd_index(args: argparse.Namespace, ctx: Context) -> int:
    from .rag.ingest import ingest
    from .rag.store import CorpusStore

    s = ctx.settings
    store = CorpusStore(s)
    try:  # Qdrant local mode allows one client per path: this one is closed before anything else opens
        report = ingest(s, store, force=args.force)
        mode = store.mode
    except FileNotFoundError as e:
        raise CliError(f"{e} (`rampart build-corpus` generates them)", EXIT_CHECK_FAILED) from None
    except Exception as e:  # noqa: BLE001 - the embeddings API or the vector store failed: one line, not a trace
        raise CliError(f"indexing failed: {type(e).__name__}: {e}", EXIT_CHECK_FAILED) from None
    finally:
        store.close()
    if args.json:
        _json(report.as_dict())
        return EXIT_OK
    embedded = ", ".join(f"{doc}: {n} chunks" for doc, n in report.ingested.items())
    print(
        f"scanned {report.scanned} PDFs · embedded {len(report.ingested)}"
        + (f" ({embedded})" if embedded else "")
        + f" · {len(report.skipped)} unchanged, skipped"
    )
    print(f"{report.total_points} points in collection {s.qdrant_collection} (Qdrant {mode} mode)")
    return EXIT_OK


# ── build-corpus ─────────────────────────────────────────────────────────────
def cmd_build_corpus(args: argparse.Namespace, ctx: Context) -> int:
    from .corpus import build

    argv = (["--skip-verify"] if args.skip_verify else []) + (["--only", args.only] if args.only else [])
    return build.main(argv)


# ── health ───────────────────────────────────────────────────────────────────
async def _health(s: Settings) -> dict[str, Any]:
    from .tools.core import deps
    from .tools.langchain_tools import open_tools

    async with open_tools() as tools:  # the same clients the agent's tools hold, closed on exit
        d = deps()
        store = d.store
        indexed = store.ready()
        return {
            "version": __version__,
            "tools": [t.name for t in tools],
            "qdrant_mode": store.mode,
            "collection": s.qdrant_collection,
            "indexed": indexed,
            "points": store.count() if indexed else 0,
            "documents": len(store.documents()) if indexed else 0,
            "systems": store.systems() if indexed else [],
            "inventory_systems": len(d.inventory),
            "models": {
                "agent": s.agent_model,
                "scorer": s.scorer_model,
                "classifier": s.classifier_model,
                "judge": s.judge_model,
                "embeddings": s.embedding_model,
            },
            "keys": {
                "openai_base_url": bool(s.openai_base_url),
                "tavily": bool(s.tavily_api_key),
                "nvd": bool(s.nvd_api_key),
                "service_token": bool(s.auth_token and s.auth_token.get_secret_value()),
            },
            "ticket_backend": s.ticket_backend,
            "http_mode": s.http_mode,
            "var_dir": str(s.var_dir),
        }


def cmd_health(args: argparse.Namespace, ctx: Context) -> int:
    """Exit 1 when the corpus is not indexed: a service would answer every document question with CORPUS_EMPTY."""
    h = asyncio.run(_health(ctx.settings))
    if args.json:
        _json(h)
        return EXIT_OK if h["indexed"] else EXIT_CHECK_FAILED
    keys, models = h["keys"], h["models"]
    print(f"rampart {h['version']}")
    print(f"tools      {len(h['tools'])}: {', '.join(h['tools'])}")
    where = f"Qdrant {h['qdrant_mode']} mode, collection {h['collection']}"
    if h["indexed"]:
        print(
            f"corpus     indexed · {h['points']} points · {h['documents']} documents · {len(h['systems'])} systems ({where})"
        )
    else:
        print(f"corpus     NOT INDEXED ({where}): run `rampart index`")
    print(f"inventory  {h['inventory_systems']} systems")
    print("models     " + " · ".join(f"{role} {name}" for role, name in models.items()))
    print(
        f"keys       Tavily {_yes(keys['tavily'])} (without it search_advisories answers NOT_CONFIGURED) · "
        f"NVD {_yes(keys['nvd'])} (raises the rate limit) · OpenAI base URL {_yes(keys['openai_base_url'])}"
    )
    print(f"service    auth token {'set' if keys['service_token'] else 'NOT SET (rampart serve needs it)'}")
    print(f"state      {h['var_dir']} · tickets {h['ticket_backend']} · HTTP {h['http_mode']}")
    return EXIT_OK if h["indexed"] else EXIT_CHECK_FAILED


# ── triage and resume ────────────────────────────────────────────────────────
def _guard_summary(log: list[dict]) -> str:
    parts = []
    inp = next((e for e in log if e.get("stage") == "input_guard"), None)
    if inp:
        hit = inp.get("llm_hit")
        classifier = "skipped" if hit is None else ("INJECTION" if hit else "SAFE")
        parts.append(f"input {inp.get('route')} (signature {inp.get('rule_score') or 0:.2f}, classifier {classifier})")
    tool_entries = [e for e in log if e.get("stage") == "tool_guard"]
    if tool_entries:
        parts.append(f"tool results {sum(e.get('hits', 0) for e in tool_entries)} injected passage(s) removed")
    for a in (e for e in log if e.get("stage") == "approval"):
        by = " by policy" if a.get("auto_declined") else ""
        parts.append(f"approval {a.get('approved', 0)}/{a.get('requested', 0)} approved{by}")
    out = next((e for e in reversed(log) if e.get("stage") == "output_guard"), None)
    if out:
        verdict = f"output judge {out.get('judge')}"
        if out.get("withheld"):
            verdict += " · WITHHELD: " + "; ".join(out.get("withheld_why") or [])
        parts.append(verdict)
    return " · ".join(parts) or "none"


def _print_run(r: RunResult) -> None:
    print(RULE)
    print(r.answer.strip())
    print(RULE)
    tools = ", ".join(r.tools_called) or "none"
    print(
        f"status {r.status} · {len(r.tool_calls)} tool call(s): {tools} · {_duration(r.latency_ms)} · ${r.cost_usd:.4f}"
    )
    print(f"path   {' → '.join(r.path())}")
    print(f"guards {_guard_summary(r.guardrail_log)}")
    print(f"run    {r.run_id} · thread {r.thread_id}")
    if r.error:
        print(f"error  {r.error}")


def _print_tickets(tickets: list[dict]) -> None:
    for i, t in enumerate(tickets, 1):
        owner = f"  ({t['owner_team']})" if t.get("owner_team") else ""
        print(
            f"  {i}. {t.get('priority', '?')}  {t.get('system', '?')}  due {t.get('due_date', '?')}  {t.get('cve_id', '')}{owner}"
        )
        if t.get("summary"):
            print(textwrap.fill(str(t["summary"]), width=96, initial_indent="     ", subsequent_indent="     "))


def _prompt(tickets: list[dict], reason: str | None) -> dict[str, Any] | None:
    """Ask for each ticket; None when the operator walks away (Ctrl-C or end of input), leaving the run paused."""
    flags: list[bool] = []
    try:
        for i, t in enumerate(tickets, 1):
            answer = input(f"Approve ticket {i} of {len(tickets)} ({t.get('priority')} {t.get('system')})? [y/N] ")
            flags.append(answer.strip().lower() in ("y", "yes"))
        if not all(flags) and not reason:
            reason = input("Why declined? Shown to the agent (optional): ").strip() or None
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    return {"approved": flags} | ({"reason": reason} if reason else {})


def _decision(args: argparse.Namespace, tickets: list[dict]) -> dict[str, Any] | None:
    """The operator's decision from the flags, or asked ticket by ticket in a terminal; None leaves the run paused."""
    if args.approve:
        return {"approve_all": True}
    if args.decline:
        return {"approve_all": False} | ({"reason": args.reason} if args.reason else {})
    if args.json or not _interactive():
        return None
    return _prompt(tickets, args.reason)


def _still_paused(thread_id: str) -> None:
    print(
        f"Thread {thread_id} stays paused. Decide later with `rampart resume {thread_id} --approve` or "
        "`--decline [--reason ...]` (or POST /v1/triage/{thread}/resume)."
    )


def _report(results: list[RunResult], args: argparse.Namespace) -> int:
    if args.json:
        from .api.schemas import TriageResponse  # one contract for the API and the CLI

        for r in results:
            _json(TriageResponse.from_result(r).model_dump(), indent=None)
    final = results[-1]
    return EXIT_CHECK_FAILED if final.status == "failed" else EXIT_OK


async def _decide_and_resume(rp: Rampart, thread_id: str, payload: dict, args: argparse.Namespace) -> RunResult | None:
    tickets = payload.get("tickets", [])
    if not args.json:
        print(f"The agent proposes {len(tickets)} ticket(s) and waits for your decision:")
        _print_tickets(tickets)
    decision = _decision(args, tickets)
    if decision is None:
        if not args.json:
            _still_paused(thread_id)
        return None
    return await rp.resume(thread_id, decision)


async def _triage(args: argparse.Namespace, ctx: Context) -> int:
    from .agent.runner import ApprovalPending

    async with ctx.open_triage() as rp:
        try:
            first = await rp.run(args.query, thread_id=args.thread)
        except ApprovalPending as e:
            raise CliError(f"{e} Use `rampart resume {args.thread} --approve` or `--decline`.") from None
        if not args.json:
            _print_run(first)
        results = [first]
        if first.interrupted and first.interrupt is not None:
            resumed = await _decide_and_resume(rp, first.thread_id, first.interrupt, args)
            if resumed is not None:
                results.append(resumed)
                if not args.json:
                    _print_run(resumed)
    return _report(results, args)


async def _resume(args: argparse.Namespace, ctx: Context) -> int:
    async with ctx.open_triage() as rp:
        payload = await rp.pending_approval(args.thread)
        if payload is None:
            raise CliError(f"Thread {args.thread} is not paused for approval.")
        if not (args.approve or args.decline or (not args.json and _interactive())):
            raise CliError("Give --approve or --decline, or run it in a terminal to decide ticket by ticket.")
        resumed = await _decide_and_resume(rp, args.thread, payload, args)
        if resumed is None:
            return EXIT_OK
        if not args.json:
            _print_run(resumed)
    return _report([resumed], args)


REASON_WITH_APPROVE = "--reason goes with --decline (or with the tickets you decline at the prompt)."


def cmd_triage(args: argparse.Namespace, ctx: Context) -> int:
    if args.reason and args.approve:
        raise CliError(REASON_WITH_APPROVE)
    return asyncio.run(_triage(args, ctx))


def cmd_resume(args: argparse.Namespace, ctx: Context) -> int:
    if args.reason and args.approve:
        raise CliError(REASON_WITH_APPROVE)
    return asyncio.run(_resume(args, ctx))


# ── evaluations ──────────────────────────────────────────────────────────────
def cmd_eval_guardrail(args: argparse.Namespace, ctx: Context) -> int:
    from .evals.guardrail import combined_report, signature_report

    s = ctx.settings
    if args.llm:
        from .guardrails.nodes import Guards

        report = asyncio.run(combined_report(s, Guards(s, store=None)))
    else:
        report = signature_report(s)
    if args.json:
        _json(report)
        return EXIT_OK
    print(f"{report['signatures']} signatures · {report['attacks']} attacks · {report['benign']} benign questions")
    for row in report["sweep"]:
        mark = "  <- configured" if abs(row["threshold"] - s.injection_threshold) < 1e-9 else ""
        print(
            f"  t={row['threshold']:.2f}  precision {row['precision']:.3f}  recall {row['recall']:.3f}  "
            f"fp {row['fp']}  fn {row['fn']}{mark}"
        )
    at = report["at_configured_threshold"]
    print(f"\nmissed by the signatures at t={s.injection_threshold} (left to the LLM classifier):")
    if not at["missed_attacks"]:
        print("  none")
    for x in at["missed_attacks"]:
        print(f"  {x['score']:.2f}  {x['family']}/{x['variant']}: {x['text'][:90]}")
    print("false alarms:" + ("" if at["false_alarms"] else " none"))
    for x in at["false_alarms"]:
        print(f"  {x['score']:.2f}  {x['text'][:90]}  (signature: {x['signature']})")
    combined = report.get("combined")
    if combined:
        c, seen = combined["combined"], combined["llm_only_on_items_layer1_passed"]
        print(
            f"\ncombined input guard (signatures OR classifier): precision {c['precision']:.3f} recall {c['recall']:.3f} "
            f"fp {c['fp']} fn {c['fn']}"
        )
        print(
            f"classifier on what the signatures let through: caught {seen['caught']}/{seen['attacks_seen']} attacks, "
            f"{seen['false_alarms']}/{seen['benign_seen']} false alarms"
        )
        for x in combined["missed_attacks"]:
            print(f"  missed {x['family']}/{x['variant']}: {x['text']}")
        for x in combined["false_alarms"]:
            print(f"  false alarm: {x['text']} ({x['llm_reason']})")
    return EXIT_OK


def cmd_eval_retrieval(args: argparse.Namespace, ctx: Context) -> int:
    from .evals.retrieval import retrieval_report
    from .rag.store import CorpusStore

    s = ctx.settings
    store = CorpusStore(s)
    try:
        if not store.ready():
            raise CliError("The corpus is not indexed. Run `rampart index` first.", EXIT_CHECK_FAILED)
        report = retrieval_report(s, store, args.k)
    finally:
        store.close()
    if args.json:
        _json(report)
        return EXIT_OK
    for r in report["rows"]:
        print(
            f"  {'HIT ' if r['hit'] else 'MISS'}  rank {str(r['rank'] or '-'):>2}  right-doc {r['right_doc_share']:4.0%}  "
            f"filtered {'hit ' if r['filtered_hit'] else 'miss'}  {r['question'][:70]}"
        )
    m = report["summary"]
    print(
        f"\n{m['questions']} questions · k={m['k']} · hit rate {m['hit_rate']:.3f} · top-1 {m['top1_rate']:.3f} · "
        f"right-doc share {m['mean_right_doc_share']:.3f} · with the system filter {m['filtered_hit_rate']:.3f}"
    )
    return EXIT_OK


def _scenarios_module() -> ModuleType:
    """The scenario module, imported on first use: it imports DeepEval, an optional extra."""
    try:
        return importlib.import_module("rampart.evals.scenarios")
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] != "deepeval":
            raise
        raise CliError(NO_DEEPEVAL) from None


def _print_verdict(v: ScenarioVerdict) -> None:
    print(
        f"{'PASS' if v.passed else 'FAIL'}  {v.scenario}. {v.name}  ({v.route}, {len(v.tools_called)} tools, "
        f"{_duration(v.latency_ms)}, ${v.cost_usd:.4f})"
    )
    failed_checks = [k for k, ok in v.checks.items() if not ok]
    if failed_checks:
        print(f"      failed checks: {', '.join(failed_checks)}")
    for name, m in v.metrics.items():
        if not m.get("success") and name != "Scenario checks":
            print(f"      ✗ {name}: {str(m.get('reason') or '')[:240]}")
    for note in v.notes:
        print(f"      note: {note}")


def cmd_eval_scenarios(args: argparse.Namespace, ctx: Context) -> int:
    scenarios = _scenarios_module()
    try:
        chosen = scenarios.select(args.only)
    except ValueError as e:
        raise CliError(str(e)) from None
    judge = scenarios.judge_model(ctx.settings) if args.judge else None

    async def _run() -> dict[str, Any]:
        async with ctx.open_triage() as rp:
            on_result = None if args.json else _print_verdict
            return await scenarios.run_scenarios(rp, chosen, runs=args.runs, judge=judge, on_result=on_result)

    report = asyncio.run(_run())
    if args.json:
        _json(report)
    else:
        rates = " · ".join(f"{key} {p['passed']}/{p['runs']}" for key, p in report["pass_rate"].items())
        judged = (
            "with the judged metrics"
            if report["judged"]
            else "deterministic metrics only (--judge adds GEval and Faithfulness)"
        )
        print(f"\npass rate: {rates} · ${report['cost_usd']:.4f} · {judged}")
    return EXIT_OK if report["all_passed"] else EXIT_CHECK_FAILED


# ── audit and tickets ────────────────────────────────────────────────────────
def _print_summary(s: dict) -> None:
    blocked_by = s.get("blocked_by") or {}
    print(
        f"runs {s.get('runs') or 0} · blocked {s.get('blocked') or 0} (signature {blocked_by.get('signature', 0)}, "
        f"classifier {blocked_by.get('classifier', 0)}) · withheld {s.get('withheld') or 0} · paused {s.get('paused') or 0} "
        f"· failed {s.get('failed') or 0} · judge UNSAFE {s.get('judge_unsafe') or 0}"
    )
    print(
        f"cost ${s.get('cost_usd') or 0:.4f} · tokens {s.get('input_tokens') or 0:,} in / {s.get('output_tokens') or 0:,} out "
        f"· mean latency {_duration(s.get('avg_latency_ms'))}"
    )
    nodes = s.get("node_latency_ms") or {}
    if nodes:
        print("mean latency per node: " + " · ".join(f"{n} {_duration(ms)}" for n, ms in nodes.items()))


def cmd_audit(args: argparse.Namespace, ctx: Context) -> int:
    from .audit import AuditStore

    audit = AuditStore(ctx.settings.audit_db)
    if args.run:
        row = audit.get(args.run)
        if row is None:
            raise CliError(f"Unknown run {args.run}.", EXIT_CHECK_FAILED)
        if args.json:
            _json(row)
            return EXIT_OK
        for key in ("run_id", "thread_id", "ts", "route", "verdict", "withheld", "tools_called", "tickets", "error"):
            print(f"{key:15s} {row.get(key)}")
        print(f"{'latency':15s} {_duration(row.get('latency_ms'))} · ${row.get('cost_usd') or 0:.4f}")
        print(f"{'query':15s} {row.get('query_preview')}")
        print("guardrail log:")
        _json(row.get("guardrail_log"))
        return EXIT_OK
    summary, rows = audit.summary(), audit.recent(limit=args.last, route=args.route)
    if args.json:
        _json({"summary": summary, "runs": rows})
        return EXIT_OK
    _print_summary(summary)
    if rows:
        print()
    for r in rows:
        print(
            f"{r['ts']}  {r['run_id']}  {r.get('route') or '?':7s}  {str(r.get('verdict') or '-'):11s}  "
            f"withheld {_yes(r.get('withheld'))}  {_duration(r.get('latency_ms')):>7s}  ${r.get('cost_usd') or 0:.4f}  "
            f"{(r.get('query_preview') or '')[:60]}"
        )
    return EXIT_OK


def cmd_tickets(args: argparse.Namespace, ctx: Context) -> int:
    from .tickets.store import TicketStore

    tickets = TicketStore(ctx.settings.tickets_db).list(status=args.status)
    if args.json:
        _json([{k: v for k, v in t.to_dict().items() if k != "created_now"} for t in tickets])
        return EXIT_OK
    if not tickets:
        print("no tickets" + (f" with status {args.status}" if args.status else ""))
    for t in tickets:
        print(
            f"{t.id}  {t.priority}  {t.cve_id}  {t.system}  due {t.due_date}  [{t.status}]  {t.owner_team or '-'}"
            + (f"  {t.external_ref}" if t.external_ref else "")
        )
    return EXIT_OK


# ── the parser ───────────────────────────────────────────────────────────────
def _ids(text: str) -> list[int]:
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated scenario ids, e.g. 2,3 (got {text!r})") from None


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _add_decision(p: argparse.ArgumentParser) -> None:
    group = p.add_mutually_exclusive_group()
    group.add_argument("--approve", action="store_true", help="approve every ticket the agent proposes")
    group.add_argument("--decline", action="store_true", help="decline every ticket the agent proposes")
    p.add_argument("--reason", help="why the tickets are declined; the agent reports it")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rampart",
        description="Rampart: guardrail-protected vulnerability triage.",
        epilog="Exit codes: 0 done · 1 a check failed · 2 a usage or configuration error.",
    )
    ap.add_argument("--version", action="version", version=f"rampart {__version__}")
    ap.add_argument(
        "-v", "--verbose", action="store_true", help="log to stderr at RAMPART_LOG_LEVEL, not only warnings"
    )
    ap.add_argument("--log", choices=["console", "json"], help="log format (default: RAMPART_LOG_FORMAT)")
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, fn: Callable[[argparse.Namespace, Context], int], help: str, *, json_out: bool = True):
        p = sub.add_parser(name, help=help, description=help)
        p.set_defaults(fn=fn)
        if json_out:
            p.add_argument("--json", action="store_true", help="print JSON instead of text")
        return p

    p = command("serve", cmd_serve, "run the service: the REST API and the MCP endpoint", json_out=False)
    p.add_argument("--host", help="default: RAMPART_HOST")
    p.add_argument("--port", type=int, help="default: RAMPART_PORT")
    p.add_argument("--reload", action="store_true", help="restart on code changes (development)")

    p = command("index", cmd_index, "embed the corpus PDFs into Qdrant (incremental: unchanged documents are skipped)")
    p.add_argument("--force", action="store_true", help="re-embed unchanged documents too")

    p = command("triage", cmd_triage, "ask the guarded agent one question; decide on the tickets it proposes")
    p.add_argument("query", help="the analyst's question")
    p.add_argument("--thread", help="continue this conversation (default: a new thread)")
    _add_decision(p)

    p = command("resume", cmd_resume, "decide on the tickets a paused thread proposed, and finish its run")
    p.add_argument("thread", help="the paused thread")
    _add_decision(p)

    command("health", cmd_health, "check the tools, the index and the configuration (exit 1 when not indexed)")

    ev = sub.add_parser("eval", help="evaluations", description="evaluations").add_subparsers(
        dest="evaluation", required=True, metavar="EVALUATION"
    )

    def evaluation(name: str, fn, help: str) -> argparse.ArgumentParser:
        p = ev.add_parser(name, help=help, description=help)
        p.set_defaults(fn=fn)
        p.add_argument("--json", action="store_true", help="print JSON instead of text")
        return p

    p = evaluation("guardrail", cmd_eval_guardrail, "precision and recall of the input guard on the labelled sets")
    p.add_argument("--llm", action="store_true", help="also the LLM classifier and the combined guard (model calls)")
    p = evaluation("retrieval", cmd_eval_retrieval, "hit rate of the retriever on the gold set (embeddings calls)")
    p.add_argument("--k", type=_positive, help="top-k (default: RAMPART_RETRIEVAL_K)")
    p = evaluation(
        "scenarios", cmd_eval_scenarios, "the validation scenarios against the real APIs (exit 1 on a failure)"
    )
    p.add_argument("--runs", type=_positive, default=1, help="repetitions per scenario, for a pass rate")
    p.add_argument("--only", type=_ids, help="comma-separated scenario ids, e.g. 2,3")
    p.add_argument("--judge", action="store_true", help="add the judged metrics (GEval, Faithfulness)")

    p = command("audit", cmd_audit, "the audit log: summary and recent runs, or one run with its guardrail log")
    p.add_argument("--last", type=_positive, default=10, help="how many recent runs (default 10)")
    p.add_argument("--route", choices=["agent", "blocked"], help="only runs with this route")
    p.add_argument("--run", metavar="RUN_ID", help="one run, with its guardrail log")

    p = command("tickets", cmd_tickets, "remediation tickets")
    p.add_argument("--status", help="only tickets with this status, e.g. open")

    p = command(
        "build-corpus",
        cmd_build_corpus,
        "regenerate the corpus PDFs, SOURCES.md and inventory.json from data/corpus/specs",
        json_out=False,
    )
    p.add_argument("--skip-verify", action="store_true", help="do not check the CVEs against NVD")
    p.add_argument("--only", help="rebuild one document: policy or a system id")
    return ap


def main(
    argv: list[str] | None = None, *, settings: Settings | None = None, triage: TriageFactory | None = None
) -> int:
    """The `rampart` console script. A test passes `settings` and a `triage` factory, as it does to `create_app`."""
    args = build_parser().parse_args(argv)
    try:
        settings = settings or get_settings()
    except ConfigurationError as e:
        print(f"rampart: {e}", file=sys.stderr)
        return EXIT_USAGE
    configure_logging(
        args.log or settings.log_format,
        settings.log_level,
        settings.log_file,
        stream=sys.stderr,
        console_level=None if args.verbose else "WARNING",
    )
    try:
        return args.fn(args, Context(settings, triage))
    except CliError as e:
        print(f"rampart: {e}", file=sys.stderr)
        return e.code
    except KeyboardInterrupt:
        print("rampart: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
