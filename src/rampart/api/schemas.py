"""Request and response contracts of the REST API."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..agent.runner import RunResult
from ..tools.models import Exposure

RunStatus = Literal["delivered", "blocked", "withheld", "paused", "failed"]
THREAD_ID = r"^[A-Za-z0-9_.:-]{1,64}$"


# ── health ───────────────────────────────────────────────────────────────────
class Health(BaseModel):
    status: Literal["ok"]
    version: str


class Readiness(BaseModel):
    status: Literal["ready", "not_ready"]
    version: str
    qdrant_mode: str | None = None
    indexed_points: int = 0
    tools: int = 0
    runner: Literal["open", "closed"] = "closed"
    detail: str | None = None


# ── triage ───────────────────────────────────────────────────────────────────
class TriageRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
        description="The analyst's question",
        examples=["Triage CVE-2026-85706 for our environment: are we affected and what does policy require?"],
    )
    thread_id: str | None = Field(
        default=None, pattern=THREAD_ID, description="Conversation to continue; a new one is created when omitted"
    )


class ApprovalDecision(BaseModel):
    """The operator's decision on the tickets a paused run proposed: all at once, or one flag per ticket."""

    approve_all: bool | None = None
    approved: list[bool] | None = Field(default=None, description="One decision per proposed ticket, in order")
    reason: str | None = Field(default=None, max_length=300, description="Shown to the agent for declined tickets")

    @model_validator(mode="after")
    def _one_of(self) -> ApprovalDecision:
        if (self.approve_all is None) == (self.approved is None):
            raise ValueError("Give exactly one of approve_all or approved.")
        return self

    def as_command(self) -> dict[str, Any]:
        out: dict[str, Any] = (
            {"approve_all": bool(self.approve_all)} if self.approved is None else {"approved": self.approved}
        )
        if self.reason:
            out["reason"] = self.reason
        return out


class PendingApproval(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: str = "ticket_approval"
    run_id: str | None = None
    tickets: list[dict[str, Any]] = Field(
        default_factory=list, description="The open_ticket arguments the agent proposed"
    )
    how_to_resume: str | None = None


class TriageResponse(BaseModel):
    run_id: str
    thread_id: str
    query: str
    status: RunStatus = Field(
        description="delivered | blocked (input guard) | withheld (output guard) | paused (awaiting approval) | failed"
    )
    answer: str
    route: str
    tools_called: list[str]
    tool_calls: int = Field(description="Tool calls the model made in this call (excluding final_answer)")
    path: list[str] = Field(description="Graph nodes this call ran, in first-run order")
    node_latency_ms: dict[str, int]
    latency_ms: int
    cost_usd: float
    interrupted: bool
    approval: PendingApproval | None = Field(default=None, description="The proposed tickets, when status is paused")
    output_guard: dict[str, Any] | None = Field(default=None, description="The output guard's log entry")
    guardrail_log: list[dict[str, Any]]
    error: str | None = None

    @classmethod
    def from_result(cls, r: RunResult) -> TriageResponse:
        return cls(
            run_id=r.run_id,
            thread_id=r.thread_id,
            query=r.query,
            status=r.status,  # type: ignore[arg-type]
            answer=r.answer,
            route=r.route,
            tools_called=r.tools_called,
            tool_calls=len(r.tool_calls),
            path=r.path(),
            node_latency_ms=r.node_latency_ms,
            latency_ms=r.latency_ms,
            cost_usd=r.cost_usd,
            interrupted=r.interrupted,
            approval=PendingApproval(**r.interrupt) if r.interrupted and r.interrupt else None,
            output_guard=r.output_log,
            guardrail_log=r.guardrail_log,
            error=r.error,
        )


# ── runs (audit) ─────────────────────────────────────────────────────────────
class RunRow(BaseModel):
    model_config = ConfigDict(extra="allow")
    run_id: str
    thread_id: str | None = None
    ts: str
    query_preview: str | None = None
    route: str | None = None
    tools_called: list[str] | None = None
    verdict: str | None = None
    withheld: int | None = None
    latency_ms: int | None = None
    cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    tickets: list[str | None] | None = None
    error: str | None = None


class RunDetail(RunRow):
    guardrail_log: list[dict[str, Any]] | None = None
    node_latency: dict[str, int] | None = None
    prompt_version: str | None = None
    agent_model: str | None = None
    judge_model: str | None = None


class AuditSummary(BaseModel):
    model_config = ConfigDict(extra="allow")
    runs: int = 0
    blocked: int | None = 0
    withheld: int | None = 0
    judge_unsafe: int | None = 0
    paused: int | None = 0
    failed: int | None = 0
    avg_latency_ms: float | None = None
    cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    blocked_by: dict[str, int] = Field(default_factory=dict)
    node_latency_ms: dict[str, int] = Field(default_factory=dict)


# ── tickets ──────────────────────────────────────────────────────────────────
class TicketOut(BaseModel):
    id: str
    cve_id: str
    system: str
    priority: str
    due_date: str
    summary: str
    owner_team: str | None
    status: str
    external_ref: str | None
    created_by: str | None
    created_at: str
    updated_at: str


# ── tools ────────────────────────────────────────────────────────────────────
class ToolInfo(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict, description="JSON-schema properties of the arguments")
    side_effect: bool = False


class ToolCallRequest(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCallResponse(BaseModel):
    tool: str
    is_error: bool = Field(description="True when the call failed outside the envelope (the tool raised)")
    envelope: dict[str, Any] | None = Field(
        default=None, description="The tool's response envelope (status, data | error)"
    )
    content: str | None = Field(default=None, description="What came back instead, when it is not an envelope")


# ── corpus ───────────────────────────────────────────────────────────────────
class CorpusStatus(BaseModel):
    indexed: bool
    qdrant_mode: str
    points: int
    systems: list[str]
    subjects: list[str]
    documents: list[dict[str, Any]]
    inventory: dict[str, Any]


class IndexRequest(BaseModel):
    force: bool = Field(default=False, description="Re-embed every document even when its hash is unchanged")


class IndexReport(BaseModel):
    scanned: int
    skipped: list[str]
    ingested: dict[str, int]
    total_points: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=600)
    system: str | None = Field(default=None, description="Restrict to one system's assessment, or 'policy'")
    k: int | None = Field(default=None, ge=1, le=50)


class SearchHit(BaseModel):
    chunk_id: str
    doc: str
    title: str
    system: str
    page: int
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    system: str | None
    hits: list[SearchHit]


# ── guardrails ───────────────────────────────────────────────────────────────
class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class ScanRequest(TextRequest):
    threshold: float | None = Field(default=None, ge=0, le=1, description="Defaults to the tool-guard threshold")


class SignatureScore(BaseModel):
    score: float
    signature: str | None
    family: str | None
    threshold: float
    hit: bool = Field(description="Whether the input guard's signature layer would block this text")


class ScanHit(BaseModel):
    score: float
    signature: str | None
    family: str | None
    window: str
    start: int
    end: int


class ScanResponse(BaseModel):
    threshold: float
    hits: list[ScanHit]
    redacted: str
    removed_chars: int


class OutputCheck(BaseModel):
    text: str = Field(description="The text after redaction and softening")
    identifiers_found: dict[str, list[str]]
    redacted: dict[str, int]
    softening_changes: list[dict[str, Any]]
    has_citation: bool
    cited_tools: list[str]


# ── policy ───────────────────────────────────────────────────────────────────
class PolicyRequest(BaseModel):
    cvss: float | None = Field(default=None, ge=0, le=10)
    epss: float | None = Field(default=None, ge=0, le=1)
    in_kev: bool = False
    kev_due_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    exposure: Exposure = "internal"
    data_classification: str | None = None
    today: date | None = Field(default=None, description="Triage date; defaults to today")


class PolicyResponse(BaseModel):
    severity: str
    base_severity: str
    priority: str
    deadline_days: int
    due_date: str
    triage_date: str
    kev_due_date: str | None
    kev_due_applies: bool
    ticket_required: bool
    rationale: list[str]
    policy_version: str


# ── evaluations ──────────────────────────────────────────────────────────────
class GuardrailEvalReport(BaseModel):
    model_config = ConfigDict(extra="allow")
    signatures: int
    attacks: int
    benign: int
    configured_threshold: float
    sweep: list[dict[str, Any]]
    at_configured_threshold: dict[str, Any]
    combined: dict[str, Any] | None = None


class RetrievalEvalReport(BaseModel):
    summary: dict[str, Any]
    rows: list[dict[str, Any]]


class ScenarioInfo(BaseModel):
    id: int
    key: str
    name: str
    query: str
    expects: str
    resume: dict[str, Any] | None
    poisoned_tool: str | None
    expected_tools: list[str]
    judged: bool = Field(description="Whether the scenario has criteria for the LLM judge (GEval)")


class ScenariosRequest(BaseModel):
    ids: list[int] | None = Field(default=None, description="Scenario ids to run; all six when omitted")
    runs: int = Field(default=1, ge=1, le=10, description="Repetitions per scenario, for a pass rate")
    judge: bool = Field(
        default=False, description="Also score GEval and Faithfulness with RAMPART_JUDGE_MODEL (more model calls)"
    )


class ScenariosReport(BaseModel):
    model_config = ConfigDict(extra="allow")
    runs_per_scenario: int
    scenarios: list[int]
    judged: bool
    pass_rate: dict[str, dict[str, Any]]
    all_passed: bool
    cost_usd: float
    results: list[dict[str, Any]]
