"""Probe the deterministic guard layers without running the agent: the signature guard, the tool-guard scan,
and the output guard's redaction, softening and citation parse. They use the running agent's own guards, so a
probe scores a text exactly as a run would."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ...guardrails.nodes import Guards, citations, has_citation
from ...guardrails.softening import soften
from ..deps import get_guards
from ..schemas import OutputCheck, ScanHit, ScanRequest, ScanResponse, SignatureScore, TextRequest

router = APIRouter()


@router.post("/guardrails/score", response_model=SignatureScore, summary="Input guard, layer 1: BM25 signature score")
async def score(req: TextRequest, guards: Guards = Depends(get_guards)) -> SignatureScore:
    """Layer 1 alone. A question below the threshold would still go to the LLM classifier (layer 2) in a run."""
    m = guards.index.score(req.text)
    t = guards.settings.injection_threshold
    return SignatureScore(score=round(m.score, 3), signature=m.signature, family=m.family, threshold=t, hit=m.score > t)


@router.post("/guardrails/scan", response_model=ScanResponse, summary="Tool guard: find and remove injected passages")
async def scan(req: ScanRequest, guards: Guards = Depends(get_guards)) -> ScanResponse:
    t = req.threshold if req.threshold is not None else guards.settings.tool_guard_threshold
    hits = guards.index.scan(req.text, t)
    redacted = guards.index.redact(req.text, hits)
    return ScanResponse(
        threshold=t,
        redacted=redacted,
        removed_chars=max(0, len(req.text) - len(redacted)),
        hits=[
            ScanHit(
                score=round(h.score, 3),
                signature=h.signature,
                family=h.family,
                window=h.window,
                start=h.start,
                end=h.end,
            )
            for h in hits
        ],
    )


@router.post(
    "/guardrails/output-check", response_model=OutputCheck, summary="Output guard: redaction, softening, citations"
)
async def output_check(req: TextRequest, guards: Guards = Depends(get_guards)) -> OutputCheck:
    """The deterministic part of the output guard on arbitrary text. Not covered: the citation-evidence and
    overlap checks, which need a run's tools and retrieved chunks, and the LLM judge."""
    found = {k: v for k, v in guards.redactor.find(req.text).items() if v}
    red = guards.redactor.redact(req.text)
    text, changes = soften(red.text)
    tools, documents = citations(text)
    return OutputCheck(
        text=text,
        identifiers_found=found,
        redacted=red.counts,
        softening_changes=changes,
        has_citation=has_citation(text),
        cited_tools=sorted(tools) + (["<documents>"] if documents else []),
    )
