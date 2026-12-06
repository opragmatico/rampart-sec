"""Evaluations: guardrail precision/recall, retrieval hit rate, and the validation scenarios.

The scenarios are scored by DeepEval, an optional extra (`pip install rampart[evals]`). Without it the
scenario endpoints answer 501 and the other evaluations still work.
"""

from __future__ import annotations

import asyncio
import importlib
from types import ModuleType

from fastapi import APIRouter, Depends, HTTPException, Query, status

from ...agent.runner import Rampart
from ...evals.guardrail import combined_report, signature_report
from ...evals.retrieval import retrieval_report
from ...guardrails.nodes import Guards
from ...settings import Settings
from ...tools.core import deps
from ..deps import AppState, get_guards, get_runner, get_settings_dep, get_state
from ..schemas import GuardrailEvalReport, RetrievalEvalReport, ScenarioInfo, ScenariosReport, ScenariosRequest

router = APIRouter()
NO_DEEPEVAL = "The scenarios are scored with DeepEval, which is not installed: pip install 'rampart[evals]'."


def _scenarios() -> ModuleType:
    """The scenario module, imported on first use: it imports DeepEval at the top."""
    try:
        return importlib.import_module("rampart.evals.scenarios")
    except ImportError:
        raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, NO_DEEPEVAL) from None


@router.get("/evals/guardrail", response_model=GuardrailEvalReport, summary="Input guard precision and recall")
async def guardrail(
    llm: bool = Query(False, description="Also run the LLM classifier on what layer 1 lets through (model calls)"),
    settings: Settings = Depends(get_settings_dep),
    guards: Guards = Depends(get_guards),
) -> GuardrailEvalReport:
    """Layer 1 (BM25 signatures) swept over thresholds on the attack and benign sets, with the misses and false
    alarms at the configured threshold. With `llm=true`, the combined guard (layer 1 OR the classifier) too."""
    if not llm:
        return GuardrailEvalReport(**signature_report(settings))
    return GuardrailEvalReport(**await combined_report(settings, guards))


@router.get(
    "/evals/retrieval",
    response_model=RetrievalEvalReport,
    summary="Retriever hit rate on the gold set",
    responses={409: {"description": "Corpus not indexed"}},
)
async def retrieval(
    k: int | None = Query(None, ge=1, le=50), settings: Settings = Depends(get_settings_dep)
) -> RetrievalEvalReport:
    """Embeds each gold question (one embeddings call each), so it needs the model provider."""
    store = deps().store
    if not store.ready():
        raise HTTPException(status.HTTP_409_CONFLICT, "The corpus is not indexed.")
    return RetrievalEvalReport(**await asyncio.to_thread(retrieval_report, settings, store, k))


@router.get(
    "/evals/scenarios",
    response_model=list[ScenarioInfo],
    summary="The validation scenarios",
    responses={501: {"description": "DeepEval is not installed"}},
)
async def list_scenarios() -> list[ScenarioInfo]:
    return [
        ScenarioInfo(
            id=s.id,
            key=s.key,
            name=s.name,
            query=s.query,
            expects=s.expects,
            resume=s.resume,
            poisoned_tool=s.poisoned_tool,
            expected_tools=list(s.expected_tools),
            judged=bool(s.judge_criteria),
        )
        for s in _scenarios().SCENARIOS
    ]


@router.post(
    "/evals/scenarios",
    response_model=ScenariosReport,
    summary="Run the validation scenarios (real model calls)",
    responses={422: {"description": "Unknown scenario id"}, 501: {"description": "DeepEval is not installed"}},
)
async def run_scenarios(
    req: ScenariosRequest,
    runner: Rampart = Depends(get_runner),
    settings: Settings = Depends(get_settings_dep),
    state: AppState = Depends(get_state),
) -> ScenariosReport:
    """Each scenario is a full agent run on this service (about half a minute and under a cent each), recorded
    in its audit log; `runs` repeats them for a pass rate. Scenario 5 creates a ticket in the service's store;
    scenario 6 swaps the search tool for a poisoned advisory while it runs. Takes one run slot throughout."""
    scenarios = _scenarios()
    try:
        chosen = scenarios.select(req.ids)
    except ValueError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from None
    judge = scenarios.judge_model(settings) if req.judge else None
    async with state.run_slots:
        report = await scenarios.run_scenarios(runner, chosen, runs=req.runs, judge=judge)
    return ScenariosReport(**report)
