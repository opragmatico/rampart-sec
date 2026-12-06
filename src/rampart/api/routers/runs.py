"""The audit log: one row per run."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from ...audit import AuditStore
from ...settings import Settings
from ..deps import get_settings_dep
from ..schemas import AuditSummary, RunDetail, RunRow

router = APIRouter()


def _store(settings: Settings = Depends(get_settings_dep)) -> AuditStore:
    return AuditStore(settings.audit_db)


@router.get("/runs", response_model=list[RunRow], summary="Recent runs, newest first")
async def list_runs(
    limit: int = Query(20, ge=1, le=500),
    route: str | None = Query(None, pattern="^(agent|blocked)$"),
    store: AuditStore = Depends(_store),
) -> list[RunRow]:
    return [RunRow(**row) for row in store.recent(limit=limit, route=route)]


@router.get("/runs/summary", response_model=AuditSummary, summary="Programme-level numbers")
async def summary(store: AuditStore = Depends(_store)) -> AuditSummary:
    """How many runs were blocked and by which layer, how often the output guard withheld, cost, tokens, and
    the mean latency per graph node."""
    return AuditSummary(**store.summary())


@router.get(
    "/runs/{run_id}",
    response_model=RunDetail,
    summary="One run, with its guardrail log",
    responses={404: {"description": "Unknown run"}},
)
async def get_run(run_id: str, store: AuditStore = Depends(_store)) -> RunDetail:
    row = store.get(run_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown run {run_id}.")
    return RunDetail(**row)
