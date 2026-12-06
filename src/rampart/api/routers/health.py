"""Liveness and readiness. Open endpoints (no token)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ... import __version__
from ...tools.core import deps
from ..deps import AppState, get_state
from ..schemas import Health, Readiness

router = APIRouter()


@router.get("/healthz", response_model=Health, summary="Liveness")
async def healthz() -> Health:
    return Health(status="ok", version=__version__)


@router.get(
    "/readyz",
    response_model=Readiness,
    summary="Readiness",
    responses={503: {"model": Readiness, "description": "Corpus not indexed, or the runner not open"}},
)
async def readyz(state: AppState = Depends(get_state)):
    """503 until the corpus is indexed and the agent runner is open: an unindexed service would answer every
    document question with CORPUS_EMPTY."""
    try:
        store = deps().store
        indexed = store.ready()
        points, mode = (store.count() if indexed else 0), store.mode
        detail = None if indexed else "corpus not indexed (POST /v1/corpus/index)"
    except Exception as e:  # noqa: BLE001 - readiness reports a broken store, it does not raise
        indexed, points, mode, detail = False, 0, None, f"corpus store unavailable: {type(e).__name__}"
    runner = state.runner
    if runner is None and detail is None:
        detail = "agent runner not open"
    ready = indexed and runner is not None
    body = Readiness(
        status="ready" if ready else "not_ready",
        version=__version__,
        qdrant_mode=mode,
        indexed_points=points,
        tools=len(runner.tools) if runner else 0,
        runner="open" if runner else "closed",
        detail=detail,
    )
    return JSONResponse(body.model_dump(), status_code=200 if ready else 503)
