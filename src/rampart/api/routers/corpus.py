"""The private corpus in Qdrant: what is indexed, the ingestion job, raw retrieval."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, status

from ...rag.ingest import ingest
from ...settings import Settings
from ...tools.core import deps
from ..deps import get_settings_dep
from ..schemas import CorpusStatus, IndexReport, IndexRequest, SearchHit, SearchRequest, SearchResponse

router = APIRouter()
_ingesting = asyncio.Lock()  # one ingestion at a time: two would race on the same documents


@router.get("/corpus", response_model=CorpusStatus, summary="What is indexed")
async def corpus_status() -> CorpusStatus:
    d = deps()
    store = d.store
    indexed = store.ready()
    return CorpusStatus(
        indexed=indexed,
        qdrant_mode=store.mode,
        points=store.count() if indexed else 0,
        systems=store.systems(),
        subjects=store.subjects(),
        documents=store.documents(),
        inventory={
            k: {f: v.get(f) for f in ("name", "exposure", "data_classification", "owner_team")}
            for k, v in d.inventory.items()
        },
    )


@router.post(
    "/corpus/index",
    response_model=IndexReport,
    summary="Ingest the corpus PDFs (incremental, idempotent)",
    responses={
        404: {"description": "No PDFs in the corpus directory"},
        409: {"description": "An ingestion is already running"},
        502: {"description": "Embeddings or the vector store unavailable"},
    },
)
async def index(req: IndexRequest, settings: Settings = Depends(get_settings_dep)) -> IndexReport:
    """Documents whose content hash is already stored are skipped, so a repeated call embeds nothing; a changed
    document is re-embedded alone. Runs in a worker thread; expect a few seconds per changed document."""
    if _ingesting.locked():
        raise HTTPException(status.HTTP_409_CONFLICT, "An ingestion is already running.")
    async with _ingesting:
        try:
            report = await asyncio.to_thread(ingest, settings, deps().store, req.force)
        except FileNotFoundError as e:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from None
        except Exception as e:  # noqa: BLE001 - reported as an upstream failure
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"ingestion failed: {type(e).__name__}: {e}") from None
    return IndexReport(**report.as_dict())


@router.post(
    "/corpus/search",
    response_model=SearchResponse,
    summary="Retrieve chunks (no model answer)",
    responses={409: {"description": "Corpus not indexed"}, 422: {"description": "Unknown system"}},
)
async def search(req: SearchRequest) -> SearchResponse:
    store = deps().store
    if not store.ready():
        raise HTTPException(status.HTTP_409_CONFLICT, "The corpus is not indexed.")
    subjects = store.subjects()
    if req.system and req.system not in subjects:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Unknown system '{req.system}'. Valid: {subjects}")
    hits = await asyncio.to_thread(store.search, req.query, req.k, req.system)
    return SearchResponse(
        query=req.query,
        system=req.system,
        hits=[
            SearchHit(
                chunk_id=h.chunk_id,
                doc=h.doc,
                title=h.title,
                system=h.system,
                page=h.page,
                score=round(h.score, 4),
                text=h.text,
            )
            for h in hits
        ],
    )
