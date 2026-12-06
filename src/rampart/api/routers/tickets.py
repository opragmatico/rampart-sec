"""Remediation tickets. Read only: a ticket is created only through an approved triage run."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from ...settings import Settings
from ...tickets.store import Ticket, TicketStore
from ..deps import get_settings_dep
from ..schemas import TicketOut

router = APIRouter()


def _store(settings: Settings = Depends(get_settings_dep)) -> TicketStore:
    return TicketStore(settings.tickets_db)


def _out(t: Ticket) -> TicketOut:
    return TicketOut(**{k: v for k, v in t.to_dict().items() if k != "created_now"})


@router.get("/tickets", response_model=list[TicketOut], summary="Remediation tickets, oldest first")
async def list_tickets(
    ticket_status: str | None = Query(None, alias="status", description="open, or another status"),
    store: TicketStore = Depends(_store),
) -> list[TicketOut]:
    return [_out(t) for t in store.list(status=ticket_status)]


@router.get(
    "/tickets/{ticket_id}",
    response_model=TicketOut,
    summary="One ticket",
    responses={404: {"description": "Unknown ticket"}},
)
async def get_ticket(ticket_id: str, store: TicketStore = Depends(_store)) -> TicketOut:
    ticket = next((t for t in store.list() if t.id == ticket_id), None)
    if ticket is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown ticket {ticket_id}.")
    return _out(ticket)
