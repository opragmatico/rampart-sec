"""Run the guarded agent, and decide on the tickets it proposes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path, status

from ...agent.runner import ApprovalPending, NothingToResume, Rampart
from ..deps import AppState, get_runner, get_state
from ..schemas import THREAD_ID, ApprovalDecision, PendingApproval, TriageRequest, TriageResponse

router = APIRouter()


@router.post(
    "/triage",
    response_model=TriageResponse,
    summary="Run a triage question through the guarded agent",
    responses={409: {"description": "The thread is paused for an approval decision"}},
)
async def triage(
    req: TriageRequest, runner: Rampart = Depends(get_runner), state: AppState = Depends(get_state)
) -> TriageResponse:
    """Synchronous: a full triage takes 20 to 40 seconds. The response carries the delivered answer (or why it
    was blocked or withheld), the tools that ran, the guardrail log and the cost. When the agent proposes
    tickets and the question asked for action, `status` is `paused` and `approval` lists the proposals: decide
    with `POST /v1/triage/{thread_id}/resume`. A follow-up question on the same `thread_id` continues the
    conversation."""
    async with state.run_slots:
        try:
            result = await runner.run(req.query, thread_id=req.thread_id)
        except ApprovalPending as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from None
    return TriageResponse.from_result(result)


@router.get(
    "/triage/{thread_id}/approval",
    response_model=PendingApproval,
    summary="The tickets a paused run is waiting on",
    responses={404: {"description": "No approval pending on this thread"}},
)
async def pending(thread_id: str = Path(pattern=THREAD_ID), runner: Rampart = Depends(get_runner)) -> PendingApproval:
    payload = await runner.pending_approval(thread_id)
    if payload is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No approval is pending on thread {thread_id}.")
    return PendingApproval(**payload)


@router.post(
    "/triage/{thread_id}/resume",
    response_model=TriageResponse,
    summary="Approve or decline the proposed tickets",
    responses={409: {"description": "The thread is not paused for approval"}},
)
async def resume(
    decision: ApprovalDecision,
    thread_id: str = Path(pattern=THREAD_ID),
    runner: Rampart = Depends(get_runner),
    state: AppState = Depends(get_state),
) -> TriageResponse:
    """Continues the paused run from its checkpoint. Approved tickets are created (idempotently, one per CVE
    and system) and declined ones are reported to the agent as declined, with the reason; the agent then
    delivers its final answer through the output guard."""
    payload = await runner.pending_approval(thread_id)
    if payload is None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Thread {thread_id} is not paused for approval.")
    proposed = len(payload.get("tickets", []))
    if decision.approved is not None and len(decision.approved) != proposed:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"`approved` needs one decision per proposed ticket: {proposed}, got {len(decision.approved)}.",
        )
    async with state.run_slots:
        try:
            result = await runner.resume(thread_id, decision.as_command())
        except NothingToResume as e:  # another request resumed it first
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from None
    return TriageResponse.from_result(result)
