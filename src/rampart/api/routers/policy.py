"""The Vulnerability Management Policy's decision table, as an endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from ...policy import apply
from ..schemas import PolicyRequest, PolicyResponse

router = APIRouter()


@router.post(
    "/policy/evaluate", response_model=PolicyResponse, summary="Severity, priority and due date under the policy"
)
async def evaluate(req: PolicyRequest) -> PolicyResponse:
    """A pure function of the evidence: the same rules `assess_urgency` applies to each affected system."""
    out = apply(
        cvss=req.cvss,
        epss=req.epss,
        in_kev=req.in_kev,
        kev_due_date=req.kev_due_date,
        exposure=req.exposure,
        data_classification=req.data_classification,
        today=req.today,
    )
    return PolicyResponse(**out.as_dict())
