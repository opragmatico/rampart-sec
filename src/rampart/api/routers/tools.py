"""The seven triage tools, listed and callable directly: the same in-process tools the agent calls."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, status
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from ...agent.runner import Rampart
from ...tools.core import SIDE_EFFECT_TOOLS
from ..deps import get_runner
from ..schemas import ToolCallRequest, ToolCallResponse, ToolInfo

router = APIRouter()


def _tool(runner: Rampart, name: str) -> BaseTool:
    tool = next((t for t in runner.tools if t.name == name), None)
    if tool is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"Unknown tool {name}. Available: {[t.name for t in runner.tools]}"
        )
    return tool


@router.get("/tools", response_model=list[ToolInfo], summary="The tools the agent can call")
async def list_tools(runner: Rampart = Depends(get_runner)) -> list[ToolInfo]:
    return [
        ToolInfo(
            name=t.name,
            description=t.description or "",
            parameters=dict(t.args or {}),
            side_effect=t.name in SIDE_EFFECT_TOOLS,
        )
        for t in runner.tools
    ]


@router.post(
    "/tools/{name}",
    response_model=ToolCallResponse,
    summary="Call one tool",
    responses={
        403: {"description": "A side-effecting tool: only reachable through an approved triage run"},
        404: {"description": "Unknown tool"},
        422: {"description": "Arguments rejected by the tool's schema"},
    },
)
async def call_tool(name: str, req: ToolCallRequest, runner: Rampart = Depends(get_runner)) -> ToolCallResponse:
    """Errors a tool detects come back inside its envelope (`status: error`, with a code such as INVALID_INPUT,
    NOT_FOUND or CORPUS_EMPTY); arguments that do not fit the tool's schema are a 422."""
    if name in SIDE_EFFECT_TOOLS:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, f"{name} has a side effect and is only reachable through an approved triage run."
        )
    tool = _tool(runner, name)
    try:
        result = await tool.ainvoke(req.arguments)
    except ValidationError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, json.loads(e.json())) from None
    except Exception as e:  # noqa: BLE001 - a tool that raised is reported, the request does not fail
        return ToolCallResponse(tool=name, is_error=True, content=f"{type(e).__name__}: {e}")
    text = result if isinstance(result, str) else json.dumps(result, default=str)
    try:
        env = json.loads(text)
    except ValueError:
        env = None
    if isinstance(env, dict) and "status" in env:
        return ToolCallResponse(tool=name, is_error=False, envelope=env)
    return ToolCallResponse(tool=name, is_error=True, content=text)
