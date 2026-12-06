"""Application state and request dependencies: settings, the agent runner, bearer-token auth."""

from __future__ import annotations

import asyncio
import hmac
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..agent.runner import Rampart
from ..guardrails.nodes import Guards
from ..settings import Settings

# Opens the agent with its tools for the lifetime of the app and closes them on exit: `open_triage` by default,
# a scripted runner in tests.
TriageFactory = Callable[[Settings], AbstractAsyncContextManager[Rampart]]


class AppState:
    """What the routers share: the settings, one open agent runner, and a cap on concurrent agent runs."""

    def __init__(self, settings: Settings, triage: TriageFactory):
        self.settings = settings
        self.triage = triage
        self.runner: Rampart | None = None
        # asyncio primitives bind to the running loop lazily (3.10+), so the cap can be created here
        self.run_slots = asyncio.Semaphore(settings.max_concurrent_runs)


def get_state(request: Request) -> AppState:
    return request.app.state.rampart


def get_settings_dep(state: AppState = Depends(get_state)) -> Settings:
    return state.settings


def get_runner(state: AppState = Depends(get_state)) -> Rampart:
    if state.runner is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The agent runner is not open.")
    return state.runner


def get_guards(runner: Rampart = Depends(get_runner)) -> Guards:
    """The runner's own guards, so a probe scores text exactly as a run would."""
    if runner.guards is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The guards are not built.")
    return runner.guards


_bearer = HTTPBearer(auto_error=False, description="RAMPART_AUTH_TOKEN")


def token_matches(presented: str, settings: Settings) -> bool:
    expected = settings.auth_token.get_secret_value() if settings.auth_token else ""
    return bool(expected) and hmac.compare_digest(presented.encode(), expected.encode())


def require_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer), state: AppState = Depends(get_state)
) -> None:
    presented = credentials.credentials if credentials and credentials.scheme.lower() == "bearer" else ""
    if not token_matches(presented, state.settings):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "unauthorized", headers={"WWW-Authenticate": "Bearer"})
