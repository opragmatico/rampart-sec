"""The Rampart service: a REST API over the guarded triage agent, plus the tools over MCP.

    python -m rampart.api                                # host and port from RAMPART_HOST / RAMPART_PORT
    uvicorn --factory rampart.api.app:create_app

Open endpoints: /healthz, /readyz, /docs, /openapi.json. Everything under /v1 and the MCP endpoint at /mcp
require the bearer token in RAMPART_AUTH_TOKEN. The lifespan opens one agent runner with its in-process tools
(`rampart.triage.open_triage`) and shares it between requests; runs on one thread never overlap, and at most
RAMPART_MAX_CONCURRENT_RUNS agent runs are served at once.
"""

from __future__ import annotations

import time
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from .. import __version__
from ..logging import configure_logging, get_logger
from ..settings import ConfigurationError, Settings, get_settings
from ..tools.core import close_deps
from ..tools.mcp_server import create_mcp_server
from ..triage import open_triage
from .deps import AppState, TriageFactory, require_token, token_matches
from .routers import corpus, evals, guardrails, health, policy, runs, tickets, tools, triage

log = get_logger(__name__)

DESCRIPTION = """Guardrail-protected vulnerability triage.

Ask a triage question and the agent gathers evidence (NVD, EPSS, CISA KEV, vendor advisories, the company's
internal risk assessments and policy), scores urgency, applies the policy and proposes remediation tickets
that an operator approves. Every answer passes an input guard, a tool guard and an output guard, and every
run is written to the audit log.

* **triage**: run a question; approve or decline the tickets a paused run proposed
* **runs**: the audit log
* **tickets**: remediation tickets
* **tools**: the seven triage tools, callable directly
* **corpus**: the indexed documents, ingestion, retrieval
* **guardrails**: probe the deterministic guard layers
* **policy**: the policy's decision table
* **evals**: guardrail precision/recall, retrieval hit rate, the validation scenarios

The same tools are served over MCP at `/mcp` for agents outside Rampart.
"""

TAGS = [
    {"name": "health", "description": "Liveness and readiness (no token)"},
    {"name": "triage", "description": "The guarded agent and the approval of the tickets it proposes"},
    {"name": "runs", "description": "The audit log"},
    {"name": "tickets", "description": "Remediation tickets"},
    {"name": "tools", "description": "The seven triage tools"},
    {"name": "corpus", "description": "The private corpus in Qdrant"},
    {"name": "guardrails", "description": "The deterministic guard layers"},
    {"name": "policy", "description": "The Vulnerability Management Policy as code"},
    {"name": "evals", "description": "Evaluations"},
]


def create_app(
    settings: Settings | None = None, *, triage_factory: TriageFactory | None = None, mount_mcp: bool = True
) -> FastAPI:
    """Build the ASGI application. A test passes a `triage_factory` that opens a scripted runner, and may
    leave out the MCP endpoint."""
    settings = settings or get_settings()
    if not settings.auth_token or not settings.auth_token.get_secret_value():
        raise ConfigurationError("RAMPART_AUTH_TOKEN must be set to run the service.")
    state = AppState(settings, triage_factory or open_triage)
    mcp_server = create_mcp_server() if mount_mcp else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with AsyncExitStack() as stack:
            stack.push_async_callback(close_deps)  # the tool clients a probe may have opened outside the runner
            state.runner = await stack.enter_async_context(state.triage(settings))
            stack.callback(setattr, state, "runner", None)
            if mcp_server is not None:
                await stack.enter_async_context(mcp_server.session_manager.run())
            log.info("service.started", version=__version__, mcp=mcp_server is not None)
            yield
        log.info("service.stopped")

    app = FastAPI(title="Rampart", version=__version__, description=DESCRIPTION, openapi_tags=TAGS, lifespan=lifespan)
    app.state.rampart = state

    @app.middleware("http")
    async def guard_mcp_and_log(request: Request, call_next):
        t0 = time.monotonic()
        # The MCP app is mounted, so it cannot carry a FastAPI dependency: its token is checked here.
        if request.url.path.startswith("/mcp"):
            auth = request.headers.get("authorization", "")
            presented = auth[7:] if auth.lower().startswith("bearer ") else ""
            if not token_matches(presented, settings):
                return JSONResponse({"detail": "unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer"})
        response = await call_next(request)
        if request.url.path not in ("/healthz", "/readyz"):
            log.info(
                "http.request",
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                ms=int((time.monotonic() - t0) * 1000),
            )
        return response

    app.include_router(health.router, tags=["health"])
    protected = [Depends(require_token)]
    for module, tag in (
        (triage, "triage"),
        (runs, "runs"),
        (tickets, "tickets"),
        (tools, "tools"),
        (corpus, "corpus"),
        (guardrails, "guardrails"),
        (policy, "policy"),
        (evals, "evals"),
    ):
        app.include_router(module.router, prefix="/v1", tags=[tag], dependencies=protected)
    if mcp_server is not None:
        app.mount("/", mcp_server.streamable_http_app())  # serves /mcp; mounted last so the API routes win
    return app


def main(host: str | None = None, port: int | None = None, *, reload: bool = False) -> None:
    """`python -m rampart.api` and `rampart serve`: serve on RAMPART_HOST:RAMPART_PORT unless given others."""
    import uvicorn

    settings = get_settings()
    configure_logging(settings.log_format, settings.log_level, settings.log_file)
    if not settings.auth_token or not settings.auth_token.get_secret_value():
        raise SystemExit("RAMPART_AUTH_TOKEN must be set to run the service.")
    uvicorn.run(
        "rampart.api.app:create_app",
        factory=True,
        host=host or settings.host,
        port=port or settings.port,
        reload=reload,
        log_level=settings.log_level.lower(),
    )
