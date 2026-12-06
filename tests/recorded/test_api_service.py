"""The service as deployed: the default composition (`open_triage`: the real runner and the in-process tools)
and the MCP endpoint, driven in-process. Tool calls replay HTTP cassettes; nothing here calls a model."""

from __future__ import annotations

import httpx

from rampart.api import create_app
from rampart.tools.core import TOOL_NAMES
from tests.conftest import TEST_TOKEN

MCP_HEADERS = {"Authorization": f"Bearer {TEST_TOKEN}", "Accept": "application/json, text/event-stream"}


async def test_the_service_serves_the_agents_tools_over_rest_and_mcp(settings, auth):
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://rampart.test") as c:
            r = await c.get("/readyz")
            assert r.status_code == 503 and r.json()["runner"] == "open" and r.json()["tools"] == len(TOOL_NAMES)

            listed = [t["name"] for t in (await c.get("/v1/tools", headers=auth)).json()]
            assert tuple(listed) == TOOL_NAMES

            r = await c.post(
                "/v1/tools/get_cve_details", json={"arguments": {"cve_id": "cve-2026-85706"}}, headers=auth
            )
            assert r.status_code == 200, r.text
            env = r.json()["envelope"]
            assert env["status"] == "ok" and env["data"]["cve_id"] == "CVE-2026-85706"
            assert env["data"]["cvss"]["base_score"] == 10.0
            # the tool's own validation answers inside the envelope; the schema's answers as a 422
            r = await c.post("/v1/tools/get_cve_details", json={"arguments": {"cve_id": "not-a-cve"}}, headers=auth)
            assert r.json()["envelope"]["error"]["code"] == "INVALID_INPUT"
            assert (await c.post("/v1/tools/get_cve_details", json={"arguments": {}}, headers=auth)).status_code == 422
            r = await c.post(
                "/v1/tools/query_private_database", json={"arguments": {"query": "Does it run GitLab?"}}, headers=auth
            )
            assert r.json()["envelope"]["error"]["code"] == "CORPUS_EMPTY"

            # the MCP endpoint: the same tools, behind the same token
            tools_list = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
            assert (await c.post("/mcp", json=tools_list)).status_code == 401
            bad = MCP_HEADERS | {"Authorization": "Bearer wrong"}
            assert (await c.post("/mcp", json=tools_list, headers=bad)).status_code == 401
            r = await c.post("/mcp", json=tools_list, headers=MCP_HEADERS)
            assert r.status_code == 200, r.text
            assert tuple(t["name"] for t in r.json()["result"]["tools"]) == TOOL_NAMES
