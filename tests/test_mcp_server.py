"""Starts the MCP server over stdio and calls its tools like a real MCP client."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")
import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent


def _call(tool, args=None):
    async def run():
        params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py")])
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()
                if tool == "__list__":
                    return [t.name for t in (await session.list_tools()).tools]
                res = await session.call_tool(tool, args or {})
                return json.loads(res.content[0].text)
    return anyio.run(run)


def test_tools_are_listed():
    assert set(_call("__list__")) == {"list_plants", "get_plant_profile", "find_plants_for_symptom"}


def test_known_plant_profile():
    out = _call("get_plant_profile", {"plant_name": "Tulsi"})
    assert out["found"] and out["plant"] == "tulsi" and "disclaimer" in out


def test_unknown_plant_is_not_invented():
    out = _call("get_plant_profile", {"plant_name": "dragonfruit-xyz"})
    assert out["found"] is False


def test_symptom_search_returns_ranked_matches():
    out = _call("find_plants_for_symptom", {"symptom": "skin rash", "limit": 3})
    assert 1 <= len(out["matches"]) <= 3
    assert out["matches"][0]["score"] >= out["matches"][-1]["score"]
