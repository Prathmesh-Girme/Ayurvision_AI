"""AyurVision MCP server.

Exposes the Ayurvedic knowledge base as Model Context Protocol (MCP) tools, so any
MCP client (Claude Desktop, an IDE agent, a custom agent) can look up plants and
symptoms without running the web app. Only data from the knowledge base is returned;
unknown plants are reported as not found instead of being guessed.

Run:  python mcp_server.py            (stdio transport)
"""
import contextlib
import os
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the knowledge base loader uses a relative path

# stdout carries the MCP protocol, so keep import-time prints off it
with contextlib.redirect_stdout(sys.stderr):
    from rag.ayurvedic_kb import AYURVEDIC_KNOWLEDGE_BASE, find_plants_by_symptom

DISCLAIMER = (
    "Educational information only, not medical advice. "
    "Consult a qualified Ayurvedic physician before using any medicinal plant."
)

PROFILE_FIELDS = [
    "scientific_name", "sanskrit_name", "common_name", "rasa", "guna", "virya",
    "vipaka", "dosha_effect", "therapeutic_uses", "important_formulations", "parts_used",
]

mcp = FastMCP("ayurvision")


def _normalise(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _find_key(name: str):
    key = _normalise(name)
    if key in AYURVEDIC_KNOWLEDGE_BASE:
        return key
    for k in AYURVEDIC_KNOWLEDGE_BASE:
        if key and (k in key or key in k):
            return k
    return None


@mcp.tool()
def list_plants() -> dict:
    """List the medicinal plants that have profiles in the knowledge base."""
    return {"plants": sorted(AYURVEDIC_KNOWLEDGE_BASE), "disclaimer": DISCLAIMER}


@mcp.tool()
def get_plant_profile(plant_name: str) -> dict:
    """Get the Ayurvedic profile of a plant (rasa, guna, virya, vipaka, doshas, uses,
    formulations). Returns found=false when the plant is not in the knowledge base."""
    key = _find_key(plant_name)
    if key is None:
        return {
            "found": False,
            "message": f"'{plant_name}' is not in the knowledge base.",
            "available_plants": sorted(AYURVEDIC_KNOWLEDGE_BASE),
        }
    data = AYURVEDIC_KNOWLEDGE_BASE[key]
    profile = {f: data[f] for f in PROFILE_FIELDS if f in data}
    return {"found": True, "plant": key, "profile": profile, "disclaimer": DISCLAIMER}


@mcp.tool()
def find_plants_for_symptom(symptom: str, limit: int = 5) -> dict:
    """Find plants traditionally associated with a symptom or health query,
    ranked by relevance (for example 'cough', 'skin rash', 'fever')."""
    limit = max(1, min(limit, 10))
    matches = find_plants_by_symptom(symptom)[:limit]
    return {
        "query": symptom,
        "matches": [
            {
                "plant": m["plant_key"],
                "common_name": m["common_name"],
                "scientific_name": m["scientific_name"],
                "score": m["score"],
                "therapeutic_uses": m["data"].get("therapeutic_uses", []),
            }
            for m in matches
        ],
        "disclaimer": DISCLAIMER,
    }


if __name__ == "__main__":
    mcp.run()
