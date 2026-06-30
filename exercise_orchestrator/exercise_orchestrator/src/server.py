"""
MCP stdio server — expune Orchestrator și AnalystAgent ca tools MCP.

Tools disponibile:
  - orchestrator_query  : întrebare RAG cu memorie de conversație
  - analyst_query       : analiză date structurate (NL2SQL + join/filter)
"""
import asyncio
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Path setup identic cu main.py
sys.path.insert(0, str(Path(__file__).parent.parent / "skillab-py" / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

import mcp.types as types
from mcp.server.lowlevel import NotificationOptions, Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server

from skillab import get_llm
from state import OrchestratorState
from orchestrator import Orchestrator
from analyst_agent import AnalystAgent
from guardrails import (
    validate_orchestrator_input,
    validate_analyst_input,
    validate_ping_input,
)

# ── Config ────────────────────────────────────────────────────────────────────

_PROVIDER_ALIASES = {"gemini": "google", "ollama": "local"}
_MODEL_ENV_VARS = {
    "google": "GOOGLE_MODEL",
    "anthropic": "ANTHROPIC_MODEL",
    "openai": "OPENAI_MODEL",
    "local": "OLLAMA_MODEL",
}

def _resolve_provider(provider: str | None) -> str | None:
    if not provider:
        return None
    return _PROVIDER_ALIASES.get(provider.lower(), provider.lower())

def _get_model(provider: str | None) -> str | None:
    resolved = _resolve_provider(provider)
    if not resolved:
        return None
    env_var = _MODEL_ENV_VARS.get(resolved, f"{resolved.upper()}_MODEL")
    return os.getenv("LLM_MODEL") or os.getenv(env_var)

LLM_PROVIDER = _resolve_provider(os.getenv("LLM_PROVIDER"))
LLM_MODEL = _get_model(os.getenv("LLM_PROVIDER"))

DATA_DIR = Path(__file__).parent.parent / "data"

TABLES_CONFIG = {
    "achizitii_directe": {
        "schema_path": str(DATA_DIR / "nl2sql_agent" / "schema_achizitii_directe.json"),
        "business_path": str(DATA_DIR / "nl2sql_agent" / "business_achizitii_directe.json"),
    },
    "anunturi_initiere": {
        "schema_path": str(DATA_DIR / "nl2sql_agent" / "schema_anunturi_initiere.json"),
        "business_path": str(DATA_DIR / "nl2sql_agent" / "business_anunturi_initiere.json"),
    },
}

# ── Lazy-init agenți (inițializați la primul apel) ───────────────────────────

_llm = None
_orchestrator_graph = None
_analyst: AnalystAgent | None = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_llm(provider=LLM_PROVIDER, model=LLM_MODEL)
    return _llm


def _get_orchestrator():
    global _orchestrator_graph
    if _orchestrator_graph is None:
        orch = Orchestrator(llm=_get_llm())
        _orchestrator_graph = orch.build_graph()
    return _orchestrator_graph


def _get_analyst():
    global _analyst
    if _analyst is None:
        _analyst = AnalystAgent(tables_config=TABLES_CONFIG, llm=_get_llm())
    return _analyst


# ── MCP Server ────────────────────────────────────────────────────────────────

server = Server("multi-agent-server")


@server.list_tools()
async def list_tools():
    return [
        types.Tool(
            name="orchestrator_query",
            description=(
                "Răspunde la întrebări folosind RAG pe documente. "
                "Orchestratorul coordonează un RAG Agent și evaluează calitatea contextului "
                "înainte de a genera un răspuns. Suportă conversații multi-turn via session_id."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Întrebarea utilizatorului",
                    },
                    "session_id": {
                        "type": "string",
                        "description": "ID sesiune pentru memorie multi-turn (opțional, default='default')",
                    },
                },
                "required": ["query"],
            },
        ),
        types.Tool(
            name="ping",
            description="Tool de test — returnează 'pong' imediat, fără a inițializa agenții.",
            inputSchema={
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "Mesaj opțional de test (default: 'ping')",
                    }
                },
            },
        ),
        types.Tool(
            name="analyst_query",
            description=(
                "Analizează date structurate din baza de date folosind NL2SQL. "
                "Agentul creează un plan, execută query-uri SQL și aplică operații "
                "(join, filter) pentru a răspunde la întrebări analitice complexe."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Întrebarea analitică (ex: 'Care sunt top 5 furnizori după valoare?')",
                    },
                },
                "required": ["question"],
            },
        ),
    ]


def _blocked(reason: str) -> list[types.TextContent]:
    return [types.TextContent(type="text", text=f"[BLOCKED] {reason}")]


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "ping":
        result = validate_ping_input(arguments)
        if not result.valid:
            return _blocked(result.error)
        msg = arguments.get("message", "ping")
        return [types.TextContent(type="text", text=f"pong — ai trimis: '{msg}'")]

    if name == "orchestrator_query":
        result = validate_orchestrator_input(arguments, llm=_get_llm())
        if not result.valid:
            return _blocked(result.error)

        query = arguments["query"].strip()
        session_id = arguments.get("session_id", "default")

        graph = _get_orchestrator()
        result = await graph.ainvoke(OrchestratorState(query=query, session_id=session_id))

        answer = result.get("answer", "Nu am găsit un răspuns.")
        status = result.get("status", "unknown")
        text = f"[status: {status}]\n\n{answer}"
        return [types.TextContent(type="text", text=text)]

    if name == "analyst_query":
        result = validate_analyst_input(arguments, llm=_get_llm())
        if not result.valid:
            return _blocked(result.error)

        question = arguments["question"].strip()

        analyst = _get_analyst()
        result = await analyst.achat(question)

        answer = result.get("answer", "Nu am putut analiza datele.")
        status = result.get("status", "unknown")
        text = f"[status: {status}]\n\n{answer}"
        return [types.TextContent(type="text", text=text)]

    raise ValueError(f"Tool necunoscut: {name}")


# ── Entrypoint ────────────────────────────────────────────────────────────────

async def main():
    async with stdio_server() as (read, write):
        await server.run(
            read,
            write,
            InitializationOptions(
                server_name="multi-agent-server",
                server_version="1.0.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


if __name__ == "__main__":
    # Preîncarcă modelul de embedding înainte de event loop ca să nu se blocheze
    # în thread executor la primul request (problemă cunoscută pe Windows cu torch)
    from rag_service import get_embedding_model
    get_embedding_model()

    asyncio.run(main())
