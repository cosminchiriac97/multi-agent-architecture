"""
Main - Test agenții
"""
import asyncio
import logging
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

class _SuppressSSLCleanup(logging.Filter):
    def filter(self, record):
        return "Fatal error on SSL transport" not in record.getMessage()

logging.getLogger("asyncio").addFilter(_SuppressSSLCleanup())

sys.path.insert(0, str(Path(__file__).parent.parent / "skillab-py" / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from skillab import get_llm
from state import OrchestratorState
from orchestrator import Orchestrator

# Citește config LLM din .env
LLM_PROVIDER = os.getenv("LLM_PROVIDER")

# Alias-uri pentru provideri (gemini -> google, ollama -> local)
_PROVIDER_ALIASES = {
    "gemini": "google",
    "ollama": "local",
}

# Mapping provider -> env var pentru model
_MODEL_ENV_VARS = {
    "google": "GOOGLE_MODEL",
    "anthropic": "ANTHROPIC_MODEL",
    "openai": "OPENAI_MODEL",
    "local": "OLLAMA_MODEL",
}

def _resolve_provider(provider: str | None) -> str | None:
    """Rezolvă alias-uri (gemini -> google)."""
    if not provider:
        return None
    return _PROVIDER_ALIASES.get(provider.lower(), provider.lower())

def _get_model_from_env(provider: str | None) -> str | None:
    """Citește model din env var specific provider-ului."""
    resolved = _resolve_provider(provider)
    if not resolved:
        return None
    env_var = _MODEL_ENV_VARS.get(resolved, f"{resolved.upper()}_MODEL")
    return os.getenv("LLM_MODEL") or os.getenv(env_var)

# Rezolvă provider și model
LLM_PROVIDER = _resolve_provider(os.getenv("LLM_PROVIDER"))
LLM_MODEL = _get_model_from_env(os.getenv("LLM_PROVIDER"))

logging.basicConfig(level=logging.CRITICAL)


def test_orchestrator():
    """Test Orchestrator + RAG."""
    print("\n" + "=" * 50)
    print("TEST: Orchestrator + RAG")
    print("=" * 50)

    # Creează LLM explicit din config
    llm = get_llm(provider=LLM_PROVIDER, model=LLM_MODEL)
    print(f"Using LLM: {LLM_PROVIDER} / {llm.model}")

    orch = Orchestrator(llm=llm)
    app = orch.build_graph()

    queries = [
        "Care e totalul facturilor TechSoft?",
        "Ce contact are DataPro?",
    ]

    for query in queries:
        print(f"\nQuery: {query}")
        result = app.invoke(OrchestratorState(query=query))
        print(f"Status: {result['status']}")
        print(f"Answer: {result['answer'][:200]}...")


def test_history():
    """Test Window History - conversație multi-turn cu persistare în Postgres."""
    import uuid

    print("\n" + "=" * 50)
    print("TEST: Window History (multi-turn)")
    print("=" * 50)

    llm = get_llm(provider=LLM_PROVIDER, model=LLM_MODEL)
    print(f"Using LLM: {LLM_PROVIDER} / {llm.model}")

    orch = Orchestrator(llm=llm)
    app = orch.build_graph()

    session_id = f"test_{uuid.uuid4().hex[:8]}"
    print(f"Session ID: {session_id}\n")

    turns = [
        "Ce limita de credit are DataPro?",
        "Ce limita de credit are Tech Soft?",
        "Care are limita mai mare dintre cele doua de mai sus?",
    ]
#        "Dar câte facturi au în total?",
#        "Compară cu DataPro - care are mai mult?"
    for i, query in enumerate(turns, 1):
        print(f"--- Turn {i} ---")
        print(f"User:      {query}")
        result = app.invoke(OrchestratorState(query=query, session_id=session_id))
        answer = result["answer"]
        history = result.get("history", [])
        print(f"Assistant: {answer[:300]}")
        print(f"Status:    {result['status']}")
        print(f"History in state: {len(history)} mesaje")
        print()



def test_analyst():
    """Test Analyst + NL2SQL."""
    print("\n" + "=" * 50)
    print("TEST: Analyst + NL2SQL")
    print("=" * 50)

    from analyst_agent import AnalystAgent

    # Creează LLM explicit din config
    llm = get_llm(provider=LLM_PROVIDER, model=LLM_MODEL)
    print(f"Using LLM: {LLM_PROVIDER} / {llm.model}")

    DATA_DIR = Path(__file__).parent.parent / "data"

    analyst = AnalystAgent(
        tables_config={
            "achizitii_directe": {
                "schema_path": str(DATA_DIR / "nl2sql_agent" / "schema_achizitii_directe.json"),
                "business_path": str(DATA_DIR / "nl2sql_agent" / "business_achizitii_directe.json"),
            },
            "anunturi_initiere": {
                "schema_path": str(DATA_DIR / "nl2sql_agent" / "schema_anunturi_initiere.json"),
                "business_path": str(DATA_DIR / "nl2sql_agent" / "business_anunturi_initiere.json"),
            },
        },
        llm=llm,
    )

    result = analyst.chat("Care sunt top 5 furnizori după valoare?")
    print(f"Status: {result['status']}")
    print(f"Answer: {result['answer'][:200]}...")


def test_intent_classifier():
    """Test Intent Classifier: sklearn vs LLM."""
    from intent_classifier import compare
    llm = get_llm(provider=LLM_PROVIDER, model=LLM_MODEL)
    compare(llm=llm)


def test_financial_advisor():
    """
    Demonstrează Anthropic prompt caching pe system prompt.

    WITH CACHE:
      Call 1 → cache_created=X tokens  (system prompt scris în cache)
      Call 2 → cache_read=X tokens     (system prompt citit din cache)

    WITHOUT CACHE:
      Fiecare call procesează system prompt de la zero
    """
    import time
    from skillab.llm.providers.anthropic import AnthropicProvider
    from financial_advisor_agent import FinancialAdvisorAgent

    questions = [
        "Ce este un ETF și cum funcționează?",
        "Care sunt riscurile investițiilor în acțiuni individuale?",
        "Cum îmi diversific un portofoliu cu 10.000 EUR?",
    ]

    def run_scenario(label: str, use_cache: bool):
        print(f"\n{'=' * 60}")
        print(f"SCENARIU: {label}")
        print("=" * 60)

        llm = AnthropicProvider(model=LLM_MODEL, verbose_cache=True, use_cache=use_cache, max_tokens=300)
        agent = FinancialAdvisorAgent(llm=llm)
        total_time = 0.0

        for i, question in enumerate(questions, 1):
            print(f"\n[Call {i}] {question}")
            start = time.time()
            answer = agent.chat(question)
            elapsed = time.time() - start
            total_time += elapsed
            print(f"Răspuns: {answer[:150]}...")
            print(f"Timp:    {elapsed:.2f}s")

        print(f"\nTimp total: {total_time:.2f}s")

    run_scenario("CU CACHE (cache_control: ephemeral)", use_cache=True)
    run_scenario("FĂRĂ CACHE", use_cache=False)


if __name__ == "__main__":
    #test_orchestrator()
    #test_analyst()
    #test_history()
    #test_financial_advisor()
    test_intent_classifier()