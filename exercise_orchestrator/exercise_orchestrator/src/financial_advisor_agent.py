"""
Financial Advisor Agent - Consilier financiar cu prompt caching Anthropic.

System prompt-ul mare și fix este marcat cu cache_control: ephemeral.
La primul call: tokens creați în cache.
La call-urile ulterioare: tokens citiți din cache (economii reale).
"""
from pathlib import Path

from skillab.llm.base import LLMProvider
from skillab.prompts import PromptRegistry

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


class FinancialAdvisorAgent:
    """
    Consilier financiar simplu cu system prompt cached.

    Demonstrează Anthropic prompt caching:
    - System prompt (fix, mare) → cache_control: ephemeral
    - Query utilizator (variabil) → fără cache
    """

    def __init__(self, llm: LLMProvider):
        self.llm = llm
        self.history: list[dict] = []
        self.prompts = PromptRegistry(str(PROMPTS_DIR))
        self.system_prompt = self.prompts.render("financial_advisor_system")

    def chat(self, question: str) -> str:
        """Trimite o întrebare și primește răspuns de la consilierul financiar."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            *self.history,
            {"role": "user", "content": question},
        ]

        answer = self.llm.generate_sync(messages)

        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})

        return answer

    def reset(self):
        """Resetează istoricul conversației."""
        self.history = []
