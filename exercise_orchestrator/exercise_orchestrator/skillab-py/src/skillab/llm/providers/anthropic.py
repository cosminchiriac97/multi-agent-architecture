"""
Anthropic Claude Provider - Native SDK implementation.

System message handling:
- Extracted from messages list and passed as separate `system` parameter
- This is Anthropic's recommended approach
"""
import logging
import os
from typing import AsyncIterator, Optional

from ..base import LLMProvider, Message

logger = logging.getLogger(__name__)


class AnthropicProvider(LLMProvider):
    """
    Anthropic Claude provider using native SDK.

    Environment variables:
        ANTHROPIC_API_KEY: Required API key
        ANTHROPIC_MODEL: Optional model override (default: claude-sonnet-4-20250514)
    """

    def __init__(self, model: Optional[str] = None, temperature: float = 0.0, verbose_cache: bool = False, use_cache: bool = True, max_tokens: int = 1024):
        model = model or os.getenv("ANTHROPIC_MODEL")
        super().__init__(model=model, temperature=temperature)
        self.verbose_cache = verbose_cache
        self.use_cache = use_cache
        self.max_tokens = max_tokens

    @property
    def name(self) -> str:
        return "anthropic"

    @property
    def default_model(self) -> str:
        return "claude-sonnet-4-20250514"

    def is_configured(self) -> bool:
        return bool(os.getenv("ANTHROPIC_API_KEY"))

    def _get_client(self):
        """Lazy initialization of Anthropic client (thread-safe)."""
        with self._client_lock:
            if self._client is None:
                try:
                    import anthropic
                    self._client = anthropic.AsyncAnthropic()
                    logger.debug(f"Initialized Anthropic client for model {self.model}")
                except ImportError:
                    raise ImportError("anthropic package required. Install: pip install anthropic")
        return self._client

    def _prepare_messages(self, messages: list[Message]) -> tuple[list[dict], list[dict]]:
        """
        Extract system message and format remaining messages.

        System prompt gets cache_control: ephemeral so it's reused across calls.

        Returns:
            (system_blocks, formatted_messages)
        """
        system_text = ""
        formatted = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_text = content
            else:
                formatted.append({"role": role, "content": content})

        system_blocks = []
        if system_text:
            block = {"type": "text", "text": system_text}
            if self.use_cache:
                block["cache_control"] = {"type": "ephemeral"}
            system_blocks = [block]

        return system_blocks, formatted

    def _log_cache_stats(self, usage) -> None:
        if not self.verbose_cache:
            return
        cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_created = getattr(usage, "cache_creation_input_tokens", 0) or 0
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
        print(
            f"[CACHE] input={input_tokens} | output={output_tokens} | "
            f"cache_created={cache_created} | cache_read={cache_read} | "
            f"saved={cache_read} tokens"
        )

    async def generate(self, messages: list[Message]) -> str:
        """Generate complete response with prompt caching on system prompt."""
        client = self._get_client()
        system_blocks, msgs = self._prepare_messages(messages)

        logger.debug(f"Anthropic generate: {len(msgs)} messages, system={bool(system_blocks)}")

        response = await client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_blocks if system_blocks else [],
            messages=msgs,
            temperature=self.temperature,
        )

        self._log_cache_stats(response.usage)
        return response.content[0].text

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Stream response chunks."""
        client = self._get_client()
        system_blocks, msgs = self._prepare_messages(messages)

        logger.debug(f"Anthropic stream: {len(msgs)} messages, system={bool(system_blocks)}")

        async with client.messages.stream(
            model=self.model,
            max_tokens=4096,
            system=system_blocks if system_blocks else [],
            messages=msgs,
            temperature=self.temperature,
        ) as stream:
            async for text in stream.text_stream:
                yield text
