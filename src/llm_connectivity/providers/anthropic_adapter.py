"""
Anthropic Chat API Adapter

Pattern: 99% OpenAI compatible (L002 research finding)
Purpose: Provider-specific implementation following OpenAI patterns

Key Features:
1. Pre + post token tracking (Anthropic's superior approach - L002)
2. Cost calculation hooks
3. Streaming support (context manager → simple iterator abstraction)
4. Error mapping to unified hierarchy
5. Retry logic with differentiated backoff

Differences from OpenAI:
- Context manager streaming (async with) vs OpenAI's simple iterator
- Superior token tracking (pre + post built-in)
- Different model names (claude-opus-5-6 vs gpt-6-luna)
- No sampling temperature (Claude no longer accepts one)
- Anthropic-specific headers (anthropic-version, anthropic-beta)

Design Principles:
- Keep wrapper thin (delegate to official SDK)
- Abstract context manager streaming to simple iterator
- Leverage Anthropic's built-in token tracking (superior to OpenAI)
- Map all exceptions to unified hierarchy
"""

import logging
import os
import warnings
from collections.abc import Iterator
from typing import Any, Optional

from anthropic import Anthropic, AnthropicError

from llm_connectivity.errors import (
    AuthenticationError,
    MissingAPIKeyError,
    map_anthropic_exception,
)
from llm_connectivity.providers._pricing import find_price
from llm_connectivity.providers._responses import ChatResponse, StreamChunk
from llm_connectivity.retry import retry_with_backoff

logger = logging.getLogger(__name__)

# Anthropic requires a limit. Current Claude models think before they answer, and
# thinking counts against it, so a tight limit can leave no room for the answer.
DEFAULT_MAX_TOKENS = 16000


def _split_system(
    messages: list[dict[str, str]], options: dict[str, Any]
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Move leading system messages to the parameter where Claude expects them.

    Args:
        messages: Chat messages
        options: Extra request parameters, possibly with a "system" text of their own

    Returns:
        Tuple of (remaining messages, extra request parameters)
    """
    count = 0
    while count < len(messages) and messages[count].get("role") == "system":
        count += 1
    if not count:
        return messages, options
    system: Any = "\n\n".join(message["content"] for message in messages[:count])
    own = options.get("system")
    if isinstance(own, str):
        system = f"{system}\n\n{own}"
    elif own:  # A list of blocks
        system = [{"type": "text", "text": system}, *own]
    return messages[count:], {**options, "system": system}


def _warn_if_temperature(temperature: float) -> None:
    """Say so when a caller asks for a temperature that Claude will not apply."""
    if temperature != 1.0:
        warnings.warn("Claude no longer accepts a temperature; ignoring it.", stacklevel=2)


class AnthropicAdapter:
    """Anthropic Chat API adapter with unified interface.

    Usage:
        # Basic usage
        adapter = AnthropicAdapter(api_key="sk-ant-...")
        response = adapter.chat(
            messages=[{"role": "user", "content": "Hello"}],
            model="claude-opus-5-6"
        )

        # Streaming
        for chunk in adapter.chat_stream(messages=[...], model="claude-opus-5-6"):
            print(chunk.content, end="")
    """

    provider_name = "anthropic"

    # Pricing per 1M tokens (as of 2026-12-25)
    # Source: https://platform.claude.com/docs/en/about-claude/pricing
    PRICING = {
        "claude-opus-5-6": {"prompt": 4.00, "completion": 20.00},
        "claude-sonnet-5-6": {"prompt": 2.00, "completion": 10.00},
        "claude-haiku-5-5": {"prompt": 0.10, "completion": 0.50},
        # Retired by Anthropic; requests for these models fail
        "claude-3-opus-20240229": {"prompt": 15.00, "completion": 75.00},
        "claude-3-sonnet-20240229": {"prompt": 3.00, "completion": 15.00},
        "claude-3-haiku-20240307": {"prompt": 0.25, "completion": 1.25},
        "claude-3-5-sonnet-20240620": {"prompt": 3.00, "completion": 15.00},
        "claude-3-5-sonnet-20241022": {"prompt": 3.00, "completion": 15.00},
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 600.0,
        max_retries: int = 3,
    ):
        """Initialize Anthropic adapter.

        Args:
            api_key: Anthropic API key (defaults to ANTHROPIC_API_KEY env var)
            base_url: Custom API base URL (for proxies)
            timeout: Request timeout in seconds. Models that think can take minutes.
            max_retries: Maximum retry attempts, 0 for none. A timeout is retried once
                at most.

        Raises:
            AuthenticationError: If there is no API key

        Note: Retry logic is applied via @retry_with_backoff decorator on methods
        """
        self.max_retries = max_retries
        try:
            self.client = Anthropic(
                api_key=api_key or os.getenv("ANTHROPIC_API_KEY") or None,
                base_url=base_url,
                timeout=timeout,
                max_retries=0,  # We handle retries ourselves via decorator
            )
        except AnthropicError as e:
            raise AuthenticationError(
                f"Anthropic login not usable: {e}", provider="anthropic", provider_error=e
            ) from e
        # Without a key, the SDK looks for a token, and newer releases also for a login
        # on this machine ("credentials").
        if not (
            self.client.api_key
            or self.client.auth_token
            or getattr(self.client, "credentials", None)
        ):
            raise MissingAPIKeyError("ANTHROPIC_API_KEY not set", provider="anthropic")

    def close(self) -> None:
        """Close the connections. The adapter cannot be used afterwards."""
        self.client.close()

    def _estimate_tokens(self, messages: list[dict[str, str]], model: str) -> int:
        """Estimate token count for messages (pre-request).

        Simple heuristic: ~4 chars per token (rough approximation)

        TODO: Use Anthropic's count_tokens API for accurate counting (production)

        Args:
            messages: Chat messages
            model: Model name

        Returns:
            Estimated token count
        """
        text = " ".join(msg.get("content", "") for msg in messages)
        # Rough estimate: 4 chars per token + overhead for message formatting
        char_count = len(text)
        return (char_count // 4) + (len(messages) * 10)  # +10 tokens per message for overhead

    def _calculate_cost(self, usage: dict[str, int], model: str) -> Optional[float]:
        """Calculate cost for request.

        Args:
            usage: Token usage dict {prompt_tokens, completion_tokens, total_tokens}
            model: Model name

        Returns:
            Cost in USD, or None if pricing unavailable
        """
        pricing = find_price(self.PRICING, model)
        if not pricing:
            return None

        # Anthropic pricing is per 1M tokens, not 1K like OpenAI
        prompt_cost = (usage["prompt_tokens"] / 1_000_000) * pricing["prompt"]
        completion_cost = (usage["completion_tokens"] / 1_000_000) * pricing["completion"]

        return prompt_cost + completion_cost

    @retry_with_backoff
    def chat(
        self,
        messages: list[dict[str, str]],
        model: str = "claude-opus-5-6",
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> ChatResponse:
        """Send chat completion request.

        Args:
            messages: Chat messages [{"role": "user", "content": "..."}]
            model: Model name (e.g., "claude-opus-5-6", "claude-haiku-5-5")
            max_tokens: Maximum completion tokens, thinking included (default 16000)
            temperature: Ignored, with a warning if set. Claude no longer accepts it.
            **kwargs: Additional parameters passed to Anthropic API

        Returns:
            ChatResponse with unified format

        Raises:
            LLMError: On API errors (mapped to unified hierarchy)

        Note: Anthropic has superior token tracking (pre + post built-in)
        """
        _warn_if_temperature(temperature)

        # Pre-request token estimation
        logger.debug("Estimated prompt tokens: %d", self._estimate_tokens(messages, model))

        try:
            messages, kwargs = _split_system(messages, kwargs)

            # Call Anthropic API
            response = self.client.messages.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens,
                **kwargs,
            )

            # Extract response. Thinking comes first, so text is not always block 0.
            content = "".join(block.text for block in response.content if block.type == "text")

            # Post-request token actuals (from API response)
            # Anthropic provides both input and output tokens (superior to OpenAI)
            usage = {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
            }

            # Calculate cost
            cost = self._calculate_cost(usage, model)

            return ChatResponse(
                content=content,
                model=response.model,
                usage=usage,
                cost=cost,
                provider="anthropic",
                raw_response=response,
                finish_reason=response.stop_reason,
            )

        except Exception as e:
            # Map to unified exception hierarchy
            raise map_anthropic_exception(e) from e

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: str = "claude-opus-5-6",
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> Iterator[StreamChunk]:
        """Send streaming chat completion request.

        Args:
            messages: Chat messages
            model: Model name
            max_tokens: Maximum completion tokens, thinking included (default 16000)
            temperature: Ignored, with a warning if set. Claude no longer accepts it.
            **kwargs: Additional parameters

        Yields:
            StreamChunk for each delta

        Raises:
            LLMError: On API errors (mapped to unified hierarchy)

        Note: Abstracts Anthropic's context manager to simple iterator (L002 pattern)
        """
        _warn_if_temperature(temperature)

        # Pre-request token estimation
        logger.debug("Estimated prompt tokens: %d", self._estimate_tokens(messages, model))

        try:
            messages, kwargs = _split_system(messages, kwargs)

            # Call Anthropic streaming API (uses context manager)
            with self.client.messages.stream(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens,
                **kwargs,
            ) as stream:
                # Abstract context manager to simple iterator
                for text in stream.text_stream:
                    yield StreamChunk(content=text, finish_reason=None, raw_chunk=None)

                # Final chunk with finish reason (Anthropic terminology, e.g. "end_turn")
                final = stream.get_final_message()
                yield StreamChunk(content="", finish_reason=final.stop_reason, raw_chunk=None)

        except Exception as e:
            # Map to unified exception hierarchy
            raise map_anthropic_exception(e) from e

    def __repr__(self) -> str:
        """Return string representation of AnthropicAdapter.

        Returns:
            String representation showing provider and timeout configuration.

        Example:
            >>> adapter = AnthropicAdapter(timeout=30.0)
            >>> print(repr(adapter))
            AnthropicAdapter(model=anthropic, timeout=30.0)
        """
        return f"AnthropicAdapter(model=anthropic, timeout={self.client.timeout})"
