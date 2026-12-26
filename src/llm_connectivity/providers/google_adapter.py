"""
Google AI Chat API Adapter

Pattern: Different API structure from OpenAI/Anthropic (L002 research)
Purpose: Provider-specific implementation with unified interface

Key Differences:
1. Method naming: generate_content() vs chat.completions.create()
2. Message format: This adapter sends a single string, not structured messages
3. Response structure: Different from OpenAI/Anthropic
4. Model naming: "models/gemini-3.8-flash" (the models/ prefix is optional)

Design Principles:
- Map unified interface → Google's generate_content()
- Convert structured messages → single prompt string
- Map all exceptions to unified hierarchy
"""

import logging
import math
import os
from collections.abc import Iterator
from typing import Any, Optional, TypeVar, Union

from google import genai
from google.genai import types

from llm_connectivity.errors import (
    LLMError,
    MissingAPIKeyError,
    ProviderError,
    ValidationError,
    map_google_exception,
)
from llm_connectivity.providers._pricing import find_price
from llm_connectivity.providers._responses import ChatResponse, EmbeddingResponse, StreamChunk
from llm_connectivity.retry import retry_with_backoff

logger = logging.getLogger(__name__)

# Google's own filters are turned off for these, as in earlier releases of this package
SAFETY_SETTINGS = [
    types.SafetySetting(category=category, threshold=types.HarmBlockThreshold.BLOCK_NONE)
    for category in (
        types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
    )
]

# The old library split longer lists of texts at this size. Google is reported to refuse them.
MAX_TEXTS_PER_REQUEST = 100

Config = TypeVar("Config", types.GenerateContentConfig, types.EmbedContentConfig)


def _build_config(config_type: type[Config], options: dict[str, Any]) -> Config:
    """Build request parameters. Raise ValidationError for a wrong name or value."""
    try:
        return config_type(**options)
    except ValueError as e:
        raise ValidationError(
            f"Google AI parameters not valid: {e}", provider="google", provider_error=e
        ) from e


class GoogleAdapter:
    """Google AI Chat API adapter with unified interface.

    Usage:
        # Basic usage
        adapter = GoogleAdapter(api_key="AIza...")
        response = adapter.chat(
            messages=[{"role": "user", "content": "Hello"}],
            model="models/gemini-3.8-flash"
        )

        # Streaming
        for chunk in adapter.chat_stream(messages=[...], model="models/gemini-3.8-flash"):
            print(chunk.content, end="")
    """

    provider_name = "google"

    # Chat pricing per 1M tokens (as of 2026-12-25)
    # Source: https://aistudio.google.com/docs/pricing
    # Not listed: the 2.5 models. Google sends their requests to newer models.
    PRICING = {
        "gemini-3.8-flash": {"prompt": 1.50, "completion": 7.50},  # From 2027-01-01
        "gemini-3.5-flash-lite": {"prompt": 0.30, "completion": 2.50},
        "gemini-2.5-flash-lite": {"prompt": 0.10, "completion": 0.40},
    }

    # Embeddings pricing per 1M tokens (as of 2026-12-25)
    # Source: https://aistudio.google.com/docs/pricing
    EMBEDDING_PRICING = {
        "gemini-embedding-001": 0.15,
        # Shut down; requests for these models fail
        "text-embedding-004": 0.00001,  # Free tier (up to 1M tokens/day)
        "embedding-001": 0.00001,  # Legacy model (free tier)
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: Optional[float] = 600.0,
        base_url: Optional[str] = None,
        max_retries: int = 3,
    ):
        """Initialize Google AI adapter.

        Args:
            api_key: Google AI API key (defaults to GOOGLE_AI_API_KEY env var)
            timeout: Request timeout in seconds. Models that think can take minutes.
            base_url: Custom API base URL (for proxies)
            max_retries: Maximum retry attempts, 0 for none. A timeout is retried once
                at most.

        Raises:
            AuthenticationError: If there is no API key. It is also a ValueError.

        Note: Retry logic is applied via @retry_with_backoff decorator on methods
        """
        api_key = api_key or os.getenv("GOOGLE_AI_API_KEY")
        if not api_key:
            raise MissingAPIKeyError("GOOGLE_AI_API_KEY not set", provider="google")

        self.timeout = timeout
        self.max_retries = max_retries
        self.client = genai.Client(
            api_key=api_key,
            vertexai=False,  # The environment could choose Vertex AI, which has other keys
            http_options=types.HttpOptions(
                base_url=base_url,
                # The default is "v1" from release 3 of the library on, and "v1beta" before.
                # Only "v1beta" has the "-latest" model names.
                api_version="v1beta",
                # In milliseconds. The library takes 0 for no timeout.
                timeout=None if timeout is None else max(1, math.ceil(timeout * 1000)),
                # The library also tells Google the limit, and users report that Google
                # refuses one below 10 seconds. We still stop waiting after `timeout`.
                headers=(
                    {"X-Server-Timeout": "10"} if timeout is not None and timeout < 10 else None
                ),
                # No retry_options: we handle retries ourselves via decorator
            ),
        )

    def close(self) -> None:
        """Close the connections. The adapter cannot be used afterwards."""
        self.client.close()

    def _messages_to_prompt(self, messages: list[dict[str, str]]) -> str:
        """Convert structured messages to single prompt string.

        This adapter sends the whole conversation to generate_content() as one text.

        Args:
            messages: Chat messages [{"role": "user", "content": "..."}]

        Returns:
            Single prompt string

        Example:
            [{"role": "system", "content": "You are helpful"},
             {"role": "user", "content": "Hello"}]
            →
            "You are helpful\n\nUser: Hello"
        """
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                parts.append(content)
            elif role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")

        return "\n\n".join(parts)

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for text.

        Simple heuristic: ~4 chars per token (rough approximation)

        Args:
            text: Input text

        Returns:
            Estimated token count
        """
        return len(text) // 4

    def _config(
        self, max_tokens: Optional[int], temperature: float, options: dict[str, Any]
    ) -> types.GenerateContentConfig:
        """Build the request parameters.

        Args:
            max_tokens: Maximum completion tokens
            temperature: Sampling temperature, sent only if it is not 1.0 (the default)
            options: Fields of GenerateContentConfig, which replace the ones set here
        """
        config: dict[str, Any] = {
            "safety_settings": SAFETY_SETTINGS,
            # Else the library calls Python functions that are passed as tools
            "automatic_function_calling": {"disable": True},
        }
        if max_tokens is not None:
            config["max_output_tokens"] = max_tokens
        if temperature != 1.0:
            config["temperature"] = temperature
        return _build_config(types.GenerateContentConfig, {**config, **options})

    def _text(self, response: types.GenerateContentResponse) -> str:
        """Return the text of the reply without the thinking.

        response.text would do, but older releases of the library write a warning to
        stderr when a part has a thought signature.
        """
        content = response.candidates[0].content if response.candidates else None
        parts = (content.parts if content else None) or []
        return "".join(part.text for part in parts if part.text and not part.thought)

    def _finish_reason(self, response: types.GenerateContentResponse) -> Optional[str]:
        """Return why the reply ended (e.g. "stop", "max_tokens"), or None if it has not."""
        reason = response.candidates[0].finish_reason if response.candidates else None
        if not reason or reason == types.FinishReason.FINISH_REASON_UNSPECIFIED:
            return None
        return str(reason.value).lower()

    def _check_prompt(self, response: types.GenerateContentResponse) -> None:
        """Raise ValidationError if there is no reply because Google blocked the prompt."""
        feedback = response.prompt_feedback
        if not response.candidates and feedback and feedback.block_reason:
            raise ValidationError(
                f"Google AI blocked the prompt: {feedback.block_reason.value}", provider="google"
            )

    def _usage(self, response: types.GenerateContentResponse) -> dict[str, int]:
        """Return the token counts of the reply. Thinking counts, and is billed, as output."""
        counts = response.usage_metadata or types.GenerateContentResponseUsageMetadata()
        prompt = (counts.prompt_token_count or 0) + (counts.tool_use_prompt_token_count or 0)
        completion = (counts.candidates_token_count or 0) + (counts.thoughts_token_count or 0)
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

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

        # Google pricing is per 1M tokens (like Anthropic)
        prompt_cost = (usage["prompt_tokens"] / 1_000_000) * pricing["prompt"]
        completion_cost = (usage["completion_tokens"] / 1_000_000) * pricing["completion"]

        return prompt_cost + completion_cost

    @retry_with_backoff
    def chat(
        self,
        messages: list[dict[str, str]],
        model: str = "models/gemini-3.8-flash",
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> ChatResponse:
        """Send chat completion request.

        Args:
            messages: Chat messages [{"role": "user", "content": "..."}]
            model: Model name (e.g., "models/gemini-3.8-flash")
            max_tokens: Maximum completion tokens (mapped to max_output_tokens)
            temperature: Sampling temperature (0-2). Not sent when it is 1.0, the default.
            **kwargs: Additional fields of google.genai.types.GenerateContentConfig, such
                as response_mime_type and response_schema for JSON output

        Returns:
            ChatResponse with unified format

        Raises:
            LLMError: On API errors (mapped to unified hierarchy)

        Note: Google API is quite different from OpenAI/Anthropic
        """
        # Convert messages to single prompt
        prompt = self._messages_to_prompt(messages)

        # Pre-request token estimation
        logger.debug("Estimated prompt tokens: %d", self._estimate_tokens(prompt))

        try:
            # Call Google AI API
            response = self.client.models.generate_content(
                model=model, contents=prompt, config=self._config(max_tokens, temperature, kwargs)
            )
            self._check_prompt(response)
            if not response.candidates:
                raise ProviderError("Google AI returned an empty response", provider="google")

            # Extract response (handle blocked/empty responses)
            finish_reason = self._finish_reason(response)
            content = self._text(response)
            # Without text, "stop" means nothing said and "max_tokens" cut off while thinking
            if not content and finish_reason not in ("stop", "max_tokens"):
                content = (
                    f"[Response blocked by Google safety filters: finish_reason={finish_reason}]"
                )

            usage = self._usage(response)

            # Calculate cost
            cost = self._calculate_cost(usage, model) if response.usage_metadata else None

            return ChatResponse(
                content=content,
                model=model,
                usage=usage,
                cost=cost,
                provider="google",
                raw_response=response,
                finish_reason=finish_reason,
            )

        except LLMError:
            raise  # Raised above
        except Exception as e:
            # Map to unified exception hierarchy
            raise map_google_exception(e) from e

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: str = "models/gemini-3.8-flash",
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> Iterator[StreamChunk]:
        """Send streaming chat completion request.

        Args:
            messages: Chat messages
            model: Model name
            max_tokens: Maximum completion tokens
            temperature: Sampling temperature (0-2). Not sent when it is 1.0, the default.
            **kwargs: Additional fields of google.genai.types.GenerateContentConfig

        Yields:
            StreamChunk for each delta

        Raises:
            LLMError: On API errors (mapped to unified hierarchy)

        Note: Google's streaming is similar to OpenAI (simple iterator)
        """
        # Convert messages to single prompt
        prompt = self._messages_to_prompt(messages)

        # Pre-request token estimation
        logger.debug("Estimated prompt tokens: %d", self._estimate_tokens(prompt))

        try:
            # Call Google AI streaming API
            stream = self.client.models.generate_content_stream(
                model=model, contents=prompt, config=self._config(max_tokens, temperature, kwargs)
            )

            # Yield chunks as simple iterator
            finish_reason = None
            for chunk in stream:
                self._check_prompt(chunk)
                finish_reason = self._finish_reason(chunk) or finish_reason
                text = self._text(chunk)
                if text:  # The last chunk may have none
                    yield StreamChunk(content=text, finish_reason=None, raw_chunk=chunk)

            if finish_reason is None:
                raise ProviderError(
                    "Google AI ended the stream without a reason", provider="google"
                )

            # Final chunk
            yield StreamChunk(content="", finish_reason=finish_reason, raw_chunk=None)

        except LLMError:
            raise  # Raised above
        except Exception as e:
            # Map to unified exception hierarchy
            raise map_google_exception(e) from e

    def _calculate_embedding_cost(self, usage: dict[str, int], model: str) -> Optional[float]:
        """Calculate cost for embeddings request.

        Args:
            usage: Token usage dict {prompt_tokens, total_tokens}
            model: Model name

        Returns:
            Cost in USD, or None if pricing unavailable
        """
        pricing = find_price(self.EMBEDDING_PRICING, model)
        if not pricing:
            return None

        # Google embeddings pricing is per 1M tokens
        return (usage["prompt_tokens"] / 1_000_000) * pricing

    @retry_with_backoff
    def _embed_group(
        self, texts: list[str], model: str, config: types.EmbedContentConfig
    ) -> types.EmbedContentResponse:
        """Send one embedding request.

        Each request has its own retries. If a later one fails, the earlier ones are not
        sent and billed again.
        """
        try:
            # Call Google AI Embeddings API. Each text is a content of its own: for some
            # models the library joins plain strings into one content with one embedding.
            return self.client.models.embed_content(
                model=model,
                contents=[
                    types.Content(role="user", parts=[types.Part(text=text)]) for text in texts
                ],
                config=config,
            )
        except Exception as e:
            # Map to unified exception hierarchy
            raise map_google_exception(e) from e

    def embed(
        self,
        texts: Union[str, list[str]],
        model: str = "models/gemini-embedding-001",
        **kwargs: Any,
    ) -> EmbeddingResponse:
        """Generate embeddings for text(s).

        Args:
            texts: Single text string or list of text strings. A list of more than 100
                texts is sent in several requests, one after the other.
            model: Embedding model name (e.g., "models/gemini-embedding-001")
            **kwargs: Additional fields of google.genai.types.EmbedContentConfig, such as
                task_type and output_dimensionality

        Returns:
            EmbeddingResponse with unified format. Its raw_response is the reply of the
            library, or a list of the replies if there was not exactly one request.

        Raises:
            LLMError: On API errors (mapped to unified hierarchy)

        Example:
            # Single text
            response = adapter.embed("Hello world")
            embedding = response.embeddings[0]  # List[float]

            # Batch processing
            response = adapter.embed(["Text 1", "Text 2", "Text 3"])
            embeddings = response.embeddings  # List[List[float]]
        """
        # Normalize input to list
        input_texts = [texts] if isinstance(texts, str) else list(texts)

        # Pre-request token estimation
        estimates = [self._estimate_tokens(text) for text in input_texts]
        logger.debug("Estimated prompt tokens: %d", sum(estimates))

        # Google documents the names in uppercase. The old library converted them.
        if isinstance(kwargs.get("task_type"), str):
            kwargs["task_type"] = kwargs["task_type"].upper()
        config = _build_config(types.EmbedContentConfig, kwargs)

        results = []
        embeddings: list[list[float]] = []
        tokens = 0
        for start in range(0, len(input_texts), MAX_TEXTS_PER_REQUEST):
            group = slice(start, start + MAX_TEXTS_PER_REQUEST)
            result = self._embed_group(input_texts[group], model, config)
            results.append(result)
            embeddings += [embedding.values or [] for embedding in result.embeddings or []]

            # Only newer releases of the library pass on the token count
            counts = getattr(result, "usage_metadata", None)
            counted = counts.prompt_token_count if counts else None
            tokens += sum(estimates[group]) if counted is None else counted

        usage = {"prompt_tokens": tokens, "total_tokens": tokens}

        return EmbeddingResponse(
            embeddings=embeddings,
            model=model,
            usage=usage,
            cost=self._calculate_embedding_cost(usage, model),
            provider="google",
            raw_response=results[0] if len(results) == 1 else results,
        )

    def __repr__(self) -> str:
        """Return string representation of GoogleAdapter.

        Returns:
            String representation showing provider and timeout configuration.

        Example:
            >>> adapter = GoogleAdapter(timeout=30.0)
            >>> print(repr(adapter))
            GoogleAdapter(model=google, timeout=30.0)
        """
        return f"GoogleAdapter(model=google, timeout={self.timeout})"
