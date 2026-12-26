"""
Unified LLM Client Interface

Pattern: Hybrid provider selection (L002 - 75% confidence)
Purpose: Single interface that works with multiple providers

Key Features:
1. Hybrid provider selection (model string OR provider object)
2. Provider-agnostic interface
3. <5 line provider switching (L002 target)
4. Simple interface (2-3 params covers 80%+ use cases)

Usage Examples:
    # Approach 1: Model string (quick, 80% use case)
    client = LLMClient(model="openai/gpt-6-luna")
    response = client.chat(messages=[{"role": "user", "content": "Hello"}])

    # Approach 2: Provider object (advanced, 20% use case)
    from providers.openai_adapter import OpenAIAdapter
    provider = OpenAIAdapter(api_key="...", timeout=120)
    client = LLMClient(provider=provider)
    response = client.chat(messages=[...])

    # Provider switching (<5 lines)
    # Change line 1: model="openai/gpt-6-luna" → model="anthropic/claude-sonnet-5-6"
    # Done! (validates L002 target)
"""

import re
from collections.abc import Iterator
from typing import Any, Optional, Union

from llm_connectivity.providers._responses import ChatResponse, EmbeddingResponse, StreamChunk

# Import adapters
from llm_connectivity.providers.anthropic_adapter import AnthropicAdapter
from llm_connectivity.providers.google_adapter import GoogleAdapter
from llm_connectivity.providers.openai_adapter import OpenAIAdapter

PROVIDER_NAMES = ("openai", "anthropic", "google")


def _is_chat_model(model: str) -> bool:
    """Return whether this is a chat model of OpenAI or Google, which cannot make embeddings.

    Any other name, for example on your own server, may be an embedding model.
    """
    name = model.rsplit("/", 1)[-1]
    return "embedding" not in name and bool(re.match(r"(ft:)?(gpt|chatgpt|o\d|gemini|gemma)", name))


class LLMClient:
    """Unified LLM client supporting multiple providers.

    Supports two initialization patterns:
    1. Model string: "provider/model-name" (e.g., "openai/gpt-6-luna")
    2. Provider object: Pre-configured adapter instance

    Attributes:
        provider: Provider adapter instance
        model: Model name
    """

    def __init__(
        self,
        model: Optional[str] = None,
        provider: Optional[Union[OpenAIAdapter, AnthropicAdapter, GoogleAdapter]] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize LLM client.

        Args:
            model: Model string in format "provider/model-name"
                   Examples: "openai/gpt-6-luna", "anthropic/claude-opus-5-6"
            provider: Pre-configured provider adapter (advanced usage)
            **kwargs: Additional arguments passed to provider adapter

        Raises:
            ValueError: If neither model nor provider specified
            AuthenticationError: If the API key of the provider is missing

        Examples:
            # Simple usage (model string)
            client = LLMClient(model="openai/gpt-6-luna")

            # Advanced usage (provider object)
            adapter = OpenAIAdapter(api_key="...", timeout=120)
            client = LLMClient(provider=adapter)
        """
        if provider:
            # Approach 2: Provider object (advanced)
            self.provider = provider
            self.model = None  # Model specified per-request
            self._provider_name = getattr(provider, "provider_name", None)
        elif model:
            # Approach 1: Model string (simple)
            self.provider = self._create_provider_from_string(model, **kwargs)
            self.model = model
            self._provider_name = model.split("/", 1)[0]
        else:
            raise ValueError("Must specify either 'model' or 'provider'")

    def _create_provider_from_string(
        self, model_string: str, **kwargs: Any
    ) -> Union[OpenAIAdapter, AnthropicAdapter, GoogleAdapter]:
        """Create provider adapter from model string.

        Args:
            model_string: Format "provider/model-name"
            **kwargs: Provider-specific arguments

        Returns:
            Provider adapter instance

        Raises:
            ValueError: If provider not supported or invalid format
        """
        if "/" not in model_string:
            raise ValueError(
                f"Invalid model string format: '{model_string}'. "
                f"Expected format: 'provider/model-name' (e.g., 'openai/gpt-6-luna')"
            )

        provider_name, model_name = model_string.split("/", 1)

        if provider_name == "openai":
            return OpenAIAdapter(**kwargs)
        elif provider_name == "anthropic":
            return AnthropicAdapter(**kwargs)
        elif provider_name == "google":
            return GoogleAdapter(**kwargs)
        else:
            raise ValueError(f"Unsupported provider: '{provider_name}'")

    def _extract_model_name(self, model: Optional[str]) -> Optional[str]:
        """Extract model name from model string.

        Args:
            model: Model string or None

        Returns:
            Model name (without provider prefix), or None to use the provider's default.
            Any other prefix belongs to the name, as in "meta-llama/Llama-3.3-70B".

        Raises:
            ValueError: If the prefix names another provider than the one of this client
        """
        prefix, _, name = (model or "").partition("/")
        if not name or prefix not in PROVIDER_NAMES:
            return model
        if self._provider_name and prefix != self._provider_name:
            raise ValueError(
                f"Model '{model}' is for {prefix}, but this client sends requests to "
                f"{self._provider_name}. Create another client with LLMClient(model='{model}'), "
                f"or use '{self._provider_name}/{model}' if that is the full name on your server."
            )
        return name

    def chat(
        self,
        messages: list[dict[str, str]],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> ChatResponse:
        """Send chat completion request.

        Unified interface that works across all providers.

        Args:
            messages: Chat messages [{"role": "user", "content": "..."}]
            model: Model name (optional, overrides client model)
            max_tokens: Maximum completion tokens, including any the model spends thinking
            temperature: Sampling temperature. Many current models accept only 1.0, and
                Claude ignores it with a warning.
            **kwargs: Additional provider-specific parameters

        Returns:
            ChatResponse with unified format

        Raises:
            LLMError: On API errors (unified hierarchy)
            ValueError: If model names another provider than the one of this client

        Example:
            response = client.chat(
                messages=[{"role": "user", "content": "Hello"}]
            )
            print(response.content)
            print(f"Cost: ${response.cost:.6f}")
        """
        model_name = self._extract_model_name(model or self.model)
        if model_name:
            kwargs["model"] = model_name

        return self.provider.chat(  # type: ignore[no-any-return]
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> Iterator[StreamChunk]:
        """Send streaming chat completion request.

        Args:
            messages: Chat messages
            model: Model name (optional, overrides client model)
            max_tokens: Maximum completion tokens
            temperature: Sampling temperature
            **kwargs: Additional provider-specific parameters

        Yields:
            StreamChunk for each delta

        Raises:
            LLMError: On API errors
            ValueError: If model names another provider than the one of this client

        Example:
            for chunk in client.chat_stream(messages=[...]):
                print(chunk.content, end="", flush=True)
        """
        model_name = self._extract_model_name(model or self.model)
        if model_name:
            kwargs["model"] = model_name

        yield from self.provider.chat_stream(  # type: ignore[misc]
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )

    def embed(
        self, texts: Union[str, list[str]], model: Optional[str] = None, **kwargs: Any
    ) -> EmbeddingResponse:
        """Generate embeddings for text(s).

        Unified interface that works across all providers.

        Args:
            texts: Single text string or list of text strings
            model: Model name (optional, overrides client model). If the client was made
                with a chat model, the default embedding model of the provider is used.
            **kwargs: Additional provider-specific parameters

        Returns:
            EmbeddingResponse with unified format

        Raises:
            LLMError: On API errors (unified hierarchy)
            AttributeError: If provider doesn't support embeddings
            ValueError: If model names another provider than the one of this client

        Example:
            # Single text
            response = client.embed("Hello world")
            embedding = response.embeddings[0]

            # Batch processing
            response = client.embed(["Text 1", "Text 2", "Text 3"])
            embeddings = response.embeddings
        """
        # Check if provider has embed method
        if not hasattr(self.provider, "embed"):
            raise AttributeError(
                f"Provider {self.provider.__class__.__name__} does not support embeddings"
            )

        # Extract model name (use provided model or client's model)
        # For embeddings, we extract just the model name without provider prefix
        model_name = self._extract_model_name(model or self.model)
        if not model and model_name and _is_chat_model(model_name):
            model_name = None  # Let provider use its default

        # Call provider's embed method
        # If model_name is still None, provider will use its own default
        if model_name:
            return self.provider.embed(texts=texts, model=model_name, **kwargs)  # type: ignore[no-any-return]
        else:
            return self.provider.embed(texts=texts, **kwargs)  # type: ignore[no-any-return]

    def close(self) -> None:
        """Close the connections of the provider. The client cannot be used afterwards.

        A "with" statement does the same:

            with LLMClient(model="openai/gpt-6-luna") as client:
                response = client.chat(messages=[...])
        """
        self.provider.close()

    def __enter__(self) -> "LLMClient":
        """Return the client itself."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Close the client."""
        self.close()

    def __repr__(self) -> str:
        """Return string representation of LLMClient.

        Returns:
            String representation showing provider and model configuration.

        Example:
            >>> client = LLMClient(model="openai/gpt-6-luna")
            >>> print(repr(client))
            LLMClient(provider=<OpenAIAdapter>, model=openai/gpt-6-luna)
        """
        return f"LLMClient(provider={self.provider}, model={self.model})"
