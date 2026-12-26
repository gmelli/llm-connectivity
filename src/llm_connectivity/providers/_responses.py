"""Response types shared by the provider adapters."""

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ChatResponse:
    """Unified chat response format.

    Attributes:
        content: Response text
        model: Model used
        usage: Token usage statistics
        cost: Estimated cost (USD)
        provider: Provider name
        raw_response: Original provider response
        finish_reason: Why the reply ended. "length" (OpenAI) or "max_tokens"
            (Anthropic, Google) means it was cut off and may be empty.
    """

    content: str
    model: str
    usage: dict[str, int]  # {prompt_tokens, completion_tokens, total_tokens}
    cost: Optional[float]
    provider: str = "openai"
    raw_response: Optional[Any] = None
    finish_reason: Optional[str] = None


@dataclass
class StreamChunk:
    """Streaming response chunk.

    Attributes:
        content: Delta text content
        finish_reason: Finish reason (if final chunk)
        raw_chunk: Original provider chunk
    """

    content: str
    finish_reason: Optional[str] = None
    raw_chunk: Optional[Any] = None


@dataclass
class EmbeddingResponse:
    """Unified embedding response format.

    Attributes:
        embeddings: List of embedding vectors (one per input text)
        model: Model used
        usage: Token usage statistics
        cost: Estimated cost (USD)
        provider: Provider name
        raw_response: Original provider response
    """

    embeddings: list[list[float]]
    model: str
    usage: dict[str, int]  # {prompt_tokens, total_tokens}
    cost: Optional[float]
    provider: str = "openai"
    raw_response: Optional[Any] = None
