"""
Unit Tests for Google Adapter

Tests the parts of the Google AI adapter that send no request. Chat, streaming and
embeddings are tested in test_real_sdks.py.
"""

from unittest.mock import patch

import pytest

from llm_connectivity.errors import AuthenticationError
from llm_connectivity.providers.google_adapter import GoogleAdapter


class TestGoogleAdapterInitialization:
    """Test GoogleAdapter initialization."""

    def test_init_with_api_key(self):
        """Test initialization with explicit API key."""
        adapter = GoogleAdapter(api_key="test-key-123")
        assert adapter.timeout == 600.0

    def test_init_with_custom_timeout(self):
        """Test initialization with custom timeout."""
        adapter = GoogleAdapter(api_key="test-key-123", timeout=120.0)
        assert adapter.timeout == 120.0

    @patch.dict("os.environ", {"GOOGLE_AI_API_KEY": "env-key"})
    def test_init_from_env_var(self):
        """Test initialization from environment variable."""
        adapter = GoogleAdapter()
        assert adapter.timeout == 600.0

    @patch.dict("os.environ", {}, clear=True)
    def test_init_without_api_key_raises_error(self):
        """Test initialization without API key raises AuthenticationError and ValueError."""
        with pytest.raises(ValueError, match="GOOGLE_AI_API_KEY not set"):
            GoogleAdapter()
        with pytest.raises(AuthenticationError):
            GoogleAdapter()


class TestGoogleAdapterMessageConversion:
    """Test message to prompt conversion."""

    def test_messages_to_prompt_single_user(self):
        """Test converting single user message."""
        adapter = GoogleAdapter(api_key="test-key")
        messages = [{"role": "user", "content": "Hello"}]
        prompt = adapter._messages_to_prompt(messages)
        assert "User: Hello" in prompt

    def test_messages_to_prompt_with_system(self):
        """Test converting messages with system message."""
        adapter = GoogleAdapter(api_key="test-key")
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]
        prompt = adapter._messages_to_prompt(messages)
        assert "You are helpful" in prompt
        assert "User: Hello" in prompt

    def test_messages_to_prompt_with_assistant(self):
        """Test converting messages with assistant message."""
        adapter = GoogleAdapter(api_key="test-key")
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        prompt = adapter._messages_to_prompt(messages)
        assert "User: Hi" in prompt
        assert "Assistant: Hello!" in prompt


class TestGoogleAdapterCostCalculation:
    """Test cost calculation."""

    def test_calculate_cost_gemini_3_8_flash(self):
        """Test cost calculation for Gemini 3.8 Flash."""
        adapter = GoogleAdapter(api_key="test-key")

        usage = {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 1_000_000,
            "total_tokens": 2_000_000,
        }

        cost = adapter._calculate_cost(usage, "models/gemini-3.8-flash")

        # Gemini 3.8 Flash: $1.50 per 1M prompt, $7.50 per 1M completion
        expected = (1_000_000 / 1_000_000) * 1.50 + (1_000_000 / 1_000_000) * 7.50
        assert cost == pytest.approx(expected, rel=1e-6)

    def test_calculate_cost_unknown_model(self):
        """Test cost calculation for unknown model."""
        adapter = GoogleAdapter(api_key="test-key")

        usage = {"prompt_tokens": 1000, "completion_tokens": 2000, "total_tokens": 3000}
        cost = adapter._calculate_cost(usage, "unknown-model")
        assert cost is None


class TestGoogleAdapterEmbeddingCostCalculation:
    """Test embedding cost calculation."""

    def test_calculate_embedding_cost_unknown_model(self):
        """Test embedding cost calculation for unknown model returns None."""
        adapter = GoogleAdapter(api_key="test-key")

        usage = {"prompt_tokens": 1000, "total_tokens": 1000}
        cost = adapter._calculate_embedding_cost(usage, "models/unknown-embedding-model")
        assert cost is None


class TestGoogleAdapterTokenEstimation:
    """Test token estimation."""

    def test_estimate_tokens(self):
        """Test token estimation."""
        adapter = GoogleAdapter(api_key="test-key")
        text = "Hello world this is a test"
        estimated = adapter._estimate_tokens(text)

        # Should be > 0 (rough estimate: ~4 chars per token)
        assert estimated > 0
        assert isinstance(estimated, int)


class TestGoogleAdapterRepr:
    """Test __repr__ method."""

    def test_repr(self):
        """Test string representation."""
        adapter = GoogleAdapter(api_key="test-key", timeout=30.0)
        repr_str = repr(adapter)

        assert "GoogleAdapter" in repr_str
        assert "google" in repr_str
        assert "30.0" in repr_str
