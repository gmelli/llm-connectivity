# LLM Connectivity

> **Status**: 🟡 DORMANT (alpha released - v0.1.0-alpha 2025-11-14)
>
> Stable alpha awaiting adoption/feedback. Core functionality complete.

[![Tests](https://github.com/gmelli/llm-connectivity/actions/workflows/test.yml/badge.svg)](https://github.com/gmelli/llm-connectivity/actions/workflows/test.yml)
[![Lint](https://github.com/gmelli/llm-connectivity/actions/workflows/lint.yml/badge.svg)](https://github.com/gmelli/llm-connectivity/actions/workflows/lint.yml)
[![codecov](https://codecov.io/gh/gmelli/llm-connectivity/branch/main/graph/badge.svg)](https://codecov.io/gh/gmelli/llm-connectivity)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-blue)

A unified Python interface for multiple Large Language Model providers.

## Why LLM Connectivity?

Switching between LLM providers should not require rewriting your application. Most teams start with one provider and discover they need another for cost, latency, or capability reasons. LLM Connectivity provides a single interface for OpenAI, Anthropic, Google, and local models so you can benchmark, switch providers, or add redundancy without changing your code.

## Overview

`llm-connectivity` provides a consistent, provider-agnostic interface for interacting with LLM APIs from OpenAI, Anthropic, Google, and more. Switch providers with a single line of code while maintaining full feature compatibility.

## Features

- **Unified Interface**: Single API for chat completions and streaming across all providers, and for embeddings from OpenAI and Google
- **Provider Agnostic**: Switch between OpenAI, Anthropic, Google with **<1 line of code** (just change model string!)
- **Intelligent Retry**: Differentiated exponential backoff strategies for rate limits, network issues, and validation errors
- **Token Management**: Pre-call estimation and post-call actual token tracking with usage monitoring
- **Cost Tracking**: Built-in price list with automatic cost calculation. The cost is `None` for a model that is not listed
- **Exception Handling**: Unified exception hierarchy mapping all provider errors to common types
- **Type Safe**: Full type hints for excellent IDE support and compile-time error detection

## Supported Providers

### Tested with Live Calls (v0.1.0-alpha)

- **OpenAI**: GPT-4o-mini (Chat, Streaming)
- **Google**: Gemini 2.5 Flash (Chat)

Claude, Google streaming and all embeddings were covered only by tests with a mocked SDK.

This list describes that release. GPT-4o and GPT-4o-mini shut down on 2027-01-14. Google deprecated Gemini 2.5 Pro/Flash on 2026-12-01 and sends requests for them to newer models. Anthropic has retired the Claude 3 and 3.5 models, so requests for them fail.

### Current Defaults

These models are used when you pass a provider object and do not name a model:

- **OpenAI**: `gpt-6-luna` (Chat, Streaming), `text-embedding-3-small` (Embeddings)
- **Anthropic**: `claude-opus-5-6` (Chat, Streaming)
- **Google**: `gemini-3.8-flash` (Chat, Streaming), `gemini-embedding-001` (Embeddings)

The OpenAI and Google defaults passed one live call per feature on 2026-12-25. Claude has not been tested with live calls yet, and neither have the examples. For OpenAI and Anthropic, chat and streaming are covered by tests that run the real SDKs against a local stand-in server. For Google, they are covered by tests with the SDK's own reply types and no network call. Embeddings are covered only by tests with a mocked SDK.

Google support uses the `google-generativeai` package, which Google has not supported since 2025-11-30.

### Additional Support

Other current models may work via model strings, though they are not tested. Please report any issues on [GitHub Issues](https://github.com/gmelli/llm-connectivity/issues).

## Installation

```bash
pip install "llm-connectivity @ git+https://github.com/gmelli/llm-connectivity"
```

## Quick Start

### Basic Usage

```python
from llm_connectivity import LLMClient

# Initialize with OpenAI
client = LLMClient(model="openai/gpt-6-luna")

# Chat completion
response = client.chat(
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=1000  # Includes the tokens the model spends thinking
)

print(response.content)        # "Hello! How can I help you today?"
print(response.usage)          # {"prompt_tokens": 10, "completion_tokens": 12, ...}
print(f"{response.cost:.6f}")  # 0.000007 (in USD)
print(response.finish_reason)  # "stop"
```

If `finish_reason` is `"length"` (OpenAI) or `"max_tokens"` (Anthropic, Google), the reply was cut off and may be empty. Raise `max_tokens`.

### Provider Switching (<1 Line Change!)

```python
# OpenAI version:
client = LLMClient(model="openai/gpt-6-luna")
response = client.chat(messages=[{"role": "user", "content": "Hello!"}])

# Google version (ONLY MODEL STRING CHANGES):
client = LLMClient(model="google/models/gemini-3.5-flash-lite")
response = client.chat(messages=[{"role": "user", "content": "Hello!"}])  # SAME CODE!

# Anthropic version (ONLY MODEL STRING CHANGES):
client = LLMClient(model="anthropic/claude-haiku-5-5")
response = client.chat(messages=[{"role": "user", "content": "Hello!"}])  # SAME CODE!
```

**That's it!** The same code works across all providers - just change the model string.

## Project Status

**Current Version**: v0.1.0-alpha (Development)

This project is in active development. APIs may change before the v1.0.0 release.

## Documentation

- **[API Reference](docs/api-reference.md)** - Complete class and method documentation
- **[Tutorials](docs/tutorials/)** - Step-by-step guides:
  - [Basic Usage](docs/tutorials/01-basic-usage.md)
  - [Provider Switching](docs/tutorials/02-provider-switching.md)
  - [Error Handling](docs/tutorials/03-error-handling.md)
  - [Streaming](docs/tutorials/04-streaming.md)
  - [Cost Optimization](docs/tutorials/05-cost-optimization.md)
- **[Examples](docs/examples/)** - Code samples you can copy/paste

## Development

```bash
# Clone repository
git clone https://github.com/gmelli/llm-connectivity.git
cd llm-connectivity

# Install dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/unit

# Run live tests (they need your API keys and cost money)
pytest tests/integration

# Run linting
ruff check .
black --check .
mypy src/
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions welcome! Please open an [issue](https://github.com/gmelli/llm-connectivity/issues) or a pull request.

## Acknowledgments

Built with insights from the [AGET Framework](https://github.com/aget-framework) research project.
