# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Checked on 2026-12-25 with one live call per feature for OpenAI and Google. Claude has not been tested with live calls yet.

### Changed
- **Retired models**: Claude 2, 3 and 3.5, gpt-4, gpt-4-turbo, gpt-3.5-turbo, Gemini 1.5 and Gemini 2.0 are shut down and raise `ModelNotFoundError`. gpt-4o and gpt-4o-mini shut down on 2027-01-14. Update the model names in your code
- **Small `max_tokens` values**: current models think first, and thinking counts against the limit. Use 1000 or more
- **Default models** of the adapters: gpt-6-luna, claude-opus-5-6 and gemini-3.8-flash
- **Google embeddings** use gemini-embedding-001 by default. They cannot be compared with those of text-embedding-004, so stored ones must be created again
- **Claude**: `temperature` is ignored with a `UserWarning`, because Claude no longer accepts one. `max_tokens` is 16000 when not set
- **OpenAI models** (`gpt-*`, `chatgpt-*`, `o1` and later): `max_tokens` is sent as `max_completion_tokens`, and `temperature` only when it is not 1.0. Many of these models raise `ValidationError` for other values. Any other model name, for example with your own `base_url`, gets both parameters as before
- **Timeout** of the OpenAI and Anthropic adapters: 600 seconds by default, before 60. The Google adapter still ignores `timeout`
- **`cost`** is `None` for a model without a listed price, such as Gemini 2.5 Pro and Flash. Before, a similar name could get the price of another model
- **Errors**: an invalid `max_tokens` raises `ValidationError` for OpenAI and Anthropic, no longer `ContextWindowExceededError`
- **Dependencies**: `openai>=1.55.3,<4`, `anthropic>=0.40.0,<3`, `google-generativeai>=0.5.4` and `pydantic>=2.4.2`

### Added
- `finish_reason` on `ChatResponse`. `"length"` (OpenAI) or `"max_tokens"` (Anthropic, Google) means that the reply was cut off and may be empty
- Prices for the current models of the three providers

### Fixed
- Every Claude call failed with Anthropic SDK 1.0 and later
- Claude calls through `LLMClient` failed when `max_tokens` was not set
- Claude does not accept a system message at the start of `messages`. It is now sent in the `system` parameter
- Claude replies that start with a thinking block could not be read
- `LLMClient(provider=...)` sent gpt-4o to every provider when you did not name a model
- Streams did not report that a reply was cut off. The last chunk now has the real `finish_reason`
- Google streams failed with `ValidationError` when a chunk had no text
- Google replies that were cut off before any text were reported as blocked by safety filters
- gpt-4o-mini got the price of gpt-4o, and the gpt-4o price was out of date
- `__version__` was 0.0.1

## [0.1.0-alpha] - 2025-11-14

### Added
- **Chat completion API** with unified interface across providers
  - OpenAI support (GPT-4o, GPT-4o-mini, GPT-3.5-turbo)
  - Anthropic support (Claude 3.5 Sonnet, Claude 3 Opus/Sonnet/Haiku)
  - Google support (Gemini 2.5 Pro/Flash, Gemini 2.0 Flash)
- **Streaming API** for token-by-token responses
  - Consistent StreamChunk format across all providers
  - Real-time progress tracking
- **Embeddings API** (OpenAI and Google only)
  - Text-embedding-3-small/large support (OpenAI)
  - Gemini embedding models support (Google)
- **Provider switching** with <1 line of code change
  - Model string format: `"provider/model-name"`
  - Same code works across all providers (live tests: OpenAI and Google)
- **Error handling** with unified exception hierarchy
  - 8 exception types covering all common failure modes
  - Automatic retry with differentiated exponential backoff
  - Rate limit, network, and validation error handling
- **Cost tracking** built-in for all supported models
  - Automatic cost calculation per request
  - Token usage monitoring (prompt, completion, total)
  - Pricing data for all supported models
- **Comprehensive test suite**
  - 97% code coverage (134 tests total)
  - 122 unit tests (100% provider-agnostic)
  - 12 integration tests (real API validation)
  - Provider switching proof (<1 line change verified)
- **Complete documentation**
  - 5 tutorials (basic usage, provider switching, error handling, streaming, cost optimization)
  - 5 working examples (tested, copy/paste ready)
  - Full API reference (10K+ documentation)
  - PyPI-ready README (4.2K enhanced content)
- **CI/CD automation**
  - GitHub Actions workflows (test, lint, publish)
  - Multi-python testing (3.9, 3.10, 3.11, 3.12)
  - Code quality checks (Black, Ruff, mypy)
  - Automated PyPI publishing on release
  - Codecov integration (97% coverage reporting)

### Notes
- This is an **alpha release** - APIs may change before v1.0.0
- Tested with live calls: chat and streaming with GPT-4o-mini, and chat with Gemini 2.5 Flash. Claude, Google streaming and embeddings were covered only by tests with a mocked SDK *(corrected 2026-12-25)*
- Newer 2025 models may work via model strings but are not explicitly tested
- Report issues at: https://github.com/gmelli/llm-connectivity/issues

## [0.0.1] - 2025-11-14

### Added
- Initial repository structure
- Project documentation (README, LICENSE)
- Package scaffolding (pyproject.toml, src/ layout)
- MIT License

### Development Setup
- Python 3.9+ support
- Modern packaging with pyproject.toml
- Testing framework (pytest)
- Code quality tools (black, ruff, mypy)

[Unreleased]: https://github.com/gmelli/llm-connectivity/compare/v0.1.0-alpha...HEAD
[0.1.0-alpha]: https://github.com/gmelli/llm-connectivity/compare/2b69a0c...v0.1.0-alpha
[0.0.1]: https://github.com/gmelli/llm-connectivity/commit/2b69a0c
