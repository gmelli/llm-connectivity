# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Checked on 2026-12-26 with one live call per feature for OpenAI and Google, Google through `google-genai`. Claude has not been tested with live calls yet.

### Changed
- **Google library**: `google-genai` replaces `google-generativeai`, which Google no longer supports. Extra arguments of `chat()` and `chat_stream()` are now the fields of its `GenerateContentConfig`, and those of `embed()` the fields of its `EmbedContentConfig`. So `request_options={"timeout": 30}` becomes `http_options={"timeout": 30000}`, in milliseconds. `raw_response` and `raw_chunk` have the types of the new library
- **Google `task_type`** for `embed()` must be a full name such as `"RETRIEVAL_DOCUMENT"`, in upper or lower case. Short names such as `"document"` are no longer translated, and numbers raise `ValidationError`
- **Google `raw_response`** of `embed()` is a list, with one reply per request, when there are more than 100 texts
- **Google token counts** are the real ones, with thinking as output. They were estimated without thinking, so `cost` is higher now. For `embed()` on Python 3.9 and 3.10 they are still estimated, because the library for those versions leaves them out
- **Google's code execution tool**: `content` holds only the text. Read the code and its result from `raw_response`, and pass the tool as `tools=[{"code_execution": {}}]`
- **Missing API key**: every adapter raises `AuthenticationError` when it is created. Before, OpenAI raised `openai.OpenAIError`, Google `ValueError`, and Anthropic `ProviderError` on the first request. The new error is still a `ValueError`, but no longer an `OpenAIError`
- **Retries**: `ValidationError` is no longer retried, and a timeout only once
- **Google errors** are mapped by status code. Status 403 now raises `AuthenticationError`. A parameter that the library cannot send raises `ValidationError`
- **Status 408 and 504** raise `NetworkError`. Before, most of them raised `ProviderError`
- **Model names**: a model of another provider than the client's raises `ValueError`. Before, it was sent to the client's provider
- **Output**: the package itself prints nothing. Token estimates and retries go to the `llm_connectivity` logger
- **Retired models**: Claude 2, 3 and 3.5, gpt-4, gpt-4-turbo, gpt-3.5-turbo, Gemini 1.5 and Gemini 2.0 are shut down and raise `ModelNotFoundError`. gpt-4o and gpt-4o-mini shut down on 2027-01-14. Update the model names in your code
- **Small `max_tokens` values**: current models think first, and thinking counts against the limit. Use 1000 or more
- **Default models** of the adapters: gpt-6-luna, claude-opus-5-6 and gemini-3.8-flash
- **Google embeddings** use gemini-embedding-001 by default. They cannot be compared with those of text-embedding-004, so stored ones must be created again
- **Claude**: `temperature` is ignored with a `UserWarning`, because Claude no longer accepts one. `max_tokens` is 16000 when not set
- **OpenAI models** (`gpt-*`, `chatgpt-*`, `o1` and later): `max_tokens` is sent as `max_completion_tokens`, and `temperature` only when it is not 1.0. Many of these models raise `ValidationError` for other values. Any other model name, for example with your own `base_url`, gets both parameters as before
- **Timeout**: 600 seconds by default, before 60. The Google adapter ignored `timeout` and now uses it. Below 10 seconds it still tells Google 10, because users report that Google refuses less
- **Google `temperature`** is sent only when it is not 1.0, the default of the current models
- **`cost`** is `None` for a model without a listed price, such as Gemini 2.5 Pro and Flash. Before, a similar name could get the price of another model
- **Errors**: an invalid `max_tokens` raises `ValidationError`, no longer `ContextWindowExceededError`
- **Response classes**: `ChatResponse` and `EmbeddingResponse` are now the same class for all providers, and `provider` is `"openai"` by default. If you create these objects yourself for Google or Claude, for example in tests, pass `provider`
- **Dependencies**: `openai>=1.55.3,<4`, `anthropic>=0.40.0,<3`, `google-genai>=1.39.0,<4` and `pydantic>=2.9.0`

### Added
- `finish_reason` on `ChatResponse`. `"length"` (OpenAI) or `"max_tokens"` (Anthropic, Google) means that the reply was cut off and may be empty
- Prices for the current models of the three providers
- `InsufficientCreditsError` is raised for OpenAI's `insufficient_quota`, Anthropic's `billing_error` and monthly spend cap (`enforced_spend_limit_reached`), and HTTP status 402. It is not retried
- `RequestTimeoutError`, a `NetworkError` for timeouts
- `base_url` and `max_retries` for the Google adapter
- JSON output for Google, with `response_mime_type` and `response_schema`
- `close()` on the client and the adapters. `LLMClient` also works in a `with` statement

### Fixed
- `max_retries` was ignored. `0` now turns retries off
- An overloaded Google model (status 503) raised `ModelNotFoundError` and was not retried
- Two Google adapters with different keys both used the last key
- A model such as `meta-llama/Llama-3.3-70B` lost the part before the slash when the client was created with a provider object
- `embed()` sent the chat model of the client to the embeddings endpoint. It now uses the default embedding model
- Claude and Google replies were not instances of the exported `ChatResponse` and `StreamChunk`
- An OpenAI embedding model could get the price of another model with a similar name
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
