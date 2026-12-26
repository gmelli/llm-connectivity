"""Run the real provider SDKs against a local stand-in for their APIs.

Mocked SDK clients accept any argument, so they cannot notice an SDK release that
drops a parameter, or a model that has been shut down. These tests can. Nothing
leaves the machine.
"""

import json
import logging
import os
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version

import pytest
from google.genai import types
from pydantic import BaseModel

import llm_connectivity
from llm_connectivity import LLMClient
from llm_connectivity.errors import (
    AuthenticationError,
    ContextWindowExceededError,
    InsufficientCreditsError,
    LLMError,
    ModelNotFoundError,
    NetworkError,
    ProviderError,
    RateLimitError,
    RequestTimeoutError,
    ValidationError,
)
from llm_connectivity.providers import anthropic_adapter, google_adapter, openai_adapter
from llm_connectivity.providers.anthropic_adapter import AnthropicAdapter
from llm_connectivity.providers.google_adapter import GoogleAdapter
from llm_connectivity.providers.openai_adapter import OpenAIAdapter

MESSAGES = [{"role": "user", "content": "Hello"}]
RETIRED = {"claude-3-opus-20240229", "claude-3-haiku-20240307", "gpt-4", "gpt-3.5-turbo"}
RETIRED |= {"gemini-1.5-pro", "gemini-2.0-flash"}
GOOGLE_FIELDS = {"contents", "generationConfig", "safetySettings", "tools", "requests"}
real_sleep = time.sleep  # The fixture replaces the one that retries wait with


class FakeAPI:
    """What the server received, and what it answers next."""

    def __init__(self):
        self.requests = []
        self.paths = []
        self.keys = []
        self.server_timeouts = []  # What the Google library tells the server, in seconds
        self.stop_reason = None
        self.error = None  # (status, message)
        self.error_code = None
        self.error_type = "e"
        self.error_details = None
        self.delay = 0.0  # Seconds before each reply
        self.google_reply = None  # Parts of the next reply, instead of the usual text
        self.google_usage = True

    def rejection(self, claude, body):
        """Return (status, message) for a request the real API would refuse."""
        if self.error:
            return self.error
        if "input" in body:  # Embeddings of OpenAI
            chat_model = body["model"].startswith("gpt")
            return (404, f"model: {body['model']}") if chat_model else None
        if body["model"] in RETIRED or body["model"].startswith("claude") != claude:
            return 404, f"model: {body['model']}"
        if claude:
            if body["messages"][0]["role"] != "user":
                return 400, "messages: first message must use the user role"
            if not isinstance(body.get("max_tokens"), int):
                return 400, "max_tokens: Field required"
            for name in ("temperature", "top_p", "top_k"):
                if name in body:
                    return 400, f"{name}: Extra inputs are not permitted"
        elif "llama" in body["model"]:
            return None  # Another model behind an OpenAI-compatible server
        elif "max_tokens" in body:
            return 400, "Unsupported parameter: 'max_tokens'"
        elif body.get("temperature", 1) != 1:
            return 400, "Unsupported value: 'temperature'"
        return None

    def google_rejection(self, path, body):
        """The same for Google, which has the model in the path."""
        if self.error:
            return self.error
        model, _, method = path.partition("?")[0].rpartition("/")[2].partition(":")
        if model in RETIRED or not model.startswith("gemini"):
            return 404, f"models/{model} is not found for API version v1beta"
        if ("embedding" in model) != (method == "batchEmbedContents"):
            return 404, f"models/{model} is not supported for {method}"
        if set(body) - GOOGLE_FIELDS:
            return 400, f"Unknown name: {set(body) - GOOGLE_FIELDS}"
        if len(body.get("requests", [])) > 100:
            return 400, "at most 100 requests can be in one batch"
        return None

    def google_reply_to(self, path, body):
        if "requests" in body:
            values = [[float(n), 0.5] for n in range(len(body["requests"]))]
            usage = {"usageMetadata": {"promptTokenCount": 7}} if self.google_usage else {}
            return {"embeddings": [{"values": v} for v in values], **usage}
        usage = {
            "promptTokenCount": 8,
            "toolUsePromptTokenCount": 2,
            "candidatesTokenCount": 5,
            "thoughtsTokenCount": 15,
            "totalTokenCount": 30,
        }

        def reply(parts, reason=None):
            candidate = {"index": 0, "content": {"role": "model", "parts": parts}}
            if reason:
                candidate["finishReason"] = reason
            counts = {"usageMetadata": usage} if self.google_usage else {}
            return {"candidates": [candidate], "modelVersion": "gemini-x", **counts}

        reason = self.stop_reason or "STOP"
        signed = {"text": "there", "thoughtSignature": "c2lnbmVk"}
        parts = self.google_reply
        if "streamGenerateContent" not in path:
            if parts is None:
                parts = [{"text": "Let me think", "thought": True}, {"text": "Hi "}, signed]
            return reply(parts, reason)
        chunks = [reply([{"text": "Hi "}]), reply([signed])] if parts is None else []
        chunks.append(reply(parts or [], None if reason == "NONE" else reason))
        return "".join(f"data: {json.dumps(chunk)}\r\n\r\n" for chunk in chunks)

    def claude_reply(self, body):
        message = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "stop_reason": self.stop_reason or "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 20},
        }
        # Current Claude models think first, so text is not the first block.
        thinking = {"type": "thinking", "thinking": "", "signature": "sig"}
        if not body.get("stream"):
            return {**message, "content": [thinking, {"type": "text", "text": "Hi there"}]}
        start = {**message, "content": [], "stop_reason": None}
        events = [
            {"type": "message_start", "message": start},
            {"type": "content_block_start", "index": 0, "content_block": thinking},
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "text", "text": ""},
            },
        ]
        for text in ("Hi ", "there"):
            delta = {"type": "text_delta", "text": text}
            events.append({"type": "content_block_delta", "index": 1, "delta": delta})
        events += [
            {"type": "content_block_stop", "index": 1},
            {
                "type": "message_delta",
                "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None},
                "usage": {"output_tokens": 20},
            },
            {"type": "message_stop"},
        ]
        return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)

    def openai_reply(self, body):
        if "input" in body:
            data = [
                {"object": "embedding", "index": n, "embedding": [float(n), 0.5]}
                for n in range(len(body["input"]))
            ]
            usage = {"prompt_tokens": 7, "total_tokens": 7}
            return {"object": "list", "data": data, "model": body["model"], "usage": usage}
        base = {"id": "chatcmpl-1", "created": 1, "model": body["model"]}
        reason = self.stop_reason or "stop"
        if not body.get("stream"):
            message = {"role": "assistant", "content": "Hi there"}
            return {
                **base,
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": reason, "message": message}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            }
        chunks = [{**base, "object": "chat.completion.chunk", "choices": []}]
        for delta, finish in (
            ({"content": "Hi "}, None),
            ({"content": "there"}, None),
            ({}, reason),
        ):
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            chunks.append({**base, "object": "chat.completion.chunk", "choices": [choice]})
        return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


@pytest.fixture
def api(monkeypatch):
    fake = FakeAPI()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append(body)
            fake.paths.append(self.path)
            fake.keys.append(self.headers.get("x-goog-api-key"))
            fake.server_timeouts.append(self.headers.get("X-Server-Timeout"))
            real_sleep(fake.delay)
            claude = self.path.endswith("/messages")
            google = self.path.startswith("/v1beta/")
            if google:
                rejected = fake.google_rejection(self.path, body)
            else:
                rejected = fake.rejection(claude, body)
            if rejected:
                status, message = rejected
                error = {"type": fake.error_type, "message": message, "code": fake.error_code}
                if fake.error_details:
                    error["details"] = fake.error_details
                reply = {"type": "error", "error": error}
                if google:
                    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo"}]
                    details[0]["reason"] = fake.error_code
                    error = {"code": status, "message": message, "status": "X"}
                    reply = {"error": {**error, "details": details}}
            else:
                status = 200
                if google:
                    reply = fake.google_reply_to(self.path, body)
                else:
                    reply = fake.claude_reply(body) if claude else fake.openai_reply(body)
            streaming = isinstance(reply, str)
            data = (reply if streaming else json.dumps(reply)).encode()
            self.send_response(status)
            content_type = "text/event-stream" if streaming else "application/json"
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            try:
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass  # The client stopped waiting

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", fake.url)
    monkeypatch.setenv("OPENAI_BASE_URL", f"{fake.url}/v1")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", fake.url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_AI_API_KEY", "test-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr("llm_connectivity.retry.time.sleep", lambda seconds: None)
    yield fake
    server.shutdown()
    server.server_close()


CURRENT = [
    "anthropic/claude-opus-5-6",
    "anthropic/claude-haiku-5-5",
    "openai/gpt-6-luna",
    "google/models/gemini-3.8-flash",
    "google/gemini-3.5-flash-lite",
]
ONE_EACH = [CURRENT[0], CURRENT[2], CURRENT[3]]
ADAPTERS = [AnthropicAdapter, OpenAIAdapter, GoogleAdapter]


@pytest.mark.parametrize("model", CURRENT)
def test_chat(model, api):
    response = LLMClient(model=model).chat(MESSAGES)

    assert response.content == "Hi there"
    assert response.usage == {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
    assert response.cost > 0
    assert response.finish_reason in ("end_turn", "stop")


@pytest.mark.parametrize("model", CURRENT)
def test_chat_stream(model, api):
    chunks = list(LLMClient(model=model).chat_stream(MESSAGES, max_tokens=500))
    text = "".join(chunk.content for chunk in chunks)
    assert text == "Hi there"


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_provider_object_uses_its_own_default_model(adapter, api):
    client = LLMClient(provider=adapter())
    assert client.chat(MESSAGES).content == "Hi there"
    assert "".join(chunk.content for chunk in client.chat_stream(MESSAGES)) == "Hi there"


def test_claude_warns_about_a_temperature_and_does_not_send_it(api):
    client = LLMClient(model="anthropic/claude-opus-5-6")
    with pytest.warns(UserWarning, match="temperature"):
        client.chat(MESSAGES, temperature=0.2)
    with pytest.warns(UserWarning, match="temperature"):
        list(client.chat_stream(MESSAGES, temperature=0.2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        client.chat(MESSAGES)

    assert all("temperature" not in request for request in api.requests)


def test_openai_passes_on_a_temperature(api):
    with pytest.raises(ValidationError, match="temperature"):
        LLMClient(model="openai/gpt-6-luna").chat(MESSAGES, temperature=0.2)


def test_max_tokens_reaches_each_provider(api):
    LLMClient(model="anthropic/claude-opus-5-6").chat(MESSAGES, max_tokens=700)
    LLMClient(model="openai/gpt-6-luna").chat(MESSAGES, max_tokens=700)
    google = LLMClient(model="google/models/gemini-3.8-flash")
    google.chat(MESSAGES, max_tokens=700)
    list(google.chat_stream(MESSAGES, max_tokens=700))
    assert api.requests[0]["max_tokens"] == 700
    assert api.requests[1]["max_completion_tokens"] == 700
    assert api.requests[2]["generationConfig"] == {"maxOutputTokens": 700}
    assert api.requests[3]["generationConfig"] == {"maxOutputTokens": 700}


def test_other_models_behind_an_openai_compatible_server(api):
    adapter = OpenAIAdapter(base_url=f"{api.url}/v1")
    assert adapter.chat(MESSAGES, model="meta/llama-4", max_tokens=700).content == "Hi there"
    assert adapter.chat(MESSAGES, model="openai/gpt-6-luna", max_tokens=700).cost > 0

    # The old name and an explicit default temperature, as before
    assert api.requests[0]["max_tokens"] == 700
    assert api.requests[0]["temperature"] == 1.0
    assert api.requests[1]["max_completion_tokens"] == 700


def test_system_message_works_for_all_providers(api):
    messages = [{"role": "system", "content": "Be brief."}, *MESSAGES]
    for model in CURRENT:
        client = LLMClient(model=model)
        assert client.chat(messages).content == "Hi there"
        assert "".join(chunk.content for chunk in client.chat_stream(messages)) == "Hi there"

    assert api.requests[0]["system"] == "Be brief."
    assert [message["role"] for message in api.requests[0]["messages"]] == ["user"]
    assert len(messages) == 2  # The caller's list is left alone


@pytest.mark.parametrize(
    "own,expected",
    [
        ("Own.", "Be brief.\n\nOwn."),
        (
            [{"type": "text", "text": "Own."}],
            [{"type": "text", "text": "Be brief."}, {"type": "text", "text": "Own."}],
        ),
    ],
)
def test_system_message_and_system_parameter_are_both_sent(own, expected, api):
    messages = [{"role": "system", "content": "Be brief."}, *MESSAGES]
    LLMClient(model="anthropic/claude-opus-5-6").chat(messages, system=own)
    assert api.requests[0]["system"] == expected


def test_explicit_zero_max_tokens_is_kept(api):
    client = LLMClient(model="anthropic/claude-opus-5-6")
    client.chat(MESSAGES, max_tokens=0)
    list(client.chat_stream(MESSAGES, max_tokens=0))
    assert [request["max_tokens"] for request in api.requests] == [0, 0]


@pytest.mark.parametrize("model", ["o3-mini", "chatgpt-4o-latest", "ft:gpt-6-luna:org::id"])
def test_openai_model_names_get_the_new_parameter(model, api):
    OpenAIAdapter().chat(MESSAGES, model=model, max_tokens=700)
    assert api.requests[0]["max_completion_tokens"] == 700


def test_too_long_input_is_recognised_by_its_code(api):
    api.error = (400, "Input tokens exceed the configured limit of 272000 tokens.")
    api.error_code = "context_length_exceeded"
    with pytest.raises(ContextWindowExceededError):
        LLMClient(model="openai/gpt-6-luna").chat(MESSAGES)
    assert len(api.requests) == 1


def test_version_matches_the_package():
    assert llm_connectivity.__version__ == version("llm-connectivity")


@pytest.mark.parametrize(
    "model,reason",
    [
        ("anthropic/claude-opus-5-6", "max_tokens"),
        ("openai/gpt-6-luna", "length"),
        ("google/models/gemini-3.8-flash", "max_tokens"),
    ],
)
def test_a_reply_that_was_cut_off_says_so(model, reason, api):
    api.stop_reason = "MAX_TOKENS" if model.startswith("google") else reason
    client = LLMClient(model=model)
    assert client.chat(MESSAGES).finish_reason == reason
    assert list(client.chat_stream(MESSAGES))[-1].finish_reason == reason


@pytest.mark.parametrize(
    "model", ["anthropic/claude-3-opus-20240229", "openai/gpt-4", "google/models/gemini-1.5-pro"]
)
def test_retired_model_is_reported_as_not_found(model, api):
    with pytest.raises(ModelNotFoundError):
        LLMClient(model=model).chat(MESSAGES)


@pytest.mark.parametrize("model", ["anthropic/claude-opus-5-6", "openai/gpt-6-luna"])
@pytest.mark.parametrize(
    "error,expected",
    [
        ((401, "invalid key"), AuthenticationError),
        ((402, "pay first"), InsufficientCreditsError),
        ((408, "too slow"), RequestTimeoutError),
        ((504, "too slow"), RequestTimeoutError),
        ((503, "The model is overloaded"), ProviderError),
        ((429, "slow down"), RateLimitError),
        ((400, "context length exceeded"), ContextWindowExceededError),
        ((400, "prompt is too long: 9 tokens > 8 maximum"), ContextWindowExceededError),
        ((400, "bad value"), ValidationError),
        ((400, "max_tokens: too large"), ValidationError),
    ],
)
def test_api_errors_are_mapped(model, error, expected, api):
    api.error = error
    with pytest.raises(expected):
        LLMClient(model=model).chat(MESSAGES)


@pytest.mark.parametrize(
    "adapter,model,cost",
    [
        (OpenAIAdapter, "gpt-4o-mini-2024-07-18", 0.75),
        (OpenAIAdapter, "gpt-4o", 12.5),
        (OpenAIAdapter, "openai/gpt-6-luna", 0.6),
        (OpenAIAdapter, "gpt-4.1", None),
        (AnthropicAdapter, "claude-opus-5-6", 24.0),
        (AnthropicAdapter, "claude-opus-5", None),
        (GoogleAdapter, "models/gemini-2.5-flash-lite", 0.5),
        (GoogleAdapter, "models/gemini-2.5-pro", None),
    ],
)
def test_cost_uses_the_price_of_that_model(adapter, model, cost):
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    result = adapter(api_key="test-key")._calculate_cost(usage, model)
    assert result == (None if cost is None else pytest.approx(cost))


@pytest.mark.parametrize(
    "error,reason,expected",
    [
        ((400, "API key not valid."), "API_KEY_INVALID", AuthenticationError),
        ((401, "no key"), None, AuthenticationError),
        ((403, "Your API key was reported as leaked."), None, AuthenticationError),
        ((402, "Your prepayment credits are depleted."), None, InsufficientCreditsError),
        ((404, "models/x is not found"), None, ModelNotFoundError),
        ((429, "You exceeded your current quota"), None, RateLimitError),
        ((400, "The input token count (9) exceeds the maximum"), None, ContextWindowExceededError),
        ((400, "maxOutputTokens must be positive"), None, ValidationError),
        ((400, "Invalid value for the model"), None, ValidationError),
        ((500, "The model had an internal error 404"), None, ProviderError),
        ((503, "The model is overloaded. Please try again later."), None, ProviderError),
        ((504, "Deadline Exceeded"), None, RequestTimeoutError),
    ],
)
def test_google_errors_are_mapped_by_status(error, reason, expected, api):
    api.error, api.error_code = error, reason
    client = LLMClient(model="google/models/gemini-3.8-flash")
    with pytest.raises(LLMError) as caught:
        client.chat(MESSAGES)
    assert type(caught.value) is expected
    assert caught.value.provider == "google"
    with pytest.raises(expected):
        list(client.chat_stream(MESSAGES))
    with pytest.raises(expected):
        client.embed("Hello")


# ---------- Retries


@pytest.mark.parametrize("model", ONE_EACH)
@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("max_retries", [None, 0, 1, 5])
def test_max_retries_is_honoured(model, status, max_retries, api):
    api.error = (status, "try again later")
    options = {} if max_retries is None else {"max_retries": max_retries}
    with pytest.raises((RateLimitError, ProviderError)):
        LLMClient(model=model, **options).chat(MESSAGES)
    assert len(api.requests) == 1 + (3 if max_retries is None else max_retries)


@pytest.mark.parametrize("model", ONE_EACH)
@pytest.mark.parametrize("status", [400, 401, 402, 404])
def test_a_request_that_cannot_succeed_is_sent_once(model, status, api):
    api.error = (status, "no")
    with pytest.raises(LLMError):
        LLMClient(model=model).chat(MESSAGES)
    assert len(api.requests) == 1


@pytest.mark.parametrize("model", ONE_EACH)
def test_timeout_works_and_is_retried_once(model, api):
    api.delay = 0.6
    with pytest.raises(NetworkError) as caught:
        LLMClient(model=model, timeout=0.2, max_retries=5).chat(MESSAGES)
    assert type(caught.value) is RequestTimeoutError
    assert len(api.requests) == 2


@pytest.mark.parametrize("model", ONE_EACH)
def test_a_timeout_is_not_retried_with_max_retries_0(model, api):
    api.delay = 0.6
    with pytest.raises(RequestTimeoutError):
        LLMClient(model=model, timeout=0.2, max_retries=0).chat(MESSAGES)
    assert len(api.requests) == 1


@pytest.mark.parametrize("model", ONE_EACH)
def test_no_server_is_a_network_error(model, api):
    url = "http://127.0.0.1:1"
    with pytest.raises(NetworkError) as caught:
        LLMClient(model=model, base_url=url, max_retries=0).chat(MESSAGES)
    assert type(caught.value) is NetworkError


def test_an_empty_openai_account_is_not_a_rate_limit(api):
    api.error = (429, "You exceeded your current quota")
    api.error_code = "insufficient_quota"
    with pytest.raises(InsufficientCreditsError):
        LLMClient(model="openai/gpt-6-luna").chat(MESSAGES)
    assert len(api.requests) == 1


@pytest.mark.parametrize(
    "error_type,expected",
    [("billing_error", InsufficientCreditsError), ("timeout_error", RequestTimeoutError)],
)
def test_anthropic_error_types(error_type, expected, api):
    api.error = (500, "see the type")
    api.error_type = error_type
    with pytest.raises(expected):
        LLMClient(model="anthropic/claude-opus-5-6").chat(MESSAGES)


@pytest.mark.parametrize(
    "code,expected,requests",
    [
        ("enforced_spend_limit_reached", InsufficientCreditsError, 1),
        ("schema_compilation_rate_limit_exceeded", RateLimitError, 4),
    ],
)
def test_the_spend_cap_of_anthropic_is_not_a_rate_limit(code, expected, requests, api):
    api.error = (429, "You have reached your API usage limits")
    api.error_type = "rate_limit_error"
    api.error_details = {"error_code": code}
    with pytest.raises(expected):
        LLMClient(model="anthropic/claude-opus-5-6").chat(MESSAGES)
    assert len(api.requests) == requests


@pytest.mark.parametrize("model", ONE_EACH)
def test_nothing_is_printed(model, api, capfd, caplog):
    caplog.set_level(logging.DEBUG, logger="llm_connectivity")
    client = LLMClient(model=model, max_retries=1)
    client.chat(MESSAGES)
    list(client.chat_stream(MESSAGES))
    api.error = (503, "overloaded")
    with pytest.raises(ProviderError):
        client.chat(MESSAGES)

    assert capfd.readouterr() == ("", "")
    # Without logging set up, Python prints warnings, also those of the provider's library
    assert all(record.levelno < logging.WARNING for record in caplog.records)
    logged = [record.getMessage() for record in caplog.records]
    assert sum("Estimated prompt tokens" in message for message in logged) == 4
    assert [message for message in logged if "Retry" in message] == [
        "Retry 1/1 after 1.0s (ProviderError)"
    ]


# ---------- Keys, models and response types


@pytest.fixture
def no_keys(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith(("ANTHROPIC_", "OPENAI_", "GOOGLE_", "GEMINI_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))  # Not the Anthropic login of this machine


@pytest.mark.parametrize("model", ONE_EACH)
def test_missing_key(model, no_keys):
    with pytest.raises(AuthenticationError, match="_API_KEY not set"):
        LLMClient(model=model)
    with pytest.raises(ValueError):  # What the Google adapter raised before
        LLMClient(model=model)


def test_unusable_anthropic_login(no_keys, monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))  # Without the files
    with pytest.raises(AuthenticationError):
        AnthropicAdapter()


def test_anthropic_token_is_enough(api, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "test-token")
    client = LLMClient(model="anthropic/claude-opus-5-6")
    assert client.chat(MESSAGES).content == "Hi there"
    if hasattr(client.provider.client, "credentials"):  # Not in the oldest releases
        monkeypatch.setenv("ANTHROPIC_API_KEY", "")  # As good as not set
        assert AnthropicAdapter().chat(MESSAGES).content == "Hi there"


def test_only_a_provider_prefix_is_removed(api):
    client = LLMClient(provider=OpenAIAdapter(base_url=f"{api.url}/v1"))
    client.chat(MESSAGES, model="meta-llama/Llama-3.3-70B")
    client.chat(MESSAGES, model="openai/meta-llama/Llama-3.3-70B")
    list(client.chat_stream(MESSAGES, model="meta-llama/Llama-3.3-70B"))
    client.embed("Hello", model="BAAI/bge-m3")
    client.chat(MESSAGES, model="openai/gpt-6-luna")
    llama = "meta-llama/Llama-3.3-70B"
    assert [request["model"] for request in api.requests] == [
        *[llama] * 3,
        "BAAI/bge-m3",
        "gpt-6-luna",
    ]


def test_google_model_path_is_kept(api):
    LLMClient(provider=GoogleAdapter()).chat(MESSAGES, model="models/gemini-3.8-flash")
    assert api.paths == ["/v1beta/models/gemini-3.8-flash:generateContent"]


@pytest.mark.parametrize(
    "client",
    [lambda: LLMClient(provider=OpenAIAdapter()), lambda: LLMClient(model="openai/gpt-6-luna")],
)
def test_model_of_another_provider_is_refused(client, api):
    client = client()
    for call in (
        lambda: client.chat(MESSAGES, model="anthropic/claude-opus-5-6"),
        lambda: list(client.chat_stream(MESSAGES, model="google/models/gemini-3.8-flash")),
        lambda: client.embed("Hello", model="google/models/gemini-embedding-001"),
    ):
        with pytest.raises(ValueError, match="but this client sends requests to openai"):
            call()
    assert not api.requests


def test_embed_uses_an_embedding_model(api):
    def model_used(model):
        LLMClient(model=model).embed("Hello")
        return api.requests[-1].get("model") or api.paths[-1]

    default = "text-embedding-3-small"
    assert model_used("openai/gpt-6-luna") == default
    assert model_used("openai/ft:gpt-6-luna:org::id") == default
    assert model_used("openai/text-embedding-3-large") == "text-embedding-3-large"
    assert model_used("openai/BAAI/bge-m3") == "BAAI/bge-m3"  # A model on your own server
    google_default = "/v1beta/models/gemini-embedding-001:batchEmbedContents"
    assert model_used("google/models/gemini-3.8-flash") == google_default
    assert model_used("google/gemini-embedding-001") == google_default


def test_openai_makes_one_embedding_per_text(api):
    client = LLMClient(model="openai/text-embedding-3-small")
    response = client.embed(["Hello", "World"])
    assert response.embeddings == [[0.0, 0.5], [1.0, 0.5]]
    assert response.usage == {"prompt_tokens": 7, "total_tokens": 7}
    assert response.cost == pytest.approx(7 * 0.02 / 1_000_000)
    assert client.embed("Hello").embeddings == [[0.0, 0.5]]


@pytest.mark.parametrize("model", ONE_EACH)
def test_replies_are_the_exported_classes(model, api):
    client = LLMClient(model=model)
    assert type(client.chat(MESSAGES)) is llm_connectivity.ChatResponse
    assert {type(c) for c in client.chat_stream(MESSAGES)} == {llm_connectivity.StreamChunk}


def test_old_import_paths_of_the_response_classes():
    for module in (anthropic_adapter, google_adapter, openai_adapter):
        assert module.ChatResponse is llm_connectivity.ChatResponse
        assert module.StreamChunk is llm_connectivity.StreamChunk
    for module in (google_adapter, openai_adapter):
        assert module.EmbeddingResponse is llm_connectivity.EmbeddingResponse


def test_openai_embedding_price_is_the_one_of_that_model():
    adapter = OpenAIAdapter(api_key="test-key")
    usage = {"prompt_tokens": 1_000_000}
    assert adapter._calculate_embedding_cost(usage, "openai/text-embedding-3-large") == 0.13
    assert adapter._calculate_embedding_cost(usage, "text-embedding-3-large-instruct") is None


@pytest.mark.parametrize("model", ONE_EACH)
def test_close(model, api):
    with LLMClient(model=model, max_retries=0) as client:
        client.chat(MESSAGES)
    with pytest.raises(LLMError):
        client.chat(MESSAGES)
    assert len(api.requests) == 1


class City(BaseModel):
    name: str


class TestGoogle:
    """What only the Google adapter has to deal with."""

    @pytest.fixture
    def adapter(self, api):
        return GoogleAdapter()

    def test_request(self, adapter, api):
        adapter.chat([{"role": "system", "content": "Be brief."}, *MESSAGES])
        list(adapter.chat_stream(MESSAGES))

        text = "Be brief.\n\nUser: Hello"
        assert api.requests[0]["contents"] == [{"role": "user", "parts": [{"text": text}]}]
        assert {s["threshold"] for s in api.requests[0]["safetySettings"]} == {"BLOCK_NONE"}
        assert len(api.requests[0]["safetySettings"]) == 4
        assert not any(request.get("generationConfig") for request in api.requests)
        assert api.paths == [
            "/v1beta/models/gemini-3.8-flash:generateContent",
            "/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse",
        ]

    def test_temperature_is_sent_only_when_set(self, adapter, api):
        adapter.chat(MESSAGES, temperature=0.2)
        list(adapter.chat_stream(MESSAGES, temperature=0.0))
        sent = [request["generationConfig"] for request in api.requests]
        assert sent == [{"temperature": 0.2}, {"temperature": 0.0}]

    def test_json_output(self, adapter, api):
        api.google_reply = [{"text": '{"name": "Rome"}'}]
        response = adapter.chat(
            MESSAGES, response_mime_type="application/json", response_schema=City
        )
        assert json.loads(response.content) == {"name": "Rome"}
        assert response.raw_response.parsed == City(name="Rome")
        sent = api.requests[0]["generationConfig"]
        assert sent["responseMimeType"] == "application/json"
        assert sent["responseSchema"]["properties"]["name"] == {"title": "Name", "type": "STRING"}

    def test_wrong_parameters_are_not_sent(self, adapter, api):
        with pytest.raises(ValidationError, match="no_such_field"):
            adapter.chat(MESSAGES, no_such_field=1)
        with pytest.raises(ValidationError, match="no_such_field"):
            adapter.embed("Hello", no_such_field=1)
        assert not api.requests

    def test_timeout_of_one_call(self, adapter, api):
        api.delay = 0.6
        for call in (adapter.chat, adapter.embed):
            with pytest.raises(RequestTimeoutError):
                call(MESSAGES if call == adapter.chat else "Hello", http_options={"timeout": 200})

    @pytest.mark.parametrize(
        "options,seconds",
        [
            ({}, "600"),
            ({"timeout": 120}, "120"),
            ({"timeout": 5}, "10"),  # Users report that Google refuses less
            ({"timeout": None}, None),
        ],
    )
    def test_timeout_is_given_in_seconds(self, options, seconds, api):
        adapter = GoogleAdapter(**options)
        adapter.chat(MESSAGES)
        list(adapter.chat_stream(MESSAGES))
        adapter.embed("Hello")
        assert api.server_timeouts == [seconds] * 3

    def test_functions_given_as_tools_are_not_called(self, adapter, api):
        called = []

        def weather(city: str) -> str:
            """Tell the weather."""
            called.append(city)
            return "sunny"

        api.google_reply = [{"functionCall": {"name": "weather", "args": {"city": "Rome"}}}]
        response = adapter.chat(MESSAGES, tools=[weather])
        assert (response.content, response.finish_reason) == ("", "stop")
        assert response.raw_response.function_calls[0].args == {"city": "Rome"}
        assert not called
        assert len(api.requests) == 1

    def test_reply_cut_off_while_thinking(self, adapter, api):
        api.google_reply, api.stop_reason = [], "MAX_TOKENS"
        response = adapter.chat(MESSAGES)
        assert (response.content, response.finish_reason) == ("", "max_tokens")
        assert list(adapter.chat_stream(MESSAGES))[-1].finish_reason == "max_tokens"

    def test_empty_reply_is_not_called_blocked(self, adapter, api):
        api.google_reply = []
        response = adapter.chat(MESSAGES)
        assert (response.content, response.finish_reason) == ("", "stop")

    @pytest.mark.parametrize("parts", [[], [{"text": ""}]])
    def test_blocked_reply_is_marked(self, parts, adapter, api):
        api.google_reply, api.stop_reason = parts, "SAFETY"
        response = adapter.chat(MESSAGES)
        assert response.content.startswith("[Response blocked by Google safety filters")
        assert response.finish_reason == "safety"
        chunks = list(adapter.chat_stream(MESSAGES))
        assert [(c.content, c.finish_reason) for c in chunks] == [("", "safety")]

    def test_reason_that_the_library_does_not_know(self, adapter, api):
        api.stop_reason = "BRAND_NEW"
        with pytest.warns(UserWarning, match="BRAND_NEW"):
            assert adapter.chat(MESSAGES).finish_reason == "brand_new"

    def test_blocked_prompt(self, adapter, api, monkeypatch):
        blocked = {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}
        monkeypatch.setattr(api, "google_reply_to", lambda path, body: blocked)
        with pytest.raises(ValidationError, match="PROHIBITED_CONTENT"):
            adapter.chat(MESSAGES)
        assert len(api.requests) == 1
        stream = f"data: {json.dumps(blocked)}\r\n\r\n"
        monkeypatch.setattr(api, "google_reply_to", lambda path, body: stream)
        with pytest.raises(ValidationError, match="PROHIBITED_CONTENT"):
            list(adapter.chat_stream(MESSAGES))

    def test_reply_without_candidates_is_an_error(self, adapter, api, monkeypatch):
        monkeypatch.setattr(api, "google_reply_to", lambda path, body: {})
        with pytest.raises(ProviderError):
            adapter.chat(MESSAGES)

    def test_stream_without_a_reason_is_an_error(self, adapter, api):
        api.stop_reason = "NONE"
        received = []
        with pytest.raises(ProviderError):
            received.extend(adapter.chat_stream(MESSAGES))

    def test_error_inside_a_stream(self, adapter, api, monkeypatch):
        error = {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}
        first = {"candidates": [{"content": {"parts": [{"text": "Hi "}]}}]}
        stream = "".join(f"data: {json.dumps(chunk)}\r\n\r\n" for chunk in (first, error))
        monkeypatch.setattr(api, "google_reply_to", lambda path, body: stream)
        chunks = adapter.chat_stream(MESSAGES)
        assert next(chunks).content == "Hi "
        with pytest.raises(ProviderError):
            next(chunks)

    def test_no_cost_without_token_counts(self, adapter, api):
        api.google_usage = False
        assert adapter.chat(MESSAGES).cost is None

    def test_thinking_is_billed_as_output(self, adapter):
        cost = adapter.chat(MESSAGES).cost  # 10 tokens in, 5 + 15 out
        assert cost == pytest.approx((10 * 1.50 + 20 * 7.50) / 1_000_000)

    @pytest.mark.parametrize("model", ["models/gemini-embedding-001", "gemini-embedding-2"])
    def test_one_embedding_per_text(self, model, adapter, api):
        response = adapter.embed(["Hello", "World", "Again"], model=model)
        assert response.embeddings == [[0.0, 0.5], [1.0, 0.5], [2.0, 0.5]]
        texts = [r["content"]["parts"][0]["text"] for r in api.requests[0]["requests"]]
        assert texts == ["Hello", "World", "Again"]
        assert isinstance(response.raw_response, types.EmbedContentResponse)
        assert adapter.embed("Hello", model=model).embeddings == [[0.0, 0.5]]
        assert len(adapter.embed({"Hello", "World"}, model=model).embeddings) == 2

    def test_long_lists_are_sent_in_groups_of_100(self, adapter, api):
        texts = [f"This is text {n:03}" for n in range(250)]
        response = adapter.embed(texts, task_type="CLUSTERING")
        assert response.embeddings == [[float(n % 100), 0.5] for n in range(250)]
        groups = [request["requests"] for request in api.requests]
        assert [len(group) for group in groups] == [100, 100, 50]
        sent = [item for group in groups for item in group]
        assert [item["content"]["parts"][0]["text"] for item in sent] == texts
        assert {item["taskType"] for item in sent} == {"CLUSTERING"}
        assert [len(reply.embeddings) for reply in response.raw_response] == [100, 100, 50]
        # 7 per request, or 4 per text if the library drops the token count
        counted = "usage_metadata" in types.EmbedContentResponse.model_fields
        tokens = 21 if counted else 1000
        assert response.usage == {"prompt_tokens": tokens, "total_tokens": tokens}
        assert response.cost == pytest.approx(tokens * 0.15 / 1_000_000)

    def test_only_the_group_that_failed_is_sent_again(self, adapter, api, monkeypatch):
        check = api.google_rejection

        def overloaded_once(path, body):
            return (503, "overloaded") if len(api.requests) == 2 else check(path, body)

        monkeypatch.setattr(api, "google_rejection", overloaded_once)
        assert len(adapter.embed(["Hello"] * 101 + ["World"]).embeddings) == 102
        assert [len(request["requests"]) for request in api.requests] == [100, 2, 2]

    @pytest.mark.parametrize("model", ["models/gemini-embedding-001", "gemini-embedding-2"])
    def test_no_texts(self, model, adapter, api):
        response = adapter.embed([], model=model)
        assert response.embeddings == []
        assert response.usage == {"prompt_tokens": 0, "total_tokens": 0}
        assert not api.requests

    def test_task_type_is_sent_in_uppercase(self, adapter, api):
        adapter.embed("Hello", task_type="retrieval_document")
        assert api.requests[0]["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
        with pytest.raises(ValidationError, match="task_type"):
            adapter.embed("Hello", task_type=2)  # The old library took numbers
        assert len(api.requests) == 1

    def test_embedding_options_and_tokens(self, adapter, api):
        texts = ["Hello wonderful world"] * 2
        response = adapter.embed(texts, output_dimensionality=2, task_type="CLUSTERING")
        request = api.requests[0]["requests"][0]
        assert (request["outputDimensionality"], request["taskType"]) == (2, "CLUSTERING")
        # Older releases of the library drop the token count, so it is estimated
        counted = "usage_metadata" in types.EmbedContentResponse.model_fields
        assert response.usage["prompt_tokens"] == (7 if counted else 10)
        api.google_usage = False
        assert adapter.embed(texts).usage["prompt_tokens"] == 10

    def test_no_embeddings(self, adapter, api, monkeypatch):
        monkeypatch.setattr(api, "google_reply_to", lambda path, body: {})
        assert adapter.embed("Hello").embeddings == []

    def test_each_adapter_keeps_its_own_key(self, api):
        first, second = GoogleAdapter(api_key="first"), GoogleAdapter(api_key="second")
        first.chat(MESSAGES)
        second.chat(MESSAGES)
        first.embed("Hello")
        assert api.keys == ["first", "second", "first"]

    def test_environment_cannot_choose_another_service(self, api, monkeypatch):
        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
        monkeypatch.setenv("GOOGLE_API_KEY", "other-key")
        adapter = GoogleAdapter()
        adapter.chat(MESSAGES)
        assert adapter.client.vertexai is False
        assert api.keys == ["test-key"]
        assert api.paths[0].startswith("/v1beta/models/")

    def test_embedding_price(self):
        cost = GoogleAdapter(api_key="k")._calculate_embedding_cost(
            {"prompt_tokens": 1_000_000}, "models/gemini-embedding-001"
        )
        assert cost == 0.15
