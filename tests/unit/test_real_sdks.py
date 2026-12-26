"""Run the real provider SDKs against a local stand-in for their APIs.

Mocked SDK clients accept any argument, so they cannot notice an SDK release that
drops a parameter, or a model that has been shut down. These tests can. Nothing
leaves the machine.
"""

import json
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version

import google.generativeai as genai
import pytest
from google.generativeai import protos
from google.generativeai.types import GenerateContentResponse

import llm_connectivity
from llm_connectivity import LLMClient
from llm_connectivity.errors import (
    AuthenticationError,
    ContextWindowExceededError,
    LLMError,
    ModelNotFoundError,
    RateLimitError,
    ValidationError,
)
from llm_connectivity.providers.anthropic_adapter import AnthropicAdapter
from llm_connectivity.providers.google_adapter import GoogleAdapter
from llm_connectivity.providers.openai_adapter import OpenAIAdapter

MESSAGES = [{"role": "user", "content": "Hello"}]
RETIRED = {"claude-3-opus-20240229", "claude-3-haiku-20240307", "gpt-4", "gpt-3.5-turbo"}


class FakeAPI:
    """What the server received, and what it answers next."""

    def __init__(self):
        self.requests = []
        self.stop_reason = None
        self.error = None  # (status, message)
        self.error_code = None

    def rejection(self, claude, body):
        """Return (status, message) for a request the real API would refuse."""
        if self.error:
            return self.error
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
            claude = self.path.endswith("/messages")
            rejected = fake.rejection(claude, body)
            if rejected:
                status, message = rejected
                error = {"type": "e", "message": message, "code": fake.error_code}
                reply = {"type": "error", "error": error}
            else:
                status = 200
                reply = fake.claude_reply(body) if claude else fake.openai_reply(body)
            streaming = isinstance(reply, str)
            data = (reply if streaming else json.dumps(reply)).encode()
            self.send_response(status)
            content_type = "text/event-stream" if streaming else "application/json"
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", fake.url)
    monkeypatch.setenv("OPENAI_BASE_URL", f"{fake.url}/v1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr("llm_connectivity.retry.time.sleep", lambda seconds: None)
    yield fake
    server.shutdown()
    server.server_close()


CURRENT = ["anthropic/claude-opus-5-6", "anthropic/claude-haiku-5-5", "openai/gpt-6-luna"]


@pytest.mark.parametrize("model", CURRENT)
def test_chat(model, api):
    response = LLMClient(model=model).chat(MESSAGES)

    assert response.content == "Hi there"
    assert response.usage["total_tokens"] == 30
    assert response.cost > 0
    assert response.finish_reason in ("end_turn", "stop")


@pytest.mark.parametrize("model", CURRENT)
def test_chat_stream(model, api):
    chunks = list(LLMClient(model=model).chat_stream(MESSAGES, max_tokens=500))
    text = "".join(chunk.content for chunk in chunks)
    assert text == "Hi there"


@pytest.mark.parametrize("adapter", [AnthropicAdapter, OpenAIAdapter])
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
    assert api.requests[0]["max_tokens"] == 700
    assert api.requests[1]["max_completion_tokens"] == 700


def test_other_models_behind_an_openai_compatible_server(api):
    adapter = OpenAIAdapter(base_url=f"{api.url}/v1")
    assert adapter.chat(MESSAGES, model="meta/llama-4", max_tokens=700).content == "Hi there"
    assert adapter.chat(MESSAGES, model="openai/gpt-6-luna", max_tokens=700).cost > 0

    # The old name and an explicit default temperature, as before
    assert api.requests[0]["max_tokens"] == 700
    assert api.requests[0]["temperature"] == 1.0
    assert api.requests[1]["max_completion_tokens"] == 700


def test_system_message_works_for_both_providers(api):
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
    "model,reason", [("anthropic/claude-opus-5-6", "max_tokens"), ("openai/gpt-6-luna", "length")]
)
def test_a_reply_that_was_cut_off_says_so(model, reason, api):
    api.stop_reason = reason
    client = LLMClient(model=model)
    assert client.chat(MESSAGES).finish_reason == reason
    assert list(client.chat_stream(MESSAGES))[-1].finish_reason == reason


@pytest.mark.parametrize("model", ["anthropic/claude-3-opus-20240229", "openai/gpt-4"])
def test_retired_model_is_reported_as_not_found(model, api):
    with pytest.raises(ModelNotFoundError):
        LLMClient(model=model).chat(MESSAGES)


@pytest.mark.parametrize("model", ["anthropic/claude-opus-5-6", "openai/gpt-6-luna"])
@pytest.mark.parametrize(
    "error,expected",
    [
        ((401, "invalid key"), AuthenticationError),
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


class TestGoogle:
    """The real reply types, with the network call replaced."""

    @staticmethod
    def adapter(monkeypatch, *replies):
        def reply(text, reason):
            parts = [{"text": text}] if text else []
            content = {"role": "model", "parts": parts}
            candidate = {"content": content, "finish_reason": reason}
            proto = protos.GenerateContentResponse({"candidates": [candidate]})
            return GenerateContentResponse.from_response(proto)

        def generate_content(self, prompt, stream=False, **kwargs):
            built = [reply(*r) for r in replies]
            return iter(built) if stream else built[0]

        monkeypatch.setattr(genai.GenerativeModel, "generate_content", generate_content)
        return GoogleAdapter(api_key="test-key")

    def test_stream_may_end_with_a_chunk_without_text(self, monkeypatch):
        adapter = self.adapter(monkeypatch, ("Hi ", 0), ("there", 0), ("", 1))
        chunks = list(adapter.chat_stream(MESSAGES))
        assert "".join(chunk.content for chunk in chunks) == "Hi there"
        assert chunks[-1].finish_reason == "stop"

    def test_reply_cut_off_while_thinking(self, monkeypatch):
        adapter = self.adapter(monkeypatch, ("", 2))
        response = adapter.chat(MESSAGES)
        assert (response.content, response.finish_reason) == ("", "max_tokens")
        assert list(adapter.chat_stream(MESSAGES))[-1].finish_reason == "max_tokens"

    def test_empty_reply_is_not_called_blocked(self, monkeypatch):
        response = self.adapter(monkeypatch, ("", 1)).chat(MESSAGES)
        assert (response.content, response.finish_reason) == ("", "stop")

    def test_stream_without_a_reason_is_an_error(self, monkeypatch):
        with pytest.raises(LLMError):
            list(self.adapter(monkeypatch, ("", 0)).chat_stream(MESSAGES))

    def test_blocked_reply_is_still_marked(self, monkeypatch):
        response = self.adapter(monkeypatch, ("", 3)).chat(MESSAGES)
        assert "blocked" in response.content
        assert response.finish_reason == "safety"

    def test_embedding_price(self):
        cost = GoogleAdapter(api_key="k")._calculate_embedding_cost(
            {"prompt_tokens": 1_000_000}, "models/gemini-embedding-001"
        )
        assert cost == 0.15
