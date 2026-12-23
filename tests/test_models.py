import json
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolCall, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import empty_checkpoint

from terllm import models
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.models import BASE_URLS, SIGNATURES, TIMEOUT, ListError, chat_model, list_models
from terllm.session import open_checkpointer

GEMINI_KEY = "gemini-key-not-real"
OPENROUTER_KEY = "openrouter-key-not-real"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI = ModelId("gemini", "gemini-3.8-flash")
OPENROUTER = ModelId("openrouter", "z-ai/glm-5.3:free")


@pytest.fixture(autouse=True)
def provider_keys(memory_keyring, monkeypatch):
    memory_keyring.set_password("terllm", "gemini", GEMINI_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)


def completion(content="Hello", finish_reason="stop", **choice):
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1_800_000_000,
        "model": "z-ai/glm-5.3:free",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
                **choice,
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }


@pytest.mark.parametrize(
    ("model", "url", "key"),
    [(GEMINI, GEMINI_URL, GEMINI_KEY), (OPENROUTER, OPENROUTER_URL, OPENROUTER_KEY)],
)
def test_a_success_carries_the_rate_limit_headers(serve, model, url, key):
    headers = {"x-ratelimit-remaining-requests": "49", "x-ratelimit-reset-requests": "1s"}
    server = serve(httpx2.Response(200, json=completion(), headers=headers))

    message = chat_model(model, server.client).invoke("Hi")

    assert message.content == "Hello"
    assert message.response_metadata["headers"]["x-ratelimit-remaining-requests"] == "49"
    assert message.response_metadata["headers"]["x-ratelimit-reset-requests"] == "1s"
    [request] = server.requests
    assert request.method == "POST"
    assert str(request.url) == url
    assert request.headers["authorization"] == f"Bearer {key}"
    assert json.loads(request.content)["model"] == model.model


def test_a_429_raises_with_its_headers_and_is_not_retried(serve):
    body = {"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day"}}
    headers = {"retry-after": "30", "x-ratelimit-reset": "1800000000000"}
    server = serve(httpx2.Response(429, json=body, headers=headers))

    with pytest.raises(openai.RateLimitError) as error:
        chat_model(OPENROUTER, server.client).invoke("Hi")

    assert len(server.requests) == 1
    assert error.value.response.status_code == 429
    assert error.value.response.headers["retry-after"] == "30"
    assert error.value.response.headers["x-ratelimit-reset"] == "1800000000000"
    assert error.value.response.json() == body


def test_an_error_at_the_top_of_a_200_raises_a_value_error_with_only_the_error_object(serve):
    error_object = {"code": 502, "message": "Provider returned error"}
    server = serve(httpx2.Response(200, json={"error": error_object}, headers={"x-ratelimit-remaining": "0"}))

    with pytest.raises(ValueError) as error:
        chat_model(OPENROUTER, server.client).invoke("Hi")

    assert error.value.args == (error_object,)


def test_an_error_on_a_choice_of_a_200_returns_a_message_with_finish_reason_error(serve):
    body = completion(content="", finish_reason="error", error={"code": 502, "message": "Provider disconnected"})
    server = serve(httpx2.Response(200, json=body, headers={"x-ratelimit-remaining": "9"}))

    message = chat_model(OPENROUTER, server.client).invoke("Hi")

    assert message.content == ""
    assert message.response_metadata["finish_reason"] == "error"
    assert message.response_metadata["headers"]["x-ratelimit-remaining"] == "9"
    assert "Provider disconnected" not in str(message.response_metadata)


SIGNATURE = "CiQBjz1rX0dHvGQ+/Uv8tn4rK1yXy2bJ3Q=="
GLOB = {"id": "call-1", "type": "function", "function": {"name": "glob_search", "arguments": '{"pattern": "*.py"}'}}
SIGNED_GLOB = {**GLOB, "extra_content": {"google": {"thought_signature": SIGNATURE}}}


def calling_glob():
    body = completion(content=None, finish_reason="tool_calls")
    body["choices"][0]["message"]["tool_calls"] = [SIGNED_GLOB]
    return httpx2.Response(200, json=body)


def follow_up(model, call, server):
    """Sends the conversation after `call` ran; returns the `tool_calls` of each message sent."""
    messages = [HumanMessage("Find the Python files."), call, ToolMessage("a.py", tool_call_id="call-1")]
    chat_model(model, server.client).invoke(messages)
    return [message.get("tool_calls") for message in json.loads(server.requests[-1].content)["messages"]]


def test_a_gemini_tool_call_sends_its_thought_signature_back_on_the_same_call(serve):
    server = serve(calling_glob(), httpx2.Response(200, json=completion()))

    call = chat_model(GEMINI, server.client).invoke("Find the Python files.")

    assert call.tool_calls[0]["name"] == "glob_search"
    assert follow_up(GEMINI, call, server) == [None, [SIGNED_GLOB], None]


def test_a_streamed_gemini_tool_call_sends_its_thought_signature_back(serve):
    deltas = [({"role": "assistant", "content": None, "tool_calls": [{"index": 0, **SIGNED_GLOB}]}, None)]
    deltas.append(({"content": ""}, "tool_calls"))
    events = [
        {
            "id": "gen-1",
            "object": "chat.completion.chunk",
            "created": 1_800_000_000,
            "model": GEMINI.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        for delta, finish_reason in deltas
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    stream = httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})
    server = serve(stream, httpx2.Response(200, json=completion()))

    chunks = list(chat_model(GEMINI, server.client).stream("Find the Python files."))
    merged = chunks[0]
    for chunk in chunks[1:]:
        merged += chunk
    call = AIMessage("", tool_calls=merged.tool_calls, additional_kwargs=merged.additional_kwargs)

    assert follow_up(GEMINI, call, server) == [None, [SIGNED_GLOB], None]


def test_a_stored_gemini_tool_call_keeps_its_thought_signature(serve, tmp_path):
    server = serve(calling_glob(), httpx2.Response(200, json=completion()))
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"messages": [chat_model(GEMINI, server.client).invoke("Find the Python files.")]}
    now = datetime(2026, 12, 16, 9, tzinfo=UTC)
    writer = open_checkpointer(tmp_path / "sessions.sqlite", now)
    saved = writer.put({"configurable": {"thread_id": "1", "checkpoint_ns": ""}}, checkpoint, {}, {})
    writer.conn.close()
    reader = open_checkpointer(tmp_path / "sessions.sqlite", now)
    stored = reader.get_tuple(saved)
    reader.conn.close()

    assert stored is not None
    [call] = stored.checkpoint["channel_values"]["messages"]
    assert follow_up(GEMINI, call, server) == [None, [SIGNED_GLOB], None]


@pytest.mark.parametrize("caller", [OPENROUTER, GEMINI])
def test_openrouter_neither_keeps_nor_sends_a_thought_signature(serve, caller):
    server = serve(calling_glob(), httpx2.Response(200, json=completion()))

    call = chat_model(caller, server.client).invoke("Find the Python files.")

    assert type(chat_model(OPENROUTER)) is ChatOpenAI
    assert follow_up(OPENROUTER, call, server) == [None, [GLOB], None]


def test_tool_calls_another_model_made_reach_gemini_with_the_dummy_signature_on_the_first_only(serve):
    body = completion(content=None, finish_reason="tool_calls")
    body["choices"][0]["message"]["tool_calls"] = [GLOB, {**GLOB, "id": "call-2"}]
    server = serve(httpx2.Response(200, json=body), httpx2.Response(200, json=completion()))
    call = chat_model(OPENROUTER, server.client).invoke("Find the Python files.")
    dummy = {"google": {"thought_signature": "skip_thought_signature_validator"}}

    sent = follow_up(GEMINI, call, server)

    assert sent == [None, [{**GLOB, "extra_content": dummy}, {**GLOB, "id": "call-2"}], None]


def test_each_gemini_tool_call_gets_back_its_own_signature_when_an_id_repeats(serve):
    server = serve(httpx2.Response(200, json=completion()))
    tool_call = ToolCall(name="glob_search", args={"pattern": "*.py"}, id="call-1")
    messages = [HumanMessage("Find the Python files.")]
    for signature in ("A", "B"):
        messages.append(AIMessage("", tool_calls=[tool_call], additional_kwargs={SIGNATURES: {"call-1": signature}}))
        messages.append(ToolMessage("a.py", tool_call_id="call-1"))

    chat_model(GEMINI, server.client).invoke(messages)

    sent = [message.get("tool_calls") for message in json.loads(server.requests[0].content)["messages"]]
    assert [calls[0]["extra_content"]["google"]["thought_signature"] for calls in sent if calls] == ["A", "B"]


def test_a_timeout_raises_once_and_is_not_retried(serve):
    server = serve(httpx2.ReadTimeout("timed out"))

    with pytest.raises(openai.APITimeoutError):
        chat_model(GEMINI, server.client).invoke("Hi")

    [request] = server.requests
    assert request.extensions["timeout"]["read"] == TIMEOUT


def test_a_missing_key_raises_a_keys_error_naming_the_env_var(memory_keyring):
    memory_keyring.delete_password("terllm", "gemini")

    with pytest.raises(KeysError, match="GEMINI_API_KEY"):
        chat_model(GEMINI)


def test_the_key_is_not_in_the_model_repr_or_str():
    model = chat_model(OPENROUTER)

    assert OPENROUTER_KEY not in repr(model)
    assert OPENROUTER_KEY not in str(model)


def test_no_other_module_has_a_base_url_or_builds_a_client_or_chat_model():
    others = [path for path in Path(models.__file__).parent.glob("*.py") if path.name != "models.py"]
    for path in others:
        source = path.read_text()
        for banned in (
            "ChatOpenAI",
            "langchain_openai",
            "OpenAI(",
            "httpx2.Client(",
            *(u.rstrip("/") for u in BASE_URLS.values()),
        ):
            assert banned not in source, f"{path.name}: {banned}"


MODEL_LISTS = Path(__file__).parent / "fixtures" / "models"


def recorded_list(provider):
    return json.loads((MODEL_LISTS / f"{provider}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("provider", "url", "key", "expected"),
    [
        (
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai/models",
            GEMINI_KEY,
            ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-embedding-001", "imagen-4.0-generate-001"],
        ),
        (
            "openrouter",
            "https://openrouter.ai/api/v1/models",
            OPENROUTER_KEY,
            [
                "google/gemma-4-31b-it:free",
                "nvidia/nemotron-3-ultra-550b-a55b:free",
                "scaledown/toolcall:free",
                "z-ai/glm-5.3:free",
            ],
        ),
    ],
)
def test_list_models_gives_terllm_ids_sorted_and_openrouter_only_free(serve, provider, url, key, expected):
    server = serve(httpx2.Response(200, json=recorded_list(provider)))

    found = list_models(provider, server.client)

    assert found == [ModelId(provider, model) for model in expected]
    [request] = server.requests
    assert (request.method, str(request.url)) == ("GET", url)
    assert request.headers["authorization"] == f"Bearer {key}"


def test_list_models_without_a_key_sends_nothing(serve, memory_keyring):
    memory_keyring.delete_password("terllm", "gemini")
    server = serve(httpx2.Response(200, json=recorded_list("gemini")))

    with pytest.raises(KeysError, match="GEMINI_API_KEY"):
        list_models("gemini", server.client)

    assert server.requests == []


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (
            httpx2.Response(401, json={"error": {"message": f"Invalid key {OPENROUTER_KEY}"}}),
            'HTTP 401: {"error":{"message":"Invalid key [REDACTED]"}}',
        ),
        (httpx2.Response(500, text="An internal\n  error"), "HTTP 500: An internal error"),
        (httpx2.ConnectError("offline"), "ConnectError: offline"),
        (httpx2.Response(200, text="<html>"), "JSONDecodeError"),
        (httpx2.Response(200, json={"error": {"code": 502}}), "KeyError: 'data'"),
        (httpx2.Response(200, json={"data": "models"}), "TypeError"),
    ],
)
def test_a_failed_list_raises_a_redacted_list_error(serve, reply, message):
    server = serve(reply)

    with pytest.raises(ListError) as error:
        list_models("openrouter", server.client)

    assert message in str(error.value)
    assert OPENROUTER_KEY not in str(error.value)
    assert error.value.__cause__ is None
