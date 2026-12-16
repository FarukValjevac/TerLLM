import json
from pathlib import Path

import httpx2
import openai
import pytest

from terllm import models
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.models import BASE_URLS, TIMEOUT, ListError, chat_model, list_models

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
