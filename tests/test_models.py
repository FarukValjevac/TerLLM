import json
from pathlib import Path

import httpx2
import openai
import pytest

from terllm import models
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.models import BASE_URLS, TIMEOUT, chat_model

GEMINI_KEY = "gemini-key-not-real"
OPENROUTER_KEY = "openrouter-key-not-real"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI = ModelId("gemini", "gemini-3.8-flash")
OPENROUTER = ModelId("openrouter", "z-ai/glm-5.3:free")


class Provider:
    """A fake provider behind an injected `httpx2` client: respx mocks `httpx`, but the OpenAI SDK uses `httpx2`."""

    def __init__(self, status=200, json=None, headers=None, error=None):
        self.response = httpx2.Response(status, json=json, headers=headers)
        self.error = error
        self.requests = []
        self.client = httpx2.Client(transport=httpx2.MockTransport(self.handle))

    def handle(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return self.response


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
def test_a_success_carries_the_rate_limit_headers(model, url, key):
    headers = {"x-ratelimit-remaining-requests": "49", "x-ratelimit-reset-requests": "1s"}
    provider = Provider(json=completion(), headers=headers)

    message = chat_model(model, provider.client).invoke("Hi")

    assert message.content == "Hello"
    assert message.response_metadata["headers"]["x-ratelimit-remaining-requests"] == "49"
    assert message.response_metadata["headers"]["x-ratelimit-reset-requests"] == "1s"
    [request] = provider.requests
    assert request.method == "POST"
    assert str(request.url) == url
    assert request.headers["authorization"] == f"Bearer {key}"
    assert json.loads(request.content)["model"] == model.model


def test_a_429_raises_with_its_headers_and_is_not_retried():
    body = {"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day"}}
    headers = {"retry-after": "30", "x-ratelimit-reset": "1800000000000"}
    provider = Provider(429, json=body, headers=headers)

    with pytest.raises(openai.RateLimitError) as error:
        chat_model(OPENROUTER, provider.client).invoke("Hi")

    assert len(provider.requests) == 1
    assert error.value.response.status_code == 429
    assert error.value.response.headers["retry-after"] == "30"
    assert error.value.response.headers["x-ratelimit-reset"] == "1800000000000"
    assert error.value.response.json() == body


def test_an_error_at_the_top_of_a_200_raises_a_value_error_with_only_the_error_object():
    error_object = {"code": 502, "message": "Provider returned error"}
    provider = Provider(json={"error": error_object}, headers={"x-ratelimit-remaining": "0"})

    with pytest.raises(ValueError) as error:
        chat_model(OPENROUTER, provider.client).invoke("Hi")

    assert error.value.args == (error_object,)


def test_an_error_on_a_choice_of_a_200_returns_a_message_with_finish_reason_error():
    body = completion(content="", finish_reason="error", error={"code": 502, "message": "Provider disconnected"})
    provider = Provider(json=body, headers={"x-ratelimit-remaining": "9"})

    message = chat_model(OPENROUTER, provider.client).invoke("Hi")

    assert message.content == ""
    assert message.response_metadata["finish_reason"] == "error"
    assert message.response_metadata["headers"]["x-ratelimit-remaining"] == "9"
    assert "Provider disconnected" not in str(message.response_metadata)


def test_a_timeout_raises_once_and_is_not_retried():
    provider = Provider(error=httpx2.ReadTimeout("timed out"))

    with pytest.raises(openai.APITimeoutError):
        chat_model(GEMINI, provider.client).invoke("Hi")

    [request] = provider.requests
    assert request.extensions["timeout"]["read"] == TIMEOUT


def test_a_missing_key_raises_a_keys_error_naming_the_env_var(memory_keyring):
    memory_keyring.delete_password("terllm", "gemini")

    with pytest.raises(KeysError, match="GEMINI_API_KEY"):
        chat_model(GEMINI)


def test_the_key_is_not_in_the_model_repr_or_str():
    model = chat_model(OPENROUTER)

    assert OPENROUTER_KEY not in repr(model)
    assert OPENROUTER_KEY not in str(model)


def test_no_other_module_has_a_base_url_or_builds_a_chat_model():
    others = [path for path in Path(models.__file__).parent.glob("*.py") if path.name != "models.py"]
    for path in others:
        source = path.read_text()
        assert "ChatOpenAI" not in source, path.name
        assert "import openai" not in source, path.name
        assert "from openai" not in source, path.name
        assert "langchain_openai" not in source, path.name
        for url in BASE_URLS.values():
            assert url.rstrip("/") not in source, path.name
