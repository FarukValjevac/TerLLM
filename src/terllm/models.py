"""The only module with base URLs: one `ChatOpenAI` per provider model, and each provider's model list.

The model is built so the failover middleware sees every signal:

- `include_response_headers=True` puts the HTTP headers of a successful call in `response_metadata["headers"]`.
- `max_retries=0`: a 429 raises `openai.RateLimitError` at once, with the status, headers and body on `e.response`.
  TerLLM decides about retries, not the SDK.
- A call that takes longer than `TIMEOUT` seconds raises `openai.APITimeoutError` (no response).

An error inside an HTTP 200 (OpenRouter) is passed on as `ChatOpenAI` handles it, without classifying it here:

- `{"error": {...}}` at the top of the body raises a plain `ValueError` whose only argument is that error object.
  The status and the headers are lost.
- A choice with `finish_reason: "error"` comes back as an `AIMessage` with `response_metadata["finish_reason"] ==
  "error"` and the headers; the choice's own `error` object is dropped.
"""

import httpx2
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from terllm.config import ModelId
from terllm.keys import read_key, redact

BASE_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openrouter": "https://openrouter.ai/api/v1",
}
TIMEOUT = 120.0
LIST_TIMEOUT = 30.0


class ListError(Exception):
    """A provider's model list could not be fetched; the message is redacted."""


def http_client(*, timeout: float = 5.0) -> httpx2.Client:
    """The HTTP client of one run, shared by the catalogue and every chat model."""
    return httpx2.Client(timeout=timeout)


def chat_model(model: ModelId, http_client: httpx2.Client | None = None) -> ChatOpenAI:
    """The chat model for `model`; raises `KeysError` when its provider has no key.

    Without `http_client`, the OpenAI SDK builds its own.
    """
    return ChatOpenAI(
        model=model.model,
        base_url=BASE_URLS[model.provider],
        api_key=SecretStr(read_key(model.provider)),
        include_response_headers=True,
        max_retries=0,
        timeout=TIMEOUT,
        http_client=http_client,
    )


def list_models(provider: str, client: httpx2.Client) -> list[ModelId]:
    """The models `provider`'s key gives access to, sorted; for OpenRouter only the `:free` ones.

    Calls the provider's OpenAI-compatible `GET /models`; Gemini's `models/` prefix is dropped. Raises `KeysError`
    when the provider has no key and `ListError` when the call fails or the answer is not a model list.
    """
    try:
        response = client.get(
            f"{BASE_URLS[provider].rstrip('/')}/models",
            headers={"Authorization": f"Bearer {read_key(provider)}"},
            timeout=LIST_TIMEOUT,
        )
        response.raise_for_status()
        ids = [str(entry["id"]).removeprefix("models/") for entry in response.json()["data"]]
    except httpx2.HTTPStatusError as error:
        body = " ".join(error.response.text.split())
        raise ListError(redact(f"HTTP {error.response.status_code}: {body}")[:300]) from None
    except (httpx2.HTTPError, ValueError, KeyError, TypeError) as error:
        raise ListError(redact(f"{type(error).__name__}: {error}")) from None
    if provider == "openrouter":
        ids = [model for model in ids if model.endswith(":free")]
    return [ModelId(provider, model) for model in sorted(ids)]
