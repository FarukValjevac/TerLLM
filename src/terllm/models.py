"""The only module with base URLs: one `ChatOpenAI` per provider model.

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
from terllm.keys import read_key

BASE_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openrouter": "https://openrouter.ai/api/v1",
}
TIMEOUT = 120.0


def http_client() -> httpx2.Client:
    """The HTTP client of one run, shared by the catalogue and every chat model."""
    return httpx2.Client()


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
