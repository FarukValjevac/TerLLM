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

from typing import Any

import httpx2
from langchain_core.language_models import LanguageModelInput
from langchain_core.outputs import ChatGenerationChunk, ChatResult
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
SIGNATURES = "thought_signatures"
# Google's documented dummy for a tool call Gemini did not make (one from another model), so Gemini skips the check.
NO_SIGNATURE = "skip_thought_signature_validator"


class ListError(Exception):
    """A provider's model list could not be fetched; the message is redacted."""


def http_client(*, timeout: float = 5.0) -> httpx2.Client:
    """The HTTP client of one run, shared by the catalogue and every chat model."""
    return httpx2.Client(timeout=timeout)


def _signatures(raw_tool_calls: list[dict[str, Any]] | None) -> dict[str, str]:
    """The thought signature of each raw Gemini tool call that has one, by tool call ID."""
    return {
        call["id"]: signature
        for call in raw_tool_calls or []
        if call.get("id")
        and (signature := ((call.get("extra_content") or {}).get("google") or {}).get("thought_signature"))
    }


class _GeminiChat(ChatOpenAI):
    """`ChatOpenAI` that keeps Gemini's thought signatures, which Gemini 3 and later need back on every tool call of
    the current turn (or answer 400).

    They come on each tool call as `extra_content.google.thought_signature` and are kept in the message's
    `additional_kwargs[SIGNATURES]`, by tool call ID, so they merge when streamed and stay in a stored conversation.
    A message with tool calls but no signature (made by another model) gets `NO_SIGNATURE` on its first call, the
    only one Gemini checks.
    """

    def _create_chat_result(self, response: Any, generation_info: dict | None = None) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        raw = (
            response
            if isinstance(response, dict)
            else response.model_dump(exclude={"choices": {"__all__": {"message": {"parsed"}}}}, warnings=False)
        )
        for generation, choice in zip(result.generations, raw["choices"], strict=True):
            if signatures := _signatures(choice["message"].get("tool_calls")):
                generation.message.additional_kwargs[SIGNATURES] = signatures
        return result

    def _convert_chunk_to_generation_chunk(
        self, chunk: dict, default_chunk_class: type, base_generation_info: dict | None
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        # shortcut: reads the signature only from a delta that also has the tool call's ID, as Gemini sends a whole
        # call in one delta; key by index if Gemini ever splits a call.
        delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
        if generation and (signatures := _signatures(delta.get("tool_calls"))):
            generation.message.additional_kwargs[SIGNATURES] = signatures
        return generation

    def _get_request_payload(self, input_: LanguageModelInput, *, stop: list[str] | None = None, **kwargs) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        for message, sent in zip(self._convert_input(input_).to_messages(), payload["messages"], strict=True):
            calls = sent.get("tool_calls") or []
            signatures = message.additional_kwargs.get(SIGNATURES) or {}
            if calls and not signatures:
                signatures = {calls[0]["id"]: NO_SIGNATURE}
            for call in calls:
                if signature := signatures.get(call["id"]):
                    call["extra_content"] = {"google": {"thought_signature": signature}}
        return payload


def chat_model(model: ModelId, http_client: httpx2.Client | None = None) -> ChatOpenAI:
    """The chat model for `model`; raises `KeysError` when its provider has no key.

    Without `http_client`, the OpenAI SDK builds its own.
    """
    return (_GeminiChat if model.provider == "gemini" else ChatOpenAI)(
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
