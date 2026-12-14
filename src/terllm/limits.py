"""Pure functions that read rate-limit signals and failure classes from plain response data. No I/O, no LangChain.

They take the response headers (any mapping, names compared case-insensitively) and the parsed JSON body, not an
HTTP or SDK object, so the caller decides where those come from.
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from enum import StrEnum

DEFAULT_WAIT = timedelta(seconds=60)
MILLISECOND_EPOCH = 1e11

_NUMBER = r"\d+(?:\.\d+)?"
_UNITS = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
_RESET_PREFIX = "x-ratelimit-reset-"
_REMAINING_PREFIX = "x-ratelimit-remaining-"


def _seconds(text: str) -> timedelta | None:
    if not re.fullmatch(_NUMBER, text):
        return None
    return timedelta(seconds=float(text))


def _duration(text: str) -> timedelta | None:
    """`30`, `1.5s`, `20ms`, `6m0s` or `1h30m0s`."""
    text = text.strip()
    if not re.fullmatch(rf"(?:{_NUMBER}(?:ms|h|m|s))+", text):
        return _seconds(text)
    parts = re.findall(rf"({_NUMBER})(ms|h|m|s)", text)
    return timedelta(seconds=sum(float(value) * _UNITS[unit] for value, unit in parts))


def _retry_after(headers: Mapping[str, str], now: datetime) -> datetime | None:
    value = headers.get("retry-after", "").strip()
    if (delay := _seconds(value)) is not None:
        return now + delay
    try:
        date = parsedate_to_datetime(value)
    except ValueError:
        return None
    return date if date.tzinfo else date.replace(tzinfo=UTC)


def _exhausted_reset(headers: Mapping[str, str], now: datetime) -> datetime | None:
    resets = []
    for name, value in headers.items():
        if not name.startswith(_RESET_PREFIX):
            continue
        remaining = headers.get(_REMAINING_PREFIX + name.removeprefix(_RESET_PREFIX), "").strip()
        if remaining == "0" and (delay := _duration(value)) is not None:
            resets.append(now + delay)
    return max(resets, default=None)


def _epoch_reset(headers: Mapping[str, str]) -> datetime | None:
    value = headers.get("x-ratelimit-reset", "").strip()
    if not re.fullmatch(_NUMBER, value):
        return None
    epoch = float(value)
    if epoch > MILLISECOND_EPOCH:
        epoch /= 1000
    return datetime.fromtimestamp(epoch, UTC)


def _error(body: object) -> dict | None:
    """The error object of a response, or None for an answer. Gemini's OpenAI-compatible endpoint wraps it in a list;
    OpenRouter can put it at the top of an HTTP 200 body or on a choice with `finish_reason: "error"`."""
    if isinstance(body, list) and body:
        body = body[0]
    if not isinstance(body, dict):
        return None
    if isinstance(error := body.get("error"), dict):
        return error
    if error is not None:
        return {"message": str(error)}
    choices = body.get("choices")
    for choice in choices if isinstance(choices, list) else []:
        if isinstance(choice, dict) and choice.get("finish_reason") == "error":
            return choice.get("error") if isinstance(choice.get("error"), dict) else {}
    return None


def _details(error: dict, type_name: str) -> list[dict]:
    """The entries of a Google error's `details` list whose `@type` ends in `type_name`."""
    details = error.get("details")
    entries = details if isinstance(details, list) else []
    return [entry for entry in entries if isinstance(entry, dict) and str(entry.get("@type", "")).endswith(type_name)]


def _retry_delay(body: object, now: datetime) -> datetime | None:
    for detail in _details(_error(body) or {}, "google.rpc.RetryInfo"):
        delay = detail.get("retryDelay")
        if isinstance(delay, str) and (parsed := _duration(delay)) is not None:
            return now + parsed
    return None


def reset_time(headers: Mapping[str, str], body: object, now: datetime) -> tuple[datetime, bool]:
    """When a rate limit resets, and whether that time is only an estimate.

    Works on the response headers and the parsed JSON body (None when there is none), not on the response object.
    Sources in order, the first that gives a time wins: `Retry-After` (seconds or an HTTP date), the latest
    `x-ratelimit-reset-<name>` whose `x-ratelimit-remaining-<name>` is 0, OpenRouter's epoch `X-RateLimit-Reset`
    (milliseconds above 1e11), Gemini's `retryDelay` in the body. A value that cannot be parsed is skipped. Without
    any, the estimate is `now` plus `DEFAULT_WAIT`. A reset time in the past is `now`. `now` must be timezone-aware
    (the injected clock gives UTC).
    """
    lowered = {name.lower(): value for name, value in headers.items()}
    sources: list[Callable[[], datetime | None]] = [
        lambda: _retry_after(lowered, now),
        lambda: _exhausted_reset(lowered, now),
        lambda: _epoch_reset(lowered),
        lambda: _retry_delay(body, now),
    ]
    for source in sources:
        try:
            reset = source()
        except (OverflowError, OSError, ValueError):
            continue
        if reset is not None:
            return max(reset, now), False
    return now + DEFAULT_WAIT, True


TIMEOUT = 0
MODEL_GONE_COOLDOWN = timedelta(hours=24)
TRANSIENT_COOLDOWN = timedelta(seconds=30)

_INVALID_MODEL = re.compile(r"not a valid model", re.IGNORECASE)
_NO_TOOLS = re.compile(r"support tools|tool[ _](?:use|calling)|function[ _]calling", re.IGNORECASE)
_TOO_LARGE = re.compile(
    r"\btokens?\b|context[ _](?:length|window)|too (?:large|long)|\bsize\b|\blimit\b",
    re.IGNORECASE,
)


class FailureKind(StrEnum):
    RATE_LIMITED = "rate limited"
    KEY_OR_ACCOUNT = "key or account"
    MODEL_GONE = "model gone"
    REQUEST_AT_FAULT = "request at fault"
    TRANSIENT = "transient"


@dataclass(frozen=True)
class Failure:
    kind: FailureKind
    cooldown_until: datetime | None
    is_estimate: bool
    message: str


def _code(error: dict) -> int | None:
    code = error.get("code")
    if isinstance(code, int):
        return code
    return int(code) if isinstance(code, str) and code.isdigit() else None


def classify_failure(
    status: int, headers: Mapping[str, str], body: object, provider: str, now: datetime
) -> Failure | None:
    """The failure class and cooldown of a model call, or None for a valid answer.

    Works on plain data so it stays free of LangChain and the OpenAI SDK: the caller (the failover middleware) unpacks
    `openai.APIStatusError` (`status_code`, `response.headers`, `response.json()`) or a successful call's
    `response_metadata` (status 200, its headers and body) into `status`, `headers` and the full parsed JSON `body`
    (None when there is none). Not `exc.body`: the SDK sets it to the inner `error` object only. `status` is `TIMEOUT`
    (0) for a timeout or a connection failure without a response. `provider` is `gemini` or `openrouter`. An error
    inside an HTTP 200 is a failure, classified by the error's own code and type.

    Gemini can answer a prompt that is too large with a 500 or 504. Only one whose message mentions tokens, context
    length, size or a limit counts as request at fault; one with a generic message ("An internal error has occurred",
    "Deadline Exceeded") is transient, because the text cannot tell them apart. The real protection is checking the
    prompt size against the catalogue before sending (US-04, #16).

    The message is TerLLM's own wording and never quotes the response, the request, a key or a header.
    """
    error = _error(body)
    if status == 200 and error is None:
        return None
    error = error or {}
    code = status if status != 200 else _code(error)
    metadata = error.get("metadata")
    error_type = metadata.get("error_type") if isinstance(metadata, dict) else None
    text = str(error.get("message", ""))

    def failure(kind: FailureKind, message: str, cooldown: timedelta | None = None) -> Failure:
        return Failure(kind, now + cooldown if cooldown is not None else None, False, message)

    if code == TIMEOUT:
        return failure(FailureKind.TRANSIENT, f"{provider} did not answer in time", TRANSIENT_COOLDOWN)
    if code == 429 or error_type == "rate_limit_exceeded" or error.get("status") == "RESOURCE_EXHAUSTED":
        until, is_estimate = reset_time(headers, body, now)
        when = f"about {until:%H:%M} UTC" if is_estimate else f"{until:%H:%M:%S} UTC"
        return Failure(FailureKind.RATE_LIMITED, until, is_estimate, f"{provider} rate limit hit, resets at {when}")
    bad_key = any(info.get("reason") == "API_KEY_INVALID" for info in _details(error, "google.rpc.ErrorInfo"))
    if code in (401, 402, 403) or bad_key or error.get("status") == "FAILED_PRECONDITION":
        return failure(FailureKind.KEY_OR_ACCOUNT, f"{provider} refused the call: check the key or the account")
    if code in (400, 404, 413, 422) and _NO_TOOLS.search(text):
        return failure(FailureKind.REQUEST_AT_FAULT, "this model does not support tool use, skipping it")
    can_be_too_large = code in (400, 413) or (provider == "gemini" and code in (500, 504))
    if error_type == "context_length_exceeded" or (can_be_too_large and _TOO_LARGE.search(text)):
        return failure(FailureKind.REQUEST_AT_FAULT, "the prompt is too large for this model, skipping it")
    if code == 404 or (code == 400 and _INVALID_MODEL.search(text)):
        return failure(FailureKind.MODEL_GONE, f"{provider} no longer serves this model", MODEL_GONE_COOLDOWN)
    if code in (400, 413, 422):
        return failure(FailureKind.REQUEST_AT_FAULT, f"{provider} rejected the request, skipping this model")
    return failure(FailureKind.TRANSIENT, f"{provider} failed, retrying in a moment", TRANSIENT_COOLDOWN)
