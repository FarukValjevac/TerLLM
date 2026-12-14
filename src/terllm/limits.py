"""Pure functions that read rate-limit signals from plain response data. No I/O, no LangChain.

They take the response headers (any mapping, names compared case-insensitively) and the parsed JSON body, not an
HTTP or SDK object, so the caller decides where those come from.
"""

import re
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime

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


def _retry_delay(body: object, now: datetime) -> datetime | None:
    error = body.get("error") if isinstance(body, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    for detail in details if isinstance(details, list) else []:
        if not isinstance(detail, dict) or not str(detail.get("@type", "")).endswith("google.rpc.RetryInfo"):
            continue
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
