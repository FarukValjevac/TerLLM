from datetime import UTC, datetime, timedelta

import pytest

from terllm.limits import reset_time

NOW = datetime(2026, 10, 21, 7, 0, 0, tzinfo=UTC)
EPOCH = int(NOW.timestamp())
ESTIMATE = (NOW + timedelta(seconds=60), True)
AT_NOW = (NOW, False)


def after(seconds: float) -> tuple[datetime, bool]:
    return NOW + timedelta(seconds=seconds), False


def exhausted(name: str, reset: str, remaining: str = "0") -> dict[str, str]:
    return {f"x-ratelimit-remaining-{name}": remaining, f"x-ratelimit-reset-{name}": reset}


def gemini_body(delay: object, type_: str = "type.googleapis.com/google.rpc.RetryInfo") -> dict:
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure"}, {"@type": type_, "retryDelay": delay}]
    return {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": details}}


@pytest.mark.parametrize(
    ("headers", "body", "expected"),
    [
        pytest.param({"Retry-After": "30"}, None, after(30), id="retry-after-seconds"),
        pytest.param({"Retry-After": "0"}, None, AT_NOW, id="retry-after-zero"),
        pytest.param({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, None, after(1680), id="retry-after-http-date"),
        pytest.param({"Retry-After": "Tue, 20 Oct 2026 07:00:00 GMT"}, None, AT_NOW, id="past-http-date-is-now"),
        pytest.param({"retry-after": "30"}, None, after(30), id="header-names-are-case-insensitive"),
        pytest.param(exhausted("requests", "1s"), None, after(1), id="ratelimit-reset-1s"),
        pytest.param(exhausted("tokens", "20ms"), None, after(0.02), id="ratelimit-reset-20ms"),
        pytest.param(exhausted("tokens", "6m0s"), None, after(360), id="ratelimit-reset-6m0s"),
        pytest.param(exhausted("requests", "1h30m0s"), None, after(5400), id="ratelimit-reset-1h30m0s"),
        pytest.param(exhausted("requests", "7.5"), None, after(7.5), id="ratelimit-reset-plain-seconds"),
        pytest.param(
            {"X-RateLimit-Remaining-Requests": "0", "X-RateLimit-Reset-Requests": "2s"},
            None,
            after(2),
            id="ratelimit-reset-mixed-case",
        ),
        pytest.param(exhausted("requests", "1s", remaining="5"), None, ESTIMATE, id="ratelimit-reset-while-remaining"),
        pytest.param({"x-ratelimit-reset-requests": "1s"}, None, ESTIMATE, id="ratelimit-reset-without-remaining"),
        pytest.param(
            exhausted("requests", "1s") | exhausted("tokens", "6m0s"),
            None,
            after(360),
            id="latest-exhausted-reset-wins",
        ),
        pytest.param(
            exhausted("requests", "1s") | exhausted("tokens", "6m0s", remaining="9"),
            None,
            after(1),
            id="only-exhausted-resets-count",
        ),
        pytest.param({"X-RateLimit-Reset": str(EPOCH + 90)}, None, after(90), id="openrouter-epoch-seconds"),
        pytest.param({"X-RateLimit-Reset": str((EPOCH + 90) * 1000)}, None, after(90), id="openrouter-epoch-ms"),
        pytest.param({"X-RateLimit-Reset": str(EPOCH - 90)}, None, AT_NOW, id="openrouter-past-epoch-is-now"),
        pytest.param({}, gemini_body("34s"), after(34), id="gemini-retry-delay"),
        pytest.param({}, gemini_body("1.5s"), after(1.5), id="gemini-retry-delay-fraction"),
        pytest.param({}, gemini_body("34s", "type.googleapis.com/other.Info"), ESTIMATE, id="gemini-other-detail-type"),
        pytest.param({}, {"error": "quota exceeded"}, ESTIMATE, id="body-without-details"),
        pytest.param({}, None, ESTIMATE, id="no-signal"),
    ],
)
def test_reset_time_from_each_source(headers, body, expected):
    assert reset_time(headers, body, NOW) == expected


@pytest.mark.parametrize(
    ("headers", "body", "expected"),
    [
        pytest.param(
            {"Retry-After": "10"} | exhausted("requests", "1s"),
            None,
            after(10),
            id="retry-after-before-ratelimit-reset",
        ),
        pytest.param(
            exhausted("requests", "1s") | {"X-RateLimit-Reset": str(EPOCH + 5)},
            None,
            after(1),
            id="ratelimit-reset-before-openrouter-epoch",
        ),
        pytest.param(
            {"X-RateLimit-Reset": str(EPOCH + 5)}, gemini_body("34s"), after(5), id="openrouter-epoch-before-gemini"
        ),
        pytest.param({"Retry-After": "soon"}, gemini_body("34s"), after(34), id="unparseable-retry-after-is-skipped"),
        pytest.param({"Retry-After": "-5"}, None, ESTIMATE, id="negative-retry-after-is-skipped"),
        pytest.param(
            exhausted("requests", "later") | {"X-RateLimit-Reset": str(EPOCH + 5)},
            None,
            after(5),
            id="unparseable-ratelimit-reset-is-skipped",
        ),
        pytest.param({"X-RateLimit-Reset": "1e99"}, gemini_body("34s"), after(34), id="unparseable-epoch-is-skipped"),
        pytest.param({"X-RateLimit-Reset": "9" * 30}, None, ESTIMATE, id="out-of-range-epoch-is-skipped"),
        pytest.param({"Retry-After": "9" * 30}, None, ESTIMATE, id="out-of-range-retry-after-is-skipped"),
        pytest.param({}, gemini_body("34 seconds"), ESTIMATE, id="unparseable-retry-delay-is-skipped"),
        pytest.param({}, gemini_body(34), ESTIMATE, id="non-string-retry-delay-is-skipped"),
    ],
)
def test_the_first_source_that_parses_wins(headers, body, expected):
    assert reset_time(headers, body, NOW) == expected
