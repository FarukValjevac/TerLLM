import ast
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from terllm import limits
from terllm.limits import (
    MODEL_GONE_COOLDOWN,
    TIMEOUT,
    TRANSIENT_COOLDOWN,
    Failure,
    FailureKind,
    classify_failure,
)

NOW = datetime(2026, 10, 21, 7, 0, 0, tzinfo=UTC)
FIXTURES = Path(__file__).parent / "fixtures" / "failures"

RATE_LIMITED = FailureKind.RATE_LIMITED
KEY = FailureKind.KEY_OR_ACCOUNT
GONE = FailureKind.MODEL_GONE
REQUEST = FailureKind.REQUEST_AT_FAULT
TRANSIENT = FailureKind.TRANSIENT

# Fixture name -> (kind, cooldown until, is_estimate), or None for a valid answer.
EXPECTED = {
    "openrouter_200_answer": None,
    "gemini_openai_200_answer": None,
    "openrouter_429_rate_limit": (RATE_LIMITED, NOW + timedelta(seconds=120), False),
    "openrouter_429_upstream_no_reset": (RATE_LIMITED, NOW + limits.DEFAULT_WAIT, True),
    "openrouter_200_error_rate_limit": (RATE_LIMITED, NOW + timedelta(seconds=45), False),
    "gemini_native_429_resource_exhausted": (RATE_LIMITED, NOW + timedelta(seconds=37), False),
    "gemini_openai_429_resource_exhausted": (RATE_LIMITED, NOW + limits.DEFAULT_WAIT, True),
    "openrouter_401_invalid_key": (KEY, None, False),
    "openrouter_402_no_credits": (KEY, None, False),
    "gemini_native_400_api_key_invalid": (KEY, None, False),
    "gemini_openai_400_api_key_invalid": (KEY, None, False),
    "gemini_native_400_failed_precondition": (KEY, None, False),
    "gemini_native_403_permission_denied": (KEY, None, False),
    "openrouter_404_model_gone": (GONE, NOW + MODEL_GONE_COOLDOWN, False),
    "gemini_native_404_model_gone": (GONE, NOW + MODEL_GONE_COOLDOWN, False),
    "openrouter_400_invalid_model_id": (GONE, NOW + MODEL_GONE_COOLDOWN, False),
    "openrouter_404_no_tool_support": (REQUEST, None, False),
    "openrouter_400_context_length": (REQUEST, None, False),
    "openrouter_200_error_context_length": (REQUEST, None, False),
    "gemini_openai_400_too_large": (REQUEST, None, False),
    "gemini_native_400_invalid_argument": (REQUEST, None, False),
    "gemini_openai_500_too_large_assumed_wording": (REQUEST, None, False),
    "gemini_native_504_too_large_assumed_wording": (REQUEST, None, False),
    "gemini_openai_500_internal": (TRANSIENT, NOW + TRANSIENT_COOLDOWN, False),
    "gemini_native_500_internal": (TRANSIENT, NOW + TRANSIENT_COOLDOWN, False),
    "gemini_openai_504_deadline_exceeded": (TRANSIENT, NOW + TRANSIENT_COOLDOWN, False),
    "gemini_native_504_deadline_exceeded": (TRANSIENT, NOW + TRANSIENT_COOLDOWN, False),
    "openrouter_503_unavailable": (TRANSIENT, NOW + TRANSIENT_COOLDOWN, False),
    "openrouter_200_choice_error": (TRANSIENT, NOW + TRANSIENT_COOLDOWN, False),
}


def load(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def classify(name: str) -> Failure | None:
    recorded = load(name)
    return classify_failure(recorded["status"], recorded["headers"], recorded["body"], recorded["provider"], NOW)


def test_every_fixture_has_an_expectation_and_every_kind_a_fixture():
    assert {path.stem for path in FIXTURES.glob("*.json")} == set(EXPECTED)
    assert {expected[0] for expected in EXPECTED.values() if expected} == set(FailureKind)


@pytest.mark.parametrize(("name", "expected"), EXPECTED.items(), ids=EXPECTED)
def test_classifies_recorded_responses(name, expected):
    failure = classify(name)
    if expected is None:
        assert failure is None
    else:
        assert (failure.kind, failure.cooldown_until, failure.is_estimate) == expected
        assert failure.message


@pytest.mark.parametrize("name", [name for name, expected in EXPECTED.items() if expected and expected[0] == REQUEST])
def test_request_at_fault_never_cools_the_model_down(name):
    assert classify(name).cooldown_until is None


@pytest.mark.parametrize(
    "name", [name for name in EXPECTED if load(name)["status"] == 200 and not name.endswith("_answer")]
)
def test_an_error_inside_http_200_is_never_an_answer(name):
    assert classify(name) is not None


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"error": "upstream failed"}, id="error-as-string"),
        pytest.param({"error": {"message": "no code"}}, id="error-without-code"),
        pytest.param({"choices": [{"finish_reason": "error"}]}, id="choice-error-without-details"),
    ],
)
def test_a_malformed_error_inside_http_200_is_transient(body):
    failure = classify_failure(200, {}, body, "openrouter", NOW)
    assert (failure.kind, failure.cooldown_until) == (TRANSIENT, NOW + TRANSIENT_COOLDOWN)


def test_a_timeout_is_transient():
    failure = classify_failure(TIMEOUT, {}, None, "gemini", NOW)
    assert (failure.kind, failure.cooldown_until) == (TRANSIENT, NOW + TRANSIENT_COOLDOWN)


def test_rate_limit_message_says_until_when():
    assert "07:00:37" in classify("gemini_native_429_resource_exhausted").message


def test_key_message_points_to_the_key_and_never_quotes_it():
    key = "sk-or-v1-made-up-not-a-real-key"
    headers = {"Authorization": f"Bearer {key}"}
    body = {"error": {"code": 401, "message": f"Invalid key {key} in header Authorization: Bearer {key}"}}
    failure = classify_failure(401, headers, body, "openrouter", NOW)
    assert "check the key or the account" in failure.message
    assert key not in failure.message
    assert "Bearer" not in failure.message


def test_limits_imports_only_the_standard_library():
    tree = ast.parse(Path(limits.__file__).read_text())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert {name.split(".")[0] for name in imported} <= sys.stdlib_module_names
