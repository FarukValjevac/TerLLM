import ast
import json
from datetime import UTC, datetime, timedelta
from itertools import chain, repeat
from pathlib import Path

import httpx2
import openai
import pytest
from conftest import FakeChatModel
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai.chat_models.base import OpenAIAPIContextOverflowError

from terllm import middleware
from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.limits import DEFAULT_WAIT, MODEL_GONE_COOLDOWN, TRANSIENT_COOLDOWN, Failure, FailureKind
from terllm.middleware import FreeTierFailover, NoModelAvailable
from terllm.state import State

NOW = datetime(2026, 10, 21, 7, 0, 0, tzinfo=UTC)
FIXTURES = Path(__file__).parent / "fixtures" / "failures"
URL = "https://example.invalid/chat/completions"
STRONG = ModelId("openrouter", "vendor/strong:free")
GEMINI = ModelId("gemini", "gemini-middle")
GEMINI_2 = ModelId("gemini", "gemini-small")
WEAK = ModelId("openrouter", "vendor/weak:free")
PAID = ModelId("openrouter", "vendor/paid")


@tool
def read_file(path: str) -> str:
    """Read a file."""
    return ""


def status_error(name: str) -> openai.APIStatusError:
    """The exception the OpenAI SDK raises for a recorded failure response."""
    recorded = json.loads((FIXTURES / f"{name}.json").read_text())
    response = httpx2.Response(
        recorded["status"], json=recorded["body"], headers=recorded["headers"], request=httpx2.Request("POST", URL)
    )
    return openai.APIStatusError("error", response=response, body=None)


def error_body(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())["body"]["error"]


class Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now


class Run:
    """One TerLLM run: a failover over scripted models, a state file in a temporary folder and a fixed clock."""

    def __init__(self, tmp_path, scripts, catalog=None, no_key=(), paid=()):
        self.clock = Clock()
        self.state = State(tmp_path / "state.json")
        self.notices = []
        self.answered = []
        self.models = {
            model: FakeChatModel(messages=chain(replies[:-1], repeat(replies[-1])))
            for model, replies in scripts.items()
        }
        self.no_key = no_key
        self.failover = FreeTierFailover(
            list(scripts),
            self._build,
            self.state,
            catalog or Catalog({}),
            self.clock,
            self.notices.append,
            answered=self.answered.append,
            paid=paid,
        )
        self.agent = create_agent(
            model=FakeChatModel(messages=iter([AssertionError("the agent's own model is never called")])),
            tools=[read_file],
            middleware=[self.failover],
        )
        self.agent_without_tools = create_agent(
            model=FakeChatModel(messages=iter([AssertionError("the agent's own model is never called")])),
            middleware=[self.failover],
        )

    def _build(self, model):
        if model.provider in self.no_key:
            raise KeysError(f"No {model.provider} key. Run `terllm key set {model.provider}`.")
        return self.models[model]

    def ask(self, text="Hi", tools=True):
        agent = self.agent if tools else self.agent_without_tools
        return agent.invoke({"messages": [HumanMessage(text)]})["messages"][-1].content

    def calls(self, model):
        return len(self.models[model].calls)


def test_a_limit_switches_to_the_next_model_and_back_when_it_expires(tmp_path):
    run = Run(tmp_path, {STRONG: [status_error("openrouter_429_rate_limit"), "strong again"], GEMINI: ["gemini"]})

    assert run.ask() == "gemini"
    assert run.notices == [f"{STRONG}: rate limited until 07:02:00 UTC. Using {GEMINI}."]
    cooldown = run.state.cooldown(STRONG, NOW)
    assert (cooldown.kind, cooldown.until, cooldown.is_estimate) == (
        FailureKind.RATE_LIMITED,
        NOW + timedelta(minutes=2),
        False,
    )

    run.clock.now = NOW + timedelta(minutes=1)
    assert run.ask() == "gemini"
    assert run.calls(STRONG) == 1
    assert len(run.notices) == 1

    run.clock.now = NOW + timedelta(minutes=2, seconds=1)
    assert run.ask() == "strong again"
    assert run.calls(STRONG) == 2
    assert run.notices[1:] == [f"{STRONG} is available again: switching back from {GEMINI}."]


def test_only_a_call_that_succeeds_reports_its_model(tmp_path):
    run = Run(tmp_path, {STRONG: ["strong", status_error("openrouter_429_rate_limit")], GEMINI: ["gemini"]})

    run.ask()
    run.ask()

    assert run.answered == [STRONG, GEMINI]


def test_a_paid_model_that_answers_is_announced_once_until_another_model_answers(tmp_path):
    run = Run(
        tmp_path,
        {STRONG: [status_error("openrouter_429_rate_limit"), "strong again"], PAID: ["paid"]},
        paid=(PAID,),
    )

    assert run.ask() == "paid"
    assert run.ask() == "paid"
    assert run.notices == [
        f"{STRONG}: rate limited until 07:02:00 UTC. Using {PAID}.",
        f"Answered by the paid model {PAID}.",
    ]

    run.clock.now = NOW + timedelta(minutes=2, seconds=1)
    assert run.ask() == "strong again"
    run.state.record_failure(
        STRONG, Failure(FailureKind.RATE_LIMITED, run.clock.now + timedelta(hours=1), False, ""), run.clock.now
    )
    assert run.ask() == "paid"
    assert run.notices[-1] == f"Answered by the paid model {PAID}."


def test_a_paid_model_refused_for_its_account_leaves_the_providers_free_models_in_use(tmp_path):
    run = Run(
        tmp_path,
        {
            STRONG: [status_error("openrouter_429_rate_limit"), "strong again"],
            PAID: [status_error("openrouter_402_no_credits")],
        },
        paid=(PAID,),
    )

    with pytest.raises(NoModelAvailable):
        run.ask()
    run.clock.now = NOW + timedelta(minutes=2, seconds=1)

    assert run.ask() == "strong again"
    assert run.calls(PAID) == 1
    assert run.state.cooldown(PAID, run.clock.now) is None


def test_a_cooldown_from_an_earlier_run_is_announced_once_and_the_model_not_called(tmp_path):
    run = Run(tmp_path, {STRONG: ["strong"], GEMINI: ["gemini"]})
    first = Run(tmp_path, {STRONG: [status_error("openrouter_429_rate_limit")], GEMINI: ["gemini"]})
    first.ask()

    assert run.ask() == "gemini"
    assert run.ask() == "gemini"
    assert run.calls(STRONG) == 0
    assert run.notices == [f"{STRONG}: rate limited until 07:02:00 UTC. Using {GEMINI}."]


def test_when_every_model_is_limited_the_error_says_when_the_first_one_is_free(tmp_path):
    run = Run(
        tmp_path,
        {
            STRONG: [status_error("openrouter_429_rate_limit")],
            GEMINI: [status_error("gemini_openai_429_resource_exhausted")],
        },
    )

    with pytest.raises(NoModelAvailable, match=r"first cooldown ends at about 07:01:00 UTC \(estimated\)"):
        run.ask()
    assert run.notices == [
        f"{STRONG}: rate limited until 07:02:00 UTC. Using {GEMINI}.",
        f"{GEMINI}: rate limited until about 07:01:00 UTC (estimated). No other model is available.",
    ]

    with pytest.raises(NoModelAvailable, match="07:01:00"):
        run.ask()
    assert (run.calls(STRONG), run.calls(GEMINI)) == (1, 1)


def test_a_cooldown_on_another_day_names_the_date(tmp_path):
    run = Run(tmp_path, {STRONG: [status_error("openrouter_429_rate_limit")]})
    run.clock.now = datetime(2026, 10, 20, 23, 0, tzinfo=UTC)

    with pytest.raises(NoModelAvailable, match="2026-10-21 07:02:00 UTC"):
        run.ask()


def test_a_request_too_large_for_the_catalogue_context_skips_the_model_without_a_cooldown(tmp_path):
    catalog = Catalog({"openrouter": {"models": {STRONG.model: {"limit": {"context": 50}, "tool_call": True}}}})
    run = Run(tmp_path, {STRONG: ["strong"], GEMINI: ["gemini"]}, catalog)

    assert run.ask("x" * 1000) == "gemini"
    assert run.calls(STRONG) == 0
    assert run.state.cooldown(STRONG, NOW) is None
    assert run.notices == [
        f"{STRONG}: the request is larger than its context (50 tokens, estimated), skipped for this request. "
        f"Using {GEMINI}."
    ]

    assert run.ask("Hi") == "strong"


def test_the_size_counts_the_system_message(tmp_path):
    catalog = Catalog({"openrouter": {"models": {STRONG.model: {"limit": {"context": 50}}}}})
    run = Run(tmp_path, {STRONG: ["strong"], GEMINI: ["gemini"]}, catalog)
    agent = create_agent(
        model=FakeChatModel(messages=iter(["unused"])), system_prompt="x" * 1000, middleware=[run.failover]
    )

    assert agent.invoke({"messages": [HumanMessage("Hi")]})["messages"][-1].content == "gemini"


def test_a_model_without_tool_use_is_skipped_only_when_the_request_has_tools(tmp_path):
    catalog = Catalog({"openrouter": {"models": {STRONG.model: {"limit": {"context": 100_000}, "tool_call": False}}}})
    run = Run(tmp_path, {STRONG: ["strong"], GEMINI: ["gemini"]}, catalog)

    assert run.ask(tools=True) == "gemini"
    assert run.calls(STRONG) == 0
    assert "does not support tool use" in run.notices[0]
    assert run.ask(tools=False) == "strong"


def test_a_model_the_catalogue_does_not_know_is_not_skipped(tmp_path):
    catalog = Catalog({"openrouter": {"models": {WEAK.model: {"limit": {"context": 10}}}}})
    run = Run(tmp_path, {STRONG: ["strong"], GEMINI: ["gemini"]}, catalog)

    assert run.ask("x" * 1000) == "strong"


def context_overflow() -> OpenAIAPIContextOverflowError:
    """What langchain-openai raises, without a status, when the provider says the context window is exceeded."""
    return OpenAIAPIContextOverflowError(
        message="Input tokens exceed the context window of this model.",
        request=httpx2.Request("POST", URL),
        body=None,
    )


@pytest.mark.parametrize(
    "error",
    [status_error("gemini_openai_400_too_large"), context_overflow()],
    ids=["400-too-large", "context-overflow"],
)
def test_a_request_the_provider_rejects_skips_the_model_for_that_request_only(tmp_path, error):
    run = Run(tmp_path, {GEMINI: [error, "gemini"], STRONG: ["strong"]})

    assert run.ask() == "strong"
    assert run.state.cooldown(GEMINI, NOW) is None
    assert run.notices == [f"{GEMINI}: the prompt is too large for this model, skipping it. Using {STRONG}."]
    assert run.ask() == "gemini"


def test_a_bad_key_skips_every_model_of_that_provider_for_the_run_without_a_cooldown(tmp_path):
    run = Run(
        tmp_path,
        {GEMINI: [status_error("gemini_openai_400_api_key_invalid")], GEMINI_2: ["gemini 2"], STRONG: ["strong"]},
    )

    assert run.ask() == "strong"
    assert run.ask() == "strong"
    assert (run.calls(GEMINI), run.calls(GEMINI_2)) == (1, 0)
    assert run.state.cooldown(GEMINI, NOW) is None
    [notice] = run.notices
    assert notice.startswith(f"{GEMINI}: gemini refused the call: check the key or the account")
    assert "not using gemini until TerLLM starts again" in notice
    assert notice.endswith(f"Using {STRONG}.")


def test_a_missing_key_skips_the_provider_and_is_named_when_nothing_is_left(tmp_path):
    run = Run(tmp_path, {GEMINI: ["gemini"], STRONG: [status_error("openrouter_401_invalid_key")]}, no_key=("gemini",))

    with pytest.raises(NoModelAvailable) as error:
        run.ask()

    assert "gemini: No gemini key. Run `terllm key set gemini`; " in str(error.value)
    assert ".." not in str(error.value)
    assert "openrouter: openrouter refused the call: check the key or the account" in str(error.value)
    assert run.calls(GEMINI) == 0


def test_a_missing_key_notice_reads_as_one_sentence(tmp_path):
    run = Run(tmp_path, {GEMINI: ["gemini"], STRONG: ["strong"]}, no_key=("gemini",))

    assert run.ask() == "strong"
    [notice] = run.notices
    assert ".." not in notice
    assert notice.endswith(f"Using {STRONG}.")


@pytest.mark.parametrize(
    ("error", "kind", "until"),
    [
        (status_error("openrouter_429_rate_limit"), FailureKind.RATE_LIMITED, NOW + timedelta(minutes=2)),
        (status_error("openrouter_404_model_gone"), FailureKind.MODEL_GONE, NOW + MODEL_GONE_COOLDOWN),
        (status_error("openrouter_503_unavailable"), FailureKind.TRANSIENT, NOW + TRANSIENT_COOLDOWN),
        (openai.APITimeoutError(httpx2.Request("POST", URL)), FailureKind.TRANSIENT, NOW + TRANSIENT_COOLDOWN),
        (
            openai.APIConnectionError(request=httpx2.Request("POST", URL)),
            FailureKind.TRANSIENT,
            NOW + TRANSIENT_COOLDOWN,
        ),
        (
            ValueError(error_body("openrouter_200_error_rate_limit")),
            FailureKind.RATE_LIMITED,
            NOW + DEFAULT_WAIT,
        ),
        (
            AIMessage("", response_metadata={"finish_reason": "error", "headers": {}}),
            FailureKind.TRANSIENT,
            NOW + TRANSIENT_COOLDOWN,
        ),
        (
            openai.APIStatusError(
                "error",
                response=httpx2.Response(502, text="<html>Bad gateway</html>", request=httpx2.Request("POST", URL)),
                body=None,
            ),
            FailureKind.TRANSIENT,
            NOW + TRANSIENT_COOLDOWN,
        ),
    ],
    ids=["429", "404", "503", "timeout", "connection", "error-in-200", "choice-error", "not-json"],
)
def test_a_failure_with_a_cooldown_is_kept_in_the_state(tmp_path, error, kind, until):
    run = Run(tmp_path, {STRONG: [error], GEMINI: ["gemini"]})

    assert run.ask() == "gemini"
    cooldown = run.state.cooldown(STRONG, NOW)
    assert (cooldown.kind, cooldown.until) == (kind, until)


@pytest.mark.parametrize("error", [RuntimeError("bug"), ValueError("not an error object")], ids=["runtime", "value"])
def test_any_other_exception_is_a_bug_and_propagates(tmp_path, error):
    run = Run(tmp_path, {STRONG: [error], GEMINI: ["gemini"]})

    with pytest.raises(type(error)):
        run.ask()
    assert run.calls(GEMINI) == 0
    assert run.state.cooldown(STRONG, NOW) is None


def test_every_attempt_is_counted(tmp_path):
    run = Run(tmp_path, {STRONG: [status_error("openrouter_503_unavailable")], GEMINI: ["gemini"]})

    run.ask()

    assert (run.state.usage(STRONG, NOW), run.state.usage(GEMINI, NOW)) == (1, 1)


def test_a_state_file_that_cannot_be_written_is_reported_once_and_the_run_goes_on(tmp_path, monkeypatch):
    def refuse(path, text, private):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("terllm.state.write_atomic", refuse)
    run = Run(tmp_path, {STRONG: [status_error("openrouter_503_unavailable"), "strong"], GEMINI: ["gemini"]})

    assert run.ask() == "gemini"
    assert run.ask() == "strong"
    assert run.notices.count("Could not write the state file (Permission denied): cooldowns are not kept.") == 1


def test_no_key_reaches_a_notice_or_the_error(tmp_path, monkeypatch):
    key = "sk-or-v1-made-up-not-a-real-key"
    monkeypatch.setenv("OPENROUTER_API_KEY", key)
    response = httpx2.Response(
        401,
        json={"error": {"code": 401, "message": f"Invalid key {key}"}},
        headers={"authorization": f"Bearer {key}"},
        request=httpx2.Request("POST", URL),
    )
    run = Run(tmp_path, {STRONG: [openai.AuthenticationError("error", response=response, body=None)]})

    with pytest.raises(NoModelAvailable) as error:
        run.ask()

    assert key not in str(error.value)
    assert all(key not in notice for notice in run.notices)


def test_the_middleware_opens_no_client_and_no_file():
    source = Path(middleware.__file__).read_text()
    tree = ast.parse(source)
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not imported & {"httpx2", "pathlib", "terllm.models", "terllm.files", "os", "io"}
    calls = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert "open" not in calls
