import re
from datetime import UTC, datetime
from itertools import count

import httpx2
import openai
import pytest
from conftest import FakeChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolCall, ToolMessage

from terllm import agent
from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.middleware import NoModelAvailable
from terllm.state import State

NOW = datetime(2026, 12, 16, 9, tzinfo=UTC)
GEMINI = ModelId("gemini", "gemini-middle")
OPENROUTER = ModelId("openrouter", "vendor/model:free")


def unauthorized() -> openai.AuthenticationError:
    request = httpx2.Request("POST", "https://example.invalid/chat/completions")
    response = httpx2.Response(401, json={"error": {"code": 401, "message": "bad key"}}, request=request)
    return openai.AuthenticationError("unauthorized", response=response, body=None)


def rate_limited() -> openai.RateLimitError:
    request = httpx2.Request("POST", "https://example.invalid/chat/completions")
    response = httpx2.Response(429, headers={"retry-after": "120"}, json={"error": {}}, request=request)
    return openai.RateLimitError("rate limited", response=response, body=None)


def tool_call(name: str, number: int = 0, **args) -> ToolCall:
    return ToolCall(name=name, args=args, id=f"call-{name}-{number}")


def calling(*calls: ToolCall) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


def ask(tmp_path, chat_model, models=(GEMINI, OPENROUTER), catalog=None):
    """`agent.ask` in the folder `tmp_path / "project"`; returns the answer and the notices, tool lines included."""
    root = tmp_path / "project"
    root.mkdir(exist_ok=True)
    notices = []
    answer = agent.ask(
        "What does main.py do?",
        list(models),
        chat_model,
        State(tmp_path / "state.json"),
        catalog or Catalog({}),
        lambda: NOW,
        notices.append,
        root,
    )
    return answer, notices


def test_the_answer_is_the_text_of_the_last_ai_message(tmp_path):
    model = FakeChatModel(messages=iter([AIMessage(content=[{"type": "text", "text": "It prints "}, "hello."])]))

    answer, notices = ask(tmp_path, lambda model_id: model)

    assert answer == "It prints hello."
    assert notices == []
    [messages] = model.calls
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == agent.SYSTEM_PROMPT
    assert messages[-1].content == "What does main.py do?"


def test_a_provider_without_a_key_is_skipped(tmp_path):
    def chat_model(model_id):
        if model_id.provider == "gemini":
            raise KeysError("No gemini key.")
        return FakeChatModel(messages=iter(["From OpenRouter."]))

    answer, notices = ask(tmp_path, chat_model)

    assert answer == "From OpenRouter."
    [notice] = notices
    assert notice.startswith(f"{GEMINI}: No gemini key.")
    assert notice.endswith(f"Using {OPENROUTER}.")


def test_no_key_for_any_provider_names_every_provider(tmp_path):
    def chat_model(model_id):
        raise KeysError(f"No {model_id.provider} key.")

    with pytest.raises(KeysError, match=r"^No gemini key\. No openrouter key\.$"):
        ask(tmp_path, chat_model, models=(GEMINI, ModelId("gemini", "other"), OPENROUTER))


def test_each_ask_gets_its_own_failover(tmp_path):
    """A provider that refused its key in one run is tried again in the next."""
    model = FakeChatModel(messages=iter([unauthorized(), "From Gemini."]))

    with pytest.raises(NoModelAvailable, match="gemini"):
        ask(tmp_path, lambda model_id: model, models=(GEMINI,))
    answer, _ = ask(tmp_path, lambda model_id: model, models=(GEMINI,))

    assert answer == "From Gemini."


def test_the_system_prompt_states_rules_not_numbered_steps():
    assert not re.search(r"^\s*\d+[.)]", agent.SYSTEM_PROMPT, re.MULTILINE)


def test_the_agent_reads_a_file_and_answers_from_it(tmp_path):
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "main.py").write_text("print('hello')\n")
    model = FakeChatModel(messages=iter([calling(tool_call("read_file", path="main.py")), "It prints hello."]))

    answer, notices = ask(tmp_path, lambda model_id: model)

    assert answer == "It prints hello."
    assert notices == ["read_file main.py"]
    [result] = [message for message in model.calls[1] if isinstance(message, ToolMessage)]
    assert "print('hello')" in result.content


def test_a_tool_line_shows_the_main_argument_on_one_line_without_keys(tmp_path, monkeypatch):
    key = "test-key-not-real"
    monkeypatch.setenv("OPENROUTER_API_KEY", key)
    search = tool_call("grep_search", pattern=f"def\n  main {key}", include="*.py")
    glob = tool_call("glob_search", path="/src", pattern="*.py")
    model = FakeChatModel(messages=iter([calling(search, glob), "None."]))

    _, notices = ask(tmp_path, lambda model_id: model)

    assert sorted(notices) == ["glob_search *.py", "grep_search def main [REDACTED]"]


def looping(calls_per_turn: int) -> FakeChatModel:
    """A model that calls `glob_search` `calls_per_turn` times at once on every turn and never answers."""
    turns = (
        calling(*(tool_call("glob_search", 100 * turn + n, pattern="*") for n in range(calls_per_turn)))
        for turn in count()
    )
    return FakeChatModel(messages=turns)


def test_an_agent_that_keeps_calling_a_tool_stops_at_the_model_call_limit(tmp_path):
    model = looping(1)

    with pytest.raises(agent.CallLimitReached) as stopped:
        ask(tmp_path, lambda model_id: model)

    assert str(stopped.value) == (
        f"Stopped: the agent used its {agent.MODEL_CALL_LIMIT} model calls for one question without an answer. "
        "Ask something narrower."
    )
    assert len(model.calls) == agent.MODEL_CALL_LIMIT


def test_parallel_tool_calls_stop_at_the_tool_call_limit_before_running(tmp_path):
    model = looping(7)
    notices = []

    with pytest.raises(agent.CallLimitReached) as stopped:
        agent.ask(
            "Loop.",
            [GEMINI],
            lambda model_id: model,
            State(tmp_path / "state.json"),
            Catalog({}),
            lambda: NOW,
            notices.append,
            tmp_path,
        )

    assert str(stopped.value) == (
        f"Stopped: the agent reached its limit of {agent.TOOL_CALL_LIMIT} tool calls for one question. "
        "Ask something narrower."
    )
    assert len(notices) == agent.TOOL_CALL_LIMIT // 7 * 7
    assert len(model.calls) < agent.MODEL_CALL_LIMIT


def test_failover_notices_and_tool_lines_arrive_in_order(tmp_path):
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "main.py").write_text("print('hello')\n")
    gemini = FakeChatModel(messages=iter([calling(tool_call("read_file", path="main.py")), rate_limited()]))
    openrouter = FakeChatModel(messages=iter([calling(tool_call("grep_search", pattern="hello")), "It prints hello."]))
    models = {GEMINI: gemini, OPENROUTER: openrouter}

    answer, notices = ask(tmp_path, models.__getitem__)

    assert answer == "It prints hello."
    assert notices == [
        "read_file main.py",
        f"{GEMINI}: rate limited until 09:02:00 UTC. Using {OPENROUTER}.",
        "grep_search hello",
    ]


def test_a_model_without_tool_use_is_skipped_once_the_agent_has_tools(tmp_path):
    catalog = Catalog({"openrouter": {"models": {OPENROUTER.model: {"tool_call": False}}}})
    strong = ModelId("openrouter", "vendor/strong:free")
    weak = FakeChatModel(messages=iter(["From the next model."]))
    models = {OPENROUTER: FakeChatModel(messages=iter([])), strong: weak}

    answer, notices = ask(tmp_path, models.__getitem__, models=(OPENROUTER, strong), catalog=catalog)

    assert answer == "From the next model."
    assert notices == [f"{OPENROUTER}: it does not support tool use, skipped for this request. Using {strong}."]
    assert models[OPENROUTER].calls == []
