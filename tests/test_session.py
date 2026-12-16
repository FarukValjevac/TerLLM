import io
import json
from datetime import UTC, datetime, timedelta
from itertools import repeat

import httpx2
import openai
import platformdirs
import pytest
from conftest import FakeChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolCall
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.output.plain_text import PlainTextOutput
from prompt_toolkit.output.vt100 import Vt100_Output
from typer.testing import CliRunner

from terllm import agent, cli
from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.session import Session
from terllm.state import State

NOW = datetime(2026, 12, 16, 9, tzinfo=UTC)
GEMINI = ModelId("gemini", "gemini-x")
OPENROUTER = ModelId("openrouter", "vendor/model:free")
CTRL_C = "\x03"
CTRL_D = "\x04"


def rate_limited() -> openai.RateLimitError:
    request = httpx2.Request("POST", "https://example.invalid/chat/completions")
    response = httpx2.Response(429, headers={"retry-after": "120"}, json={"error": {}}, request=request)
    return openai.RateLimitError("rate limited", response=response, body=None)


def conversation(messages):
    return [(type(message).__name__, message.text) for message in messages if not isinstance(message, SystemMessage)]


class Chat:
    """A session over fake chat models, typed into through a pipe; everything it prints is in `printed`.

    Providers in `no_key` have no key; `now` is the clock.
    """

    def __init__(self, tmp_path, replies, models=(GEMINI,)):
        self.models = {model: FakeChatModel(messages=iter(replies.get(model, []))) for model in models}
        self.no_key = set()
        self.now = NOW
        self.builds = 0
        self.out = io.StringIO()
        self.root = tmp_path
        self.state = State(tmp_path / "state.json")
        self.session = Session(list(models), self._build, PlainTextOutput(self.out))

    def _build(self, models, **kwargs):
        self.builds += 1
        return agent.build_agent(
            models, self._chat_model, self.state, Catalog({}), lambda: self.now, root=self.root, **kwargs
        )

    def _chat_model(self, model):
        if model.provider in self.no_key:
            raise KeysError(f"No {model.provider} key.")
        return self.models[model]

    def type(self, text):
        with create_pipe_input() as pipe:
            pipe.send_text(text)
            self.session.run(PromptSession(input=pipe, output=DummyOutput()))

    @property
    def printed(self):
        return self.out.getvalue().splitlines()


def test_a_follow_up_reaches_the_model_with_the_earlier_turns(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Paris.", "About 2 million."]})

    chat.type(f"Capital of France?\rHow many people live there?\r{CTRL_D}")

    assert chat.printed == ["Paris.", "About 2 million."]
    first, second = chat.models[GEMINI].calls
    assert conversation(first) == [("HumanMessage", "Capital of France?")]
    assert conversation(second) == [
        ("HumanMessage", "Capital of France?"),
        ("AIMessage", "Paris."),
        ("HumanMessage", "How many people live there?"),
    ]
    assert chat.builds == 1


def test_exit_ends_the_session_and_blank_lines_are_ignored(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Hello."]})

    chat.type("\r  \rHi\r/exit\rnever asked\r")

    assert chat.printed == ["Hello."]
    assert len(chat.models[GEMINI].calls) == 1


def test_ctrl_c_at_the_prompt_clears_the_line_and_keeps_the_session(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Hello."]})

    chat.type(f"half a question{CTRL_C}Hi\r{CTRL_D}")

    assert chat.printed == ["Hello."]
    [call] = chat.models[GEMINI].calls
    assert conversation(call) == [("HumanMessage", "Hi")]


@pytest.mark.parametrize("answered_before", [False, True])
def test_a_cancelled_answer_returns_to_the_prompt_and_leaves_no_trace(tmp_path, answered_before):
    before = ["Hello.", KeyboardInterrupt()] if answered_before else [KeyboardInterrupt()]
    chat = Chat(tmp_path, {GEMINI: [*before, "Fine."]})
    first = "Hi\r" if answered_before else ""

    chat.type(f"{first}Write a novel\rHow are you?\r{CTRL_D}")

    assert chat.printed == [*(["Hello."] if answered_before else []), "Cancelled.", "Fine."]
    earlier = [("HumanMessage", "Hi"), ("AIMessage", "Hello.")] if answered_before else []
    assert conversation(chat.models[GEMINI].calls[-1]) == [*earlier, ("HumanMessage", "How are you?")]


def test_failover_notices_are_printed_on_their_own_lines_before_the_answer(tmp_path):
    chat = Chat(tmp_path, {GEMINI: [rate_limited()], OPENROUTER: ["From OpenRouter."]}, models=(GEMINI, OPENROUTER))

    chat.type(f"Hi\r{CTRL_D}")

    assert chat.printed == [
        f"{GEMINI}: rate limited until 09:02:00 UTC. Using {OPENROUTER}.",
        "From OpenRouter.",
    ]


def test_no_model_available_is_printed_and_the_session_goes_on(tmp_path):
    chat = Chat(tmp_path, {GEMINI: [rate_limited(), "Back."]})

    chat.type(f"Hi\r{CTRL_D}")
    chat.now = NOW + timedelta(minutes=3)
    chat.type(f"Hi again\r{CTRL_D}")

    notice, error, *rest = chat.printed
    assert notice == f"{GEMINI}: rate limited until 09:02:00 UTC. No other model is available."
    assert error.startswith("No model is available: the first cooldown ends at 09:02:00 UTC")
    assert rest == ["Back."]
    assert conversation(chat.models[GEMINI].calls[-1]) == [("HumanMessage", "Hi again")]


def test_a_missing_key_is_printed_and_the_next_turn_tries_again(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Hello."]})
    chat.no_key = {"gemini"}

    chat.type(f"Hi\r{CTRL_D}")
    chat.no_key = set()
    chat.type(f"Hi again\r{CTRL_D}")

    assert chat.printed == ["No gemini key.", "Hello."]
    [call] = chat.models[GEMINI].calls
    assert conversation(call) == [("HumanMessage", "Hi again")]


def test_new_models_build_a_new_agent_on_the_same_conversation(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Paris."], OPENROUTER: ["About 2 million."]}, models=(GEMINI, OPENROUTER))

    chat.type(f"Capital of France?\r{CTRL_D}")
    chat.session.models = [OPENROUTER]
    chat.type(f"How many people live there?\r{CTRL_D}")

    assert chat.builds == 2
    [call] = chat.models[OPENROUTER].calls
    assert conversation(call)[:2] == [("HumanMessage", "Capital of France?"), ("AIMessage", "Paris.")]


@pytest.fixture
def terminal(tmp_path, monkeypatch, serve):
    """`terllm` on a terminal typed into through a pipe, with its folders in `tmp_path` and one fake model."""
    for name in ("user_config_path", "user_state_path", "user_cache_path"):
        monkeypatch.setattr(platformdirs, name, lambda *args, **kwargs: tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"priority": [str(GEMINI)]}))
    monkeypatch.setattr(cli, "_is_terminal", lambda: True)
    server = serve(httpx2.Response(404))
    monkeypatch.setattr(cli, "http_client", lambda: server.client)
    monkeypatch.setattr(cli, "chat_model", lambda model, client: FakeChatModel(messages=iter(["Hello."])))

    def run(text):
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            pipe.send_text(text)
            return CliRunner().invoke(cli.app, [])

    return run


@pytest.mark.parametrize("leave", [CTRL_D, "/exit\r"])
def test_terllm_without_a_command_starts_a_session_and_leaves_with_exit_code_0(terminal, leave):
    result = terminal(f"Hi\r{leave}")

    assert result.exit_code == 0
    assert result.stdout == "Hello.\n"


def test_terllm_with_an_invalid_config_exits_1_before_the_session(terminal, tmp_path):
    (tmp_path / "config.json").write_text("{")

    result = terminal("Hi\r")

    assert result.exit_code == 1
    assert "is not valid JSON" in result.stderr


def test_a_call_limit_is_a_dimmed_notice_and_the_session_goes_on(tmp_path):
    loop = AIMessage("", tool_calls=[ToolCall(name="glob_search", args={"pattern": "*"}, id="call")])
    chat = Chat(tmp_path, {GEMINI: repeat(loop)})
    out = io.StringIO()
    chat.session = Session([GEMINI], chat._build, Vt100_Output(out, lambda: Size(24, 80), term="xterm"))

    chat.type(f"Loop.\r{CTRL_D}")
    chat.models[GEMINI].messages = iter(["Fine."])
    chat.type(f"How are you?\r{CTRL_D}")

    stopped = f"Stopped: the agent used its {agent.MODEL_CALL_LIMIT} model calls for one question without an answer."
    assert f"\x1b[0;90m{stopped}" in out.getvalue()
    assert "Fine." in out.getvalue()
    assert conversation(chat.models[GEMINI].calls[-1]) == [("HumanMessage", "How are you?")]


def test_notices_are_dimmed_on_a_terminal(tmp_path):
    out = io.StringIO()
    chat = Chat(tmp_path, {GEMINI: [KeyboardInterrupt()]})
    chat.session = Session([GEMINI], chat._build, Vt100_Output(out, lambda: Size(24, 80), term="xterm"))

    chat.type(f"Hi\r{CTRL_D}")

    assert "\x1b[0;90mCancelled." in out.getvalue()


def test_terllm_without_a_terminal_prints_its_help():
    result = CliRunner().invoke(cli.app, [], input="Hi\n")

    assert result.exit_code == 2
    assert "Usage" in result.output
    assert "interactive session" in result.output
