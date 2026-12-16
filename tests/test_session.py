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
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.output.plain_text import PlainTextOutput
from prompt_toolkit.output.vt100 import Vt100_Output
from typer.testing import CliRunner

from terllm import agent, cli
from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.limits import Failure, FailureKind
from terllm.session import COMMANDS, Session
from terllm.state import State

NOW = datetime(2026, 12, 16, 9, tzinfo=UTC)
GEMINI = ModelId("gemini", "gemini-x")
OPENROUTER = ModelId("openrouter", "vendor/model:free")
CTRL_C = "\x03"
CTRL_D = "\x04"
BY_GEMINI = f"— {GEMINI}"
BY_OPENROUTER = f"— {OPENROUTER}"


def rate_limited() -> openai.RateLimitError:
    request = httpx2.Request("POST", "https://example.invalid/chat/completions")
    response = httpx2.Response(429, headers={"retry-after": "120"}, json={"error": {}}, request=request)
    return openai.RateLimitError("rate limited", response=response, body=None)


def key_refused() -> openai.AuthenticationError:
    request = httpx2.Request("POST", "https://example.invalid/chat/completions")
    response = httpx2.Response(401, json={"error": {"code": 401, "message": "Invalid key"}}, request=request)
    return openai.AuthenticationError("refused", response=response, body=None)


def conversation(messages):
    return [(type(message).__name__, message.text) for message in messages if not isinstance(message, SystemMessage)]


class Chat:
    """A session over fake chat models, typed into through a pipe; everything it prints is in `printed`.

    Providers in `no_key` have no key; `now` is the clock. With `terminal`, it prints as on a terminal, colours
    included.
    """

    def __init__(self, tmp_path, replies, models=(GEMINI,), terminal=False):
        self.models = {model: FakeChatModel(messages=iter(replies.get(model, []))) for model in models}
        self.no_key = set()
        self.now = NOW
        self.builds = 0
        self.out = io.StringIO()
        self.root = tmp_path
        self.state = State(tmp_path / "state.json")
        self.session = Session(
            list(models),
            self._build,
            Vt100_Output(self.out, lambda: Size(24, 80), term="xterm") if terminal else PlainTextOutput(self.out),
            statuses=lambda models: self.state.status(models, self.now),
            providers=lambda notify: [],
        )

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
            self.prompt = PromptSession(input=pipe, output=DummyOutput())
            self.session.run(self.prompt)

    @property
    def printed(self):
        return self.out.getvalue().splitlines()


def test_a_follow_up_reaches_the_model_with_the_earlier_turns(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Paris.", "About 2 million."]})

    chat.type(f"Capital of France?\rHow many people live there?\r{CTRL_D}")

    assert chat.printed == ["Paris.", BY_GEMINI, "About 2 million.", BY_GEMINI]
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

    assert chat.printed == ["Hello.", BY_GEMINI]
    assert len(chat.models[GEMINI].calls) == 1


def test_ctrl_c_at_the_prompt_clears_the_line_and_keeps_the_session(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Hello."]})

    chat.type(f"half a question{CTRL_C}Hi\r{CTRL_D}")

    assert chat.printed == ["Hello.", BY_GEMINI]
    [call] = chat.models[GEMINI].calls
    assert conversation(call) == [("HumanMessage", "Hi")]


@pytest.mark.parametrize("answered_before", [False, True])
def test_a_cancelled_answer_returns_to_the_prompt_and_leaves_no_trace(tmp_path, answered_before):
    before = ["Hello.", KeyboardInterrupt()] if answered_before else [KeyboardInterrupt()]
    chat = Chat(tmp_path, {GEMINI: [*before, "Fine."]})
    first = "Hi\r" if answered_before else ""

    chat.type(f"{first}Write a novel\rHow are you?\r{CTRL_D}")

    assert chat.printed == [*(["Hello.", BY_GEMINI] if answered_before else []), "Cancelled.", "Fine.", BY_GEMINI]
    earlier = [("HumanMessage", "Hi"), ("AIMessage", "Hello.")] if answered_before else []
    assert conversation(chat.models[GEMINI].calls[-1]) == [*earlier, ("HumanMessage", "How are you?")]


def test_failover_notices_are_printed_on_their_own_lines_before_the_answer(tmp_path):
    chat = Chat(tmp_path, {GEMINI: [rate_limited()], OPENROUTER: ["From OpenRouter."]}, models=(GEMINI, OPENROUTER))

    chat.type(f"Hi\r{CTRL_D}")

    assert chat.printed == [
        f"{GEMINI}: rate limited until 09:02:00 UTC. Using {OPENROUTER}.",
        "From OpenRouter.",
        BY_OPENROUTER,
    ]


def test_the_toolbar_shows_auto_and_after_a_failover_the_model_that_answered(tmp_path):
    replies = {GEMINI: ["From Gemini.", rate_limited()], OPENROUTER: ["From OpenRouter."]}
    chat = Chat(tmp_path, replies, models=(GEMINI, OPENROUTER))
    assert chat.session.toolbar() == "model: auto"

    chat.type(f"One\r{CTRL_D}")
    assert chat.prompt.bottom_toolbar() == f"model: auto, {GEMINI} answered last"

    chat.type(f"Two\r{CTRL_D}")
    assert chat.prompt.bottom_toolbar() == f"model: auto, {OPENROUTER} answered last"
    assert chat.printed[-2:] == ["From OpenRouter.", BY_OPENROUTER]


def test_the_toolbar_shows_a_pinned_model_until_model_auto(tmp_path):
    chat = Chat(tmp_path, {OPENROUTER: ["From OpenRouter."]}, models=(GEMINI, OPENROUTER))

    chat.type(f"/model {OPENROUTER}\r{CTRL_D}")
    assert chat.prompt.bottom_toolbar() == f"model: {OPENROUTER} (pinned)"

    chat.type(f"Hi\r/model auto\r{CTRL_D}")
    assert chat.prompt.bottom_toolbar() == f"model: auto, {OPENROUTER} answered last"


def test_an_unanswered_question_gets_no_marker_and_leaves_the_toolbar(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Hello.", rate_limited()]})

    chat.type(f"Hi\rHi again\r{CTRL_D}")

    assert chat.printed[-1].startswith("No model is available")
    assert BY_GEMINI not in chat.printed[2:]
    assert chat.session.toolbar() == f"model: auto, {GEMINI} answered last"


def test_no_model_available_is_printed_and_the_session_goes_on(tmp_path):
    chat = Chat(tmp_path, {GEMINI: [rate_limited(), "Back."]})

    chat.type(f"Hi\r{CTRL_D}")
    chat.now = NOW + timedelta(minutes=3)
    chat.type(f"Hi again\r{CTRL_D}")

    notice, error, *rest = chat.printed
    assert notice == f"{GEMINI}: rate limited until 09:02:00 UTC. No other model is available."
    assert error.startswith("No model is available: the first cooldown ends at 09:02:00 UTC")
    assert rest == ["Back.", BY_GEMINI]
    assert conversation(chat.models[GEMINI].calls[-1]) == [("HumanMessage", "Hi again")]


def test_a_missing_key_is_printed_and_the_next_turn_tries_again(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Hello."]})
    chat.no_key = {"gemini"}

    chat.type(f"Hi\r{CTRL_D}")
    chat.no_key = set()
    chat.type(f"Hi again\r{CTRL_D}")

    assert chat.printed == ["No gemini key.", "Hello.", BY_GEMINI]
    [call] = chat.models[GEMINI].calls
    assert conversation(call) == [("HumanMessage", "Hi again")]


def test_a_new_model_builds_a_new_agent_on_the_same_conversation(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Paris."], OPENROUTER: ["About 2 million."]}, models=(GEMINI, OPENROUTER))

    chat.type(f"Capital of France?\r/model {OPENROUTER}\rHow many people live there?\r{CTRL_D}")

    assert chat.builds == 2
    [call] = chat.models[OPENROUTER].calls
    assert conversation(call)[:2] == [("HumanMessage", "Capital of France?"), ("AIMessage", "Paris.")]


def test_a_pinned_model_answers_everything_until_model_auto_brings_failover_back(tmp_path):
    replies = {GEMINI: ["From Gemini.", rate_limited()], OPENROUTER: ["From OpenRouter."] * 3}
    chat = Chat(tmp_path, replies, models=(GEMINI, OPENROUTER))

    chat.type(f"/model {OPENROUTER}\rOne\rTwo\r/model auto\rThree\rFour\r{CTRL_D}")

    assert chat.printed == [
        f"Pinned {OPENROUTER} for this session: /model auto goes back to failover.",
        "From OpenRouter.",
        BY_OPENROUTER,
        "From OpenRouter.",
        BY_OPENROUTER,
        "Automatic failover over the models in priority order.",
        "From Gemini.",
        BY_GEMINI,
        f"{GEMINI}: rate limited until 09:02:00 UTC. Using {OPENROUTER}.",
        "From OpenRouter.",
        BY_OPENROUTER,
    ]
    assert [conversation(call)[-1] for call in chat.models[GEMINI].calls] == [
        ("HumanMessage", "Three"),
        ("HumanMessage", "Four"),
    ]


@pytest.mark.parametrize("pick", ["2", str(OPENROUTER)])
def test_model_lists_the_models_with_their_status_and_pins_the_pick(tmp_path, pick):
    chat = Chat(tmp_path, {OPENROUTER: ["From OpenRouter."]}, models=(GEMINI, OPENROUTER))
    chat.state.record_request(OPENROUTER, NOW)

    chat.type(f"/model\r{pick}\rHi\r{CTRL_D}")

    assert [line.split() for line in chat.printed[:3]] == [
        ["#", "MODEL", "STATUS", "UNTIL", "FAILURE", "REQUESTS", "TODAY"],
        ["1", str(GEMINI), "available", "-", "-", "0"],
        ["2", str(OPENROUTER), "available", "-", "-", "1"],
    ]
    assert chat.printed[3:] == [
        "In use: automatic failover",
        f"Pinned {OPENROUTER} for this session: /model auto goes back to failover.",
        "From OpenRouter.",
        BY_OPENROUTER,
    ]
    assert chat.models[GEMINI].calls == []


def test_model_with_an_empty_pick_keeps_the_model_in_use(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["From Gemini."]}, models=(GEMINI, OPENROUTER))

    chat.type(f"/model\r\rHi\r{CTRL_D}")

    assert chat.printed[-3:] == ["In use: automatic failover", "From Gemini.", BY_GEMINI]
    assert chat.builds == 1


def test_any_valid_id_can_be_pinned_even_one_not_in_the_config(tmp_path):
    chat = Chat(tmp_path, {OPENROUTER: ["From OpenRouter."]}, models=(GEMINI, OPENROUTER))
    chat.session = Session(
        [GEMINI], chat._build, PlainTextOutput(chat.out), statuses=lambda models: [], providers=lambda notify: []
    )

    chat.type(f"/model {OPENROUTER}\rHi\r{CTRL_D}")

    assert chat.printed[-2:] == ["From OpenRouter.", BY_OPENROUTER]


def test_a_limit_on_a_pinned_model_is_reported_with_its_reset_time_and_nothing_switches(tmp_path):
    chat = Chat(tmp_path, {GEMINI: [rate_limited()], OPENROUTER: ["From OpenRouter."]}, models=(GEMINI, OPENROUTER))

    chat.type(f"/model 1\rHi\rHi again\r{CTRL_D}")

    assert chat.printed[1:] == [
        f"{GEMINI}: rate limited until 09:02:00 UTC. No other model is available.",
        "No model is available: the first cooldown ends at 09:02:00 UTC.",
        f"{GEMINI} is pinned, so nothing switches: /model auto goes back to failover.",
        "No model is available: the first cooldown ends at 09:02:00 UTC.",
        f"{GEMINI} is pinned, so nothing switches: /model auto goes back to failover.",
    ]
    assert chat.models[OPENROUTER].calls == []


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("/", "Unknown command /: /help lists the commands."),
        ("/unknown now", "Unknown command /unknown: /help lists the commands."),
        ("/model 3", "There is no model 3: /model lists the models."),
        (
            "/model gpt-5",
            "'gpt-5' is not a provider/model ID with a known provider (gemini, openrouter): /model lists the models.",
        ),
    ],
)
def test_an_unknown_command_or_model_gets_a_short_message_and_the_session_goes_on(tmp_path, command, message):
    chat = Chat(tmp_path, {GEMINI: ["Hello."]}, models=(GEMINI, OPENROUTER))

    chat.type(f"{command}\rHi\r{CTRL_D}")

    assert chat.printed == [message, "Hello.", BY_GEMINI]
    [call] = chat.models[GEMINI].calls
    assert conversation(call) == [("HumanMessage", "Hi")]


def test_a_refused_key_stays_skipped_when_the_model_changes(tmp_path):
    replies = {GEMINI: [key_refused()], OPENROUTER: ["From OpenRouter."] * 2}
    chat = Chat(tmp_path, replies, models=(GEMINI, OPENROUTER))

    chat.type(f"Hi\r/model {OPENROUTER}\r/model auto\rHi again\r/model 1\rAnd again\r{CTRL_D}")

    assert chat.builds == 3
    assert len(chat.models[GEMINI].calls) == 1
    assert chat.printed[-2].startswith("No model is available: gemini: ")
    assert len(chat.models[OPENROUTER].calls) == 2


def test_clear_starts_a_new_conversation(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Paris.", "Hello."]})

    chat.type(f"Capital of France?\r/clear\rHi\r{CTRL_D}")

    assert chat.printed == ["Paris.", BY_GEMINI, "Started a new conversation.", "Hello.", BY_GEMINI]
    assert conversation(chat.models[GEMINI].calls[-1]) == [("HumanMessage", "Hi")]
    assert chat.builds == 1


def test_help_lists_every_command(tmp_path):
    chat = Chat(tmp_path, {})

    chat.type(f"/help\r{CTRL_D}")

    assert [line.split()[0] for line in chat.printed] == ["COMMAND", *COMMANDS]


@pytest.mark.parametrize(
    ("text", "completions"),
    [
        ("/mo", ["/model", "/models"]),
        ("/", list(COMMANDS)),
        ("Where is /", []),
        ("/model ", ["auto", str(GEMINI), str(OPENROUTER)]),
        ("/model open", [str(OPENROUTER)]),
        ("/status ", []),
    ],
)
def test_tab_completes_the_commands_and_the_model_ids(tmp_path, text, completions):
    chat = Chat(tmp_path, {}, models=(GEMINI, OPENROUTER))
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput())
        pipe.send_text(CTRL_D)
        chat.session.run(prompt)

    assert [c.text for c in prompt.completer.get_completions(Document(text), CompleteEvent())] == completions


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
    assert result.stdout == f"Hello.\n{BY_GEMINI}\n"


def test_models_and_status_in_the_session_print_what_the_commands_print(terminal, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_clock", lambda: NOW)
    monkeypatch.setattr(cli, "http_client", lambda: httpx2.Client(transport=httpx2.MockTransport(not_found)))
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-real-key")
    state = State(tmp_path / "state.json")
    state.record_request(GEMINI, NOW)
    state.record_failure(GEMINI, Failure(FailureKind.RATE_LIMITED, NOW + timedelta(hours=1), False, ""), NOW)

    status = CliRunner().invoke(cli.app, ["status"])
    models = CliRunner().invoke(cli.app, ["models"])
    session = terminal("/status\r/models\r/exit\r")

    assert "limited" in status.stdout
    assert "openrouter: could not list models: HTTP 404" in models.stderr
    assert session.stdout == status.stdout + models.stderr + models.stdout


def not_found(request):
    return httpx2.Response(404)


def test_terllm_with_an_invalid_config_exits_1_before_the_session(terminal, tmp_path):
    (tmp_path / "config.json").write_text("{")

    result = terminal("Hi\r")

    assert result.exit_code == 1
    assert "is not valid JSON" in result.stderr


def test_a_call_limit_is_a_dimmed_notice_and_the_session_goes_on(tmp_path):
    loop = AIMessage("", tool_calls=[ToolCall(name="glob_search", args={"pattern": "*"}, id="call")])
    chat = Chat(tmp_path, {GEMINI: repeat(loop)}, terminal=True)
    out = chat.out

    chat.type(f"Loop.\r{CTRL_D}")
    chat.models[GEMINI].messages = iter(["Fine."])
    chat.type(f"How are you?\r{CTRL_D}")

    stopped = f"Stopped: the agent used its {agent.MODEL_CALL_LIMIT} model calls for one question without an answer."
    assert f"\x1b[0;90m{stopped}" in out.getvalue()
    assert "Fine." in out.getvalue()
    assert conversation(chat.models[GEMINI].calls[-1]) == [("HumanMessage", "How are you?")]


def test_the_model_that_answered_is_a_dimmed_line_after_the_answer(tmp_path):
    chat = Chat(tmp_path, {GEMINI: ["Hello."]}, terminal=True)

    chat.type(f"Hi\r{CTRL_D}")

    assert f"\x1b[0;90m{BY_GEMINI}\x1b[0m" in chat.out.getvalue()


def test_notices_are_dimmed_on_a_terminal(tmp_path):
    chat = Chat(tmp_path, {GEMINI: [KeyboardInterrupt()]}, terminal=True)
    out = chat.out

    chat.type(f"Hi\r{CTRL_D}")

    assert "\x1b[0;90mCancelled." in out.getvalue()


def test_terllm_without_a_terminal_prints_its_help():
    result = CliRunner().invoke(cli.app, [], input="Hi\n")

    assert result.exit_code == 2
    assert "Usage" in result.output
    assert "interactive session" in result.output
