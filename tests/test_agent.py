import json
import re
from datetime import UTC, datetime
from itertools import count

import httpx2
import openai
import pytest
from conftest import Cut, FakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolCall, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import Field

from terllm import agent
from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.middleware import LAST_CALL_PROMPT, AnswerStopped, NoModelAvailable
from terllm.models import chat_model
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


@pytest.mark.parametrize("prompt", [agent.SYSTEM_PROMPT, agent.CHANGING_PROMPT, agent.TODO_PROMPT])
def test_the_prompts_state_rules_not_numbered_steps(prompt):
    assert not re.search(r"^\s*\d+[.)]", prompt, re.MULTILINE)


def test_the_agent_reads_a_file_and_answers_from_it(tmp_path):
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "main.py").write_text("print('hello')\n")
    model = FakeChatModel(messages=iter([calling(tool_call("read_file", path="main.py")), "It prints hello."]))

    answer, notices = ask(tmp_path, lambda model_id: model)

    assert answer == "It prints hello."
    assert notices == ["read_file main.py"]
    [result] = [message for message in model.calls[1] if isinstance(message, ToolMessage)]
    assert "print('hello')" in result.content


def test_a_tool_line_shows_the_main_argument_on_one_line(tmp_path):
    search = tool_call("grep_search", pattern="def\n  main\r(", include="*.py")
    glob = tool_call("glob_search", path="/src", pattern="*.py")
    model = FakeChatModel(messages=iter([calling(search, glob), "None."]))

    _, notices = ask(tmp_path, lambda model_id: model)

    assert sorted(notices) == ["glob_search *.py", "grep_search def main ("]


def looping(calls_per_turn: int) -> FakeChatModel:
    """A model that calls `glob_search` `calls_per_turn` times at once on every turn and never answers."""
    turns = (
        calling(*(tool_call("glob_search", 100 * turn + n, pattern="*") for n in range(calls_per_turn)))
        for turn in count()
    )
    return FakeChatModel(messages=turns)


class ToolsSeen(FakeChatModel):
    """A `FakeChatModel` that keeps the number of the call each time tools are bound for one."""

    bound: list[int] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bound.append(len(self.calls))
        return self


def test_the_last_allowed_model_call_answers_without_tools(tmp_path):
    loops = (calling(tool_call("glob_search", turn, pattern="*")) for turn in range(agent.MODEL_CALL_LIMIT - 1))
    model = ToolsSeen(messages=iter([*loops, "From what I read, nothing."]))

    answer, _ = ask(tmp_path, lambda model_id: model)

    assert answer == "From what I read, nothing."
    assert len(model.calls) == agent.MODEL_CALL_LIMIT
    assert model.bound == list(range(agent.MODEL_CALL_LIMIT - 1))
    assert model.calls[-1][0].content == f"{agent.SYSTEM_PROMPT}\n\n{LAST_CALL_PROMPT}"
    assert model.calls[-2][0].content == agent.SYSTEM_PROMPT


def test_an_agent_that_calls_a_tool_on_its_last_call_still_stops_at_the_model_call_limit(tmp_path):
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


THREAD = {"configurable": {"thread_id": "session"}}


def changing(tmp_path, model):
    """An agent that can change the folder `tmp_path / "project"`, which holds `main.py`, and its notices."""
    root = tmp_path / "project"
    root.mkdir()
    (root / "main.py").write_text("print('hello')\n")
    notices = []
    built = agent.build_agent(
        [GEMINI],
        lambda model_id: model,
        State(tmp_path / "state.json"),
        Catalog({}),
        lambda: NOW,
        notices.append,
        root,
        InMemorySaver(),
        can_change=True,
    )
    return built, root, notices


def sent_bodies(tmp_path, memory_keyring, serve, can_change):
    """The request bodies an agent sends for one question."""
    memory_keyring.set_password("terllm", "gemini", "gemini-key-not-real")
    reply = {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1_800_000_000,
        "model": GEMINI.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Done."}, "finish_reason": "stop"}],
    }
    server = serve(httpx2.Response(200, json=reply))
    root = tmp_path / "project"
    root.mkdir()
    built = agent.build_agent(
        [GEMINI],
        lambda model_id: chat_model(model_id, server.client),
        State(tmp_path / "state.json"),
        Catalog({}),
        lambda: NOW,
        lambda notice: None,
        root,
        InMemorySaver() if can_change else None,
        can_change=can_change,
    )

    built.invoke({"messages": [HumanMessage("Hi")]}, THREAD)

    return [json.loads(request.content) for request in server.requests]


def sent_system_messages(tmp_path, memory_keyring, serve, can_change):
    """The system messages in the request bodies an agent sends for one question."""
    bodies = sent_bodies(tmp_path, memory_keyring, serve, can_change)
    return [[message for message in body["messages"] if message["role"] == "system"] for body in bodies]


@pytest.mark.parametrize("can_change", [False, True])
def test_the_agent_is_told_a_subagent_changes_files_only_in_a_session(tmp_path, memory_keyring, serve, can_change):
    [body] = sent_bodies(tmp_path, memory_keyring, serve, can_change)

    [task] = [tool["function"]["description"] for tool in body["tools"] if tool["function"]["name"] == "task"]
    changes = "edits files and runs commands there after the user approves each change"
    assert (changes in task) == can_change
    assert (changes in body["messages"][0]["content"]) == can_change


def test_with_can_change_the_system_message_is_sent_as_one_string(tmp_path, memory_keyring, serve):
    [[system]] = sent_system_messages(tmp_path, memory_keyring, serve, can_change=True)

    assert system["content"] == f"{agent.CHANGING_PROMPT}\n\n{agent.TODO_PROMPT}"


def test_a_read_only_agent_sends_its_system_message_unchanged(tmp_path, memory_keyring, serve):
    [[system]] = sent_system_messages(tmp_path, memory_keyring, serve, can_change=False)

    assert system["content"] == agent.SYSTEM_PROMPT


def snapshot(root):
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def start(built, prompt="Change main.py."):
    """Run `built` until it stops; returns the calls it asks to approve."""
    [stop] = built.invoke({"messages": [HumanMessage(prompt)]}, THREAD)["__interrupt__"]
    return stop.value["action_requests"]


def decide(built, *decisions):
    return built.invoke(Command(resume={"decisions": [{"type": decision} for decision in decisions]}), THREAD)


EDIT = tool_call("edit_file", path="main.py", old="hello", new="bye")
SHELL = tool_call("shell", command="touch marker")
CHANGED = {
    "edit_file": lambda root: (root / "main.py").read_text() == "print('bye')\n",
    "shell": lambda root: (root / "marker").exists(),
}


@pytest.mark.parametrize(("call", "line"), [(EDIT, "edit_file main.py"), (SHELL, "shell touch marker")])
def test_a_change_waits_for_a_yes_and_runs_after_it(tmp_path, call, line):
    model = FakeChatModel(messages=iter([calling(call), "Done."]))
    built, root, notices = changing(tmp_path, model)
    before = snapshot(root)

    [request] = start(built)

    assert (request["name"], request["args"]) == (call["name"], call["args"])
    assert snapshot(root) == before
    assert notices == []
    assert len(model.calls) == 1

    messages = decide(built, "approve")["messages"]

    assert CHANGED[call["name"]](root)
    assert notices == [line]
    assert messages[-1].content == "Done."
    [result] = [message for message in model.calls[1] if isinstance(message, ToolMessage)]
    assert result.status == "success"


@pytest.mark.parametrize("call", [EDIT, SHELL])
def test_a_no_changes_nothing_and_goes_back_to_the_agent_as_the_tool_result(tmp_path, call):
    model = FakeChatModel(messages=iter([calling(call), calling(tool_call("read_file", path="main.py")), "I left it."]))
    built, root, notices = changing(tmp_path, model)
    before = snapshot(root)
    start(built)

    messages = decide(built, "reject")["messages"]

    assert snapshot(root) == before
    assert notices == ["read_file main.py"]
    assert messages[-1].content == "I left it."
    [rejection, _] = [message for message in model.calls[2] if isinstance(message, ToolMessage)]
    assert (rejection.name, rejection.tool_call_id, rejection.status) == (call["name"], call["id"], "error")
    assert rejection.content.startswith(f"User rejected the tool call for `{call['name']}`")


def test_calls_of_one_turn_are_decided_together_in_order(tmp_path):
    model = FakeChatModel(messages=iter([calling(EDIT, tool_call("read_file", path="main.py"), SHELL), "Edited only."]))
    built, root, notices = changing(tmp_path, model)

    assert [request["name"] for request in start(built)] == ["edit_file", "shell"]
    assert notices == []

    decide(built, "approve", "reject")

    assert CHANGED["edit_file"](root)
    assert not CHANGED["shell"](root)
    assert sorted(notices) == ["edit_file main.py", "read_file main.py"]


def test_a_tool_line_of_a_command_is_one_line_and_shows_no_file_contents(tmp_path):
    command = tool_call("shell", command="echo 'hi'\n  > /dev/null")
    model = FakeChatModel(messages=iter([calling(EDIT, command), "Done."]))
    built, _, notices = changing(tmp_path, model)
    start(built)

    decide(built, "approve", "approve")

    assert sorted(notices) == [
        "edit_file main.py",
        "shell echo 'hi' > /dev/null",
    ]


def test_ask_cannot_change_anything(tmp_path):
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "main.py").write_text("print('hello')\n")
    model = FakeChatModel(messages=iter([calling(EDIT, SHELL), "I cannot."]))

    answer, _ = ask(tmp_path, lambda model_id: model)

    assert answer == "I cannot."
    assert not CHANGED["edit_file"](tmp_path / "project")
    assert not CHANGED["shell"](tmp_path / "project")
    results = [message for message in model.calls[1] if isinstance(message, ToolMessage)]
    assert [result.status for result in results] == ["error", "error"]


def test_a_turn_past_the_tool_call_limit_stops_before_asking(tmp_path):
    shells = (tool_call("shell", number, command="touch marker") for number in range(agent.TOOL_CALL_LIMIT + 1))
    model = FakeChatModel(messages=iter([calling(*shells)]))
    built, root, _ = changing(tmp_path, model)

    with pytest.raises(agent.CallLimitReached):
        agent.answer(built, "Touch it.", THREAD)

    assert not CHANGED["shell"](root)


def todos_call(number: int, *todos: tuple[str, str]) -> ToolCall:
    return tool_call("write_todos", number, todos=[{"content": c, "status": s} for c, s in todos])


def writing_todos(number: int, *todos: tuple[str, str]) -> AIMessage:
    return calling(todos_call(number, *todos))


FIRST_PLAN = ["Plan:", "  [~] Edit main.py", "  [ ] Say what changed"]
SECOND_PLAN = ["Plan:", "  [x] Edit main.py", "  [~] Say what changed"]


def test_the_plan_is_shown_before_an_edit_waits_for_approval_and_again_when_an_item_is_done(tmp_path):
    replies = [
        writing_todos(0, ("Edit main.py", "in_progress"), ("Say what changed", "pending")),
        calling(EDIT),
        writing_todos(1, ("Edit main.py", "completed"), ("Say what changed", "in_progress")),
        writing_todos(2, ("Edit main.py", "completed"), ("Say what changed", "in_progress")),
        "It prints bye now.",
    ]
    built, root, notices = changing(tmp_path, FakeChatModel(messages=iter(replies)))

    [request] = start(built)

    assert request["name"] == "edit_file"
    assert notices == FIRST_PLAN

    messages = decide(built, "approve")["messages"]

    assert CHANGED["edit_file"](root)
    assert messages[-1].content == "It prints bye now."
    assert notices == [
        *FIRST_PLAN,
        "edit_file main.py",
        *SECOND_PLAN,
    ]


def test_a_plan_written_with_an_edit_in_one_turn_is_shown_before_the_approval_and_once(tmp_path):
    plan = todos_call(0, ("Edit main.py", "in_progress"), ("Say what changed", "pending"))
    replies = [
        calling(plan, EDIT),
        writing_todos(1, ("Edit main.py", "completed"), ("Say what changed", "in_progress")),
        "It prints bye now.",
    ]
    built, root, notices = changing(tmp_path, FakeChatModel(messages=iter(replies)))

    assert [request["name"] for request in start(built)] == ["edit_file"]
    assert notices == FIRST_PLAN

    decide(built, "approve")

    assert CHANGED["edit_file"](root)
    assert notices == [
        *FIRST_PLAN,
        "edit_file main.py",
        *SECOND_PLAN,
    ]


def test_parallel_lists_the_middleware_rejects_show_nothing(tmp_path):
    twice = calling(todos_call(0, ("One", "in_progress")), todos_call(1, ("Two", "in_progress")))
    model = FakeChatModel(messages=iter([twice, "Done."]))
    built, _, notices = changing(tmp_path, model)

    result = built.invoke({"messages": [HumanMessage("Plan it.")]}, THREAD)

    assert notices == []
    assert "todos" not in result
    results = [message for message in model.calls[1] if isinstance(message, ToolMessage)]
    assert [message.status for message in results] == ["error", "error"]


def test_the_plan_is_one_notice_per_line_and_marks_each_status(tmp_path):
    replies = [
        writing_todos(0, ("Done", "completed"), ("Use it", "in_progress"), ("Later", "pending")),
        writing_todos(1),
        "Done.",
    ]
    built, _, notices = changing(tmp_path, FakeChatModel(messages=iter(replies)))

    built.invoke({"messages": [HumanMessage("Plan it.")]}, THREAD)

    assert notices == ["Plan:", "  [x] Done", "  [~] Use it", "  [ ] Later", "Plan cleared."]


def test_a_list_the_tool_rejects_shows_nothing(tmp_path):
    rejected = calling(tool_call("write_todos", todos=[{"content": "Read", "status": "started"}]))
    model = FakeChatModel(messages=iter([rejected, "Done."]))
    built, _, notices = changing(tmp_path, model)

    built.invoke({"messages": [HumanMessage("Plan it.")]}, THREAD)

    assert notices == []
    [result] = [message for message in model.calls[1] if isinstance(message, ToolMessage)]
    assert result.status == "error"


@pytest.mark.parametrize("can_change", [False, True])
def test_only_an_agent_that_can_change_keeps_a_list_with_its_short_instructions(tmp_path, can_change):
    bound = []

    class ToolsSeen(FakeChatModel):
        def bind_tools(self, tools, **kwargs):
            bound.extend(tools)
            return self

    model = ToolsSeen(messages=iter(["Done."]))
    built = agent.build_agent(
        [GEMINI],
        lambda model_id: model,
        State(tmp_path / "state.json"),
        Catalog({}),
        lambda: NOW,
        [].append,
        tmp_path,
        InMemorySaver(),
        can_change=can_change,
    )

    built.invoke({"messages": [HumanMessage("Hi.")]}, THREAD)

    descriptions = {tool.name: tool.description for tool in bound}
    system = model.calls[0][0].text
    if can_change:
        assert descriptions["write_todos"] == agent.TODO_TOOL_DESCRIPTION
        assert system == f"{agent.CHANGING_PROMPT}\n\n{agent.TODO_PROMPT}"
    else:
        assert "write_todos" not in descriptions
        assert system == agent.SYSTEM_PROMPT


def test_answer_asks_for_every_turn_of_changes_and_goes_on_until_the_answer(tmp_path):
    model = FakeChatModel(messages=iter([calling(EDIT, SHELL), calling(tool_call("shell", 1, command="ls")), "Done."]))
    built, root, notices = changing(tmp_path, model)
    asked = []

    def approve(actions):
        asked.append([(action["name"], action["args"]) for action in actions])
        return [action["name"] == "edit_file" for action in actions]

    assert agent.answer(built, "Change main.py.", THREAD, approve) == "Done."
    assert asked == [
        [("edit_file", EDIT["args"]), ("shell", SHELL["args"])],
        [("shell", {"command": "ls"})],
    ]
    assert CHANGED["edit_file"](root)
    assert not CHANGED["shell"](root)
    assert notices == ["edit_file main.py"]


def test_answer_streams_the_text_of_each_model_call_in_order_with_the_approvals_and_tool_lines(tmp_path):
    model = FakeChatModel(messages=iter([AIMessage("Editing main.py now.", tool_calls=[EDIT]), "All done."]))
    _, root, _ = changing(tmp_path, model)
    events = []
    built = agent.build_agent(
        [GEMINI],
        lambda model_id: model,
        State(tmp_path / "state.json"),
        Catalog({}),
        lambda: NOW,
        lambda line: events.append(("notice", line)),
        root,
        checkpointer=InMemorySaver(),
        can_change=True,
    )

    def approve(actions):
        events.append(("approve", [action["name"] for action in actions]))
        return [True]

    reply = agent.answer(built, "Change main.py.", THREAD, approve, lambda text: events.append(("text", text)))

    assert reply == "All done."
    assert events == [
        *[("text", piece) for piece in ["Editing", " ", "main.py", " ", "now."]],
        ("approve", ["edit_file"]),
        ("notice", "edit_file main.py"),
        *[("text", piece) for piece in ["All", " ", "done."]],
    ]
    assert CHANGED["edit_file"](root)


class Unstreamed(FakeChatModel):
    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("a run without a writer must not stream")


def test_ask_does_not_stream_and_returns_the_whole_answer(tmp_path):
    reply, _ = ask(tmp_path, lambda model_id: Unstreamed(messages=iter(["The whole answer."])))

    assert reply == "The whole answer."


def sse(*events: dict) -> httpx2.Response:
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})


def delta(model: ModelId, text: str, finish_reason: str | None = None) -> dict:
    choice = {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": finish_reason}
    return {"id": "gen-1", "object": "chat.completion.chunk", "created": 1, "model": model.model, "choices": [choice]}


@pytest.mark.parametrize(
    "failed",
    [
        sse({"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day"}}),
        sse(delta(OPENROUTER, "", "error")),
        sse(
            {
                "error": {"code": "server_error", "message": "Provider disconnected unexpectedly"},
                "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
            }
        ),
    ],
    ids=["error-event", "choice-error", "server-error"],
)
def test_a_streamed_error_inside_http_200_fails_over(tmp_path, memory_keyring, serve, failed):
    memory_keyring.set_password("terllm", "gemini", "gemini-key-not-real")
    memory_keyring.set_password("terllm", "openrouter", "openrouter-key-not-real")
    server = serve(failed, sse(delta(GEMINI, "Hello "), delta(GEMINI, "there.", "stop")))
    root = tmp_path / "project"
    root.mkdir()
    state = State(tmp_path / "state.json")
    built = agent.build_agent(
        [OPENROUTER, GEMINI],
        lambda model_id: chat_model(model_id, server.client),
        state,
        Catalog({}),
        lambda: NOW,
        lambda notice: None,
        root,
    )
    pieces = []

    assert agent.answer(built, "Hi", write=pieces.append) == "Hello there."
    assert pieces == ["Hello ", "there."]
    assert state.cooldown(OPENROUTER, NOW) is not None


def test_a_streamed_answer_that_fails_after_its_first_chunk_is_not_tried_on_another_model(
    tmp_path, memory_keyring, serve
):
    memory_keyring.set_password("terllm", "gemini", "gemini-key-not-real")
    memory_keyring.set_password("terllm", "openrouter", "openrouter-key-not-real")
    error = {"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day"}}
    server = serve(sse(delta(OPENROUTER, "Hello "), error), sse(delta(GEMINI, "Another answer.", "stop")))
    root = tmp_path / "project"
    root.mkdir()
    state = State(tmp_path / "state.json")
    built = agent.build_agent(
        [OPENROUTER, GEMINI],
        lambda model_id: chat_model(model_id, server.client),
        state,
        Catalog({}),
        lambda: NOW,
        lambda notice: None,
        root,
    )
    pieces = []

    with pytest.raises(AnswerStopped, match=f"^{re.escape(str(OPENROUTER))}: rate limited until .*ask again"):
        agent.answer(built, "Hi", write=pieces.append)
    assert pieces == ["Hello "]
    assert len(server.requests) == 1
    assert state.cooldown(OPENROUTER, NOW) is not None


def test_ask_fails_over_from_a_model_that_would_have_failed_mid_stream(tmp_path):
    models = {
        GEMINI: FakeChatModel(messages=iter([Cut("Half an", rate_limited())])),
        OPENROUTER: FakeChatModel(messages=iter(["Whole answer."])),
    }

    answer, notices = ask(tmp_path, models.__getitem__)

    assert answer == "Whole answer."
    assert notices == [f"{GEMINI}: rate limited until 09:02:00 UTC. Using {OPENROUTER}."]


SURVEY = calling(tool_call("task", description="Survey  main.py\nand say what it does."))


def task_result(messages) -> str:
    [result] = [message for message in messages if isinstance(message, ToolMessage) and message.name == "task"]
    return result.content


def test_the_agent_hands_a_part_to_a_subagent_and_uses_its_answer(tmp_path):
    """One scripted model serves both agents in turn: the main one, the subagent's two calls, the main one again."""
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "main.py").write_text("print('hello')\n")
    replies = [SURVEY, calling(tool_call("read_file", path="main.py")), "It prints hello.", "main.py prints hello."]
    model = FakeChatModel(messages=iter(replies))

    answer, notices = ask(tmp_path, lambda model_id: model)

    assert answer == "main.py prints hello."
    assert notices == ["task Survey main.py and say what it does.", "read_file main.py"]
    main, sub, _, last = model.calls
    assert main[0].content == agent.SYSTEM_PROMPT
    # A subagent's instructions are the agent's without the last rule, the one about `task`.
    subagent_prompt = agent.SYSTEM_PROMPT.rsplit("\n", 1)[0]
    assert [message.content for message in sub] == [subagent_prompt, "Survey  main.py\nand say what it does."]
    assert task_result(last) == "It prints hello."


def test_a_subagent_fails_over_like_the_main_agent(tmp_path):
    """Both agents share the state and the notices sent, so the main agent skips the limited model without a repeat."""
    gemini = FakeChatModel(messages=iter([SURVEY, rate_limited()]))
    openrouter = FakeChatModel(messages=iter(["From the second model.", "Done."]))
    models = {GEMINI: gemini, OPENROUTER: openrouter}

    answer, notices = ask(tmp_path, models.__getitem__)

    assert answer == "Done."
    assert task_result(openrouter.calls[-1]) == "From the second model."
    switch = f"{GEMINI}: rate limited until 09:02:00 UTC. Using {OPENROUTER}."
    assert notices == ["task Survey main.py and say what it does.", switch]


def test_a_subagent_over_its_call_limit_returns_the_limit_message_and_the_main_run_goes_on(tmp_path):
    loops = (calling(tool_call("glob_search", turn, pattern="*")) for turn in range(agent.MODEL_CALL_LIMIT))
    model = FakeChatModel(messages=iter([SURVEY, *loops, "Done."]))

    answer, _ = ask(tmp_path, lambda model_id: model)

    assert answer == "Done."
    assert task_result(model.calls[-1]) == (
        f"Stopped: the agent used its {agent.MODEL_CALL_LIMIT} model calls for one question without an answer. "
        "Ask something narrower."
    )


def rejected() -> openai.BadRequestError:
    """A request the model refused, which leaves no cooldown behind."""
    request = httpx2.Request("POST", "https://example.invalid/chat/completions")
    response = httpx2.Response(400, json={"error": {"code": 400, "message": "bad request"}}, request=request)
    return openai.BadRequestError("rejected", response=response, body=None)


def test_a_subagent_without_a_model_returns_why_and_the_main_run_goes_on(tmp_path):
    model = FakeChatModel(messages=iter([SURVEY, rejected(), "Done."]))

    answer, _ = ask(tmp_path, lambda model_id: model, models=(GEMINI,))

    assert answer == "Done."
    assert task_result(model.calls[-1]).startswith("No model is available: gemini")


@pytest.mark.parametrize("can_change", [False, True])
def test_a_subagent_cannot_start_subagents_and_changes_only_after_an_approval_in_a_session(tmp_path, can_change):
    """Outside a session, as for `ask`, a subagent has no tools that change files; in one, it asks for each change."""
    replies = [SURVEY, calling(tool_call("task", 1, description="Again."), EDIT, SHELL), "Cannot.", "Done."]
    model = FakeChatModel(messages=iter(replies))
    built, root, _ = changing(tmp_path, model)
    if not can_change:
        built = agent.build_agent(
            [GEMINI], lambda model_id: model, State(tmp_path / "s.json"), Catalog({}), lambda: NOW, [].append, root
        )
    asked = []

    def refuse(actions):
        asked.extend((action["name"], action["description"]) for action in actions)
        return [False] * len(actions)

    assert agent.answer(built, "Survey it.", THREAD, refuse) == "Done."
    results = [message for message in model.calls[2] if isinstance(message, ToolMessage)]
    assert [result.status for result in results] == ["error", "error", "error"]
    assert not CHANGED["edit_file"](root)
    assert not CHANGED["shell"](root)
    task = "task Survey main.py and say what it does."
    assert asked == ([("edit_file", task), ("shell", task)] if can_change else [])


class ByQuestion(FakeChatModel):
    """Answers each conversation from the model for its first question, so subagents running in parallel each keep
    their own script."""

    by_question: dict[str, FakeChatModel] = Field(default_factory=dict)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        first = next(message.text for message in messages if isinstance(message, HumanMessage))
        return self.by_question[first]._generate(messages, stop, run_manager, **kwargs)


def appending(number: int, line: str) -> AIMessage:
    return calling(tool_call("shell", number, command=f"echo {line} >> log"))


def asking(tmp_path, scripts):
    """An agent that can change the folder, on a model answering each question from `scripts`, and an `approve` that
    refuses the changes of `task Part 2.` only and keeps what it was asked in `asked`."""
    model = ByQuestion(
        messages=iter([]),
        by_question={question: FakeChatModel(messages=iter(replies)) for question, replies in scripts.items()},
    )
    built, root, _ = changing(tmp_path, model)
    asked = []

    def approve(actions):
        asked.append([(action["name"], action["description"]) for action in actions])
        return [action["description"] != "task Part 2." for action in actions]

    return built, root, model, asked, approve


def test_each_change_runs_once_when_a_subagent_stops_twice_beside_a_change_of_the_main_agent(tmp_path):
    """Every resume runs `task` again; the subagent goes on from where it stopped and the main agent's change, made
    in the same turn, is not made again."""
    built, root, model, asked, approve = asking(
        tmp_path,
        {
            "Log it.": [
                calling(tool_call("task", 1, description="Part 1."), tool_call("shell", command="echo m >> log")),
                "Done.",
            ],
            "Part 1.": [appending(1, "a"), appending(2, "b"), "Logged."],
        },
    )

    assert agent.answer(built, "Log it.", THREAD, approve) == "Done."
    lines = (root / "log").read_text().splitlines()
    assert sorted(lines) == ["a", "b", "m"]
    assert lines.index("a") < lines.index("b")
    assert asked == [[("shell", "")], [("shell", "task Part 1.")], [("shell", "task Part 1.")]]
    assert task_result(model.by_question["Log it."].calls[-1]) == "Logged."


def test_parallel_subagents_each_ask_for_their_change_and_go_on(tmp_path):
    """A yes for one subagent and a no for the other reach the right ones: the decisions go by interrupt."""
    first, second = (tool_call("task", n, description=f"Part {n}.") for n in (1, 2))
    built, root, model, asked, approve = asking(
        tmp_path,
        {
            "Do both.": [calling(first, second), "Done."],
            "Part 1.": [appending(1, "one"), "One."],
            "Part 2.": [appending(1, "two"), "Two."],
        },
    )

    assert agent.answer(built, "Do both.", THREAD, approve) == "Done."
    assert sorted(asked) == [[("shell", "task Part 1.")], [("shell", "task Part 2.")]]
    assert (root / "log").read_text() == "one\n"
    [(_, status, text)] = [
        (message.name, message.status, message.text)
        for message in model.by_question["Part 2."].calls[-1]
        if isinstance(message, ToolMessage)
    ]
    assert status == "error" and text.startswith("User rejected the tool call for `shell`")
    results = [message for message in model.by_question["Do both."].calls[-1] if isinstance(message, ToolMessage)]
    assert [result.content for result in results] == ["One.", "Two."]


def test_a_streamed_answer_shows_only_the_main_agents_text(tmp_path):
    model = FakeChatModel(messages=iter([SURVEY, "The subagent's answer.", "Done."]))
    built, _, _ = changing(tmp_path, model)
    written = []

    assert agent.answer(built, "Survey it.", THREAD, write=written.append) == "Done."
    assert "".join(written) == "Done."


def test_a_provider_that_refused_its_key_in_a_subagent_stays_skipped_by_the_main_agent(tmp_path):
    gemini = FakeChatModel(messages=iter([SURVEY, unauthorized()]))
    openrouter = FakeChatModel(messages=iter(["From the second model.", "Done."]))
    models = {GEMINI: gemini, OPENROUTER: openrouter}

    answer, _ = ask(tmp_path, models.__getitem__)

    assert answer == "Done."
    assert len(gemini.calls) == 2


def test_two_task_calls_in_one_turn_both_come_back(tmp_path):
    first, second = (tool_call("task", n, description=f"Part {n}.") for n in (1, 2))
    model = FakeChatModel(messages=iter([calling(first, second), "An answer.", "An answer.", "Done."]))

    answer, notices = ask(tmp_path, lambda model_id: model)

    assert answer == "Done."
    assert sorted(notices) == ["task Part 1.", "task Part 2."]
    results = [message for message in model.calls[-1] if isinstance(message, ToolMessage)]
    assert [result.content for result in results] == ["An answer.", "An answer."]


def test_a_run_calls_task_at_most_its_limit_and_goes_on(tmp_path):
    calls = [tool_call("task", n, description=f"Part {n}.") for n in range(agent.TASK_CALL_LIMIT + 1)]
    answers = ["An answer."] * agent.TASK_CALL_LIMIT
    model = FakeChatModel(messages=iter([calling(*calls), *answers, "Done."]))

    answer, notices = ask(tmp_path, lambda model_id: model)

    assert answer == "Done."
    assert len(notices) == agent.TASK_CALL_LIMIT
    results = [message for message in model.calls[-1] if isinstance(message, ToolMessage)]
    assert [result.status for result in results].count("error") == 1


def test_an_agent_that_changes_files_needs_a_folder(tmp_path):
    with pytest.raises(ValueError):
        agent.build_agent(
            [GEMINI],
            lambda model_id: FakeChatModel(messages=iter([])),
            State(tmp_path / "state.json"),
            Catalog({}),
            lambda: NOW,
            [].append,
            None,
            InMemorySaver(),
            can_change=True,
        )
