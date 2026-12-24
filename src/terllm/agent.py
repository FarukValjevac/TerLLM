"""The agent: `create_agent` with TerLLM's instructions, the folder tools, call limits and `FreeTierFailover`.

With `can_change`, the agent also gets the tools that change things (`tools.change_tools`: edits and shell commands)
and other instructions, and `HumanInTheLoopMiddleware` pauses the run before any of them runs. It needs a
checkpointer: the run stops with an interrupt, one per model turn, listing the calls to approve, and goes on with
`Command(resume={"decisions": [...]})` on the same thread, one `approve` or `reject` per call in order. A rejected
call is not run; the agent gets the rejection as the tool's result and can try another way. `answer` runs that loop
with an `approve` callback, which the session gives. Such an agent also keeps its plan as a to-do list
(`TodoListMiddleware`), shown before the changes it leads to. Without `can_change`, as for `ask`, which cannot
ask, the agent only reads and keeps no list.

With a folder, the agent also gets `task`, which answers one description with a subagent: an agent of its own from
`build_agent`, on the same models, state and call limits, with the folder tools and no `task`, so it cannot start
subagents. It starts with a fresh context, and only its answer comes back as the tool's result; a call limit or no
model left comes back as that message instead, so the main run goes on. A subagent of an agent built with
`can_change` can change things too, behind its own `HumanInTheLoopMiddleware`: it keeps its run in the main agent's
checkpointer, under the tool call's namespace, so its interrupt stops the main run as a LangGraph subgraph's does and
the main run's resume goes on in it; each change it asks for is described as `task` and its description. Any other
subagent only reads and keeps no checkpoints. A subagent's failover notices and tool lines go to the same `notify`,
each notice sent once for both agents, and its text is not streamed. A run calls `task` at most `TASK_CALL_LIMIT`
times (`ToolCallLimitMiddleware` for `task`, which answers further calls with an error and lets the run go on), so
one question costs at most its own model call limit and `MODEL_CALL_LIMIT` per subagent.

`create_agent` needs a model of its own, but the failover replaces it on every call; the first model whose provider
has a key serves, and finding none means no key is set at all.

The middleware, outermost first:

- `HumanInTheLoopMiddleware`, with `can_change` only. Listed first so that its check after a model call comes last:
  a turn past the tool call limit stops before the user is asked.
- `ModelCallLimitMiddleware` stops a run after `model_call_limit` model calls: `MODEL_CALL_LIMIT` for `ask` and
  subagents, `SESSION_MODEL_CALL_LIMIT` for the session. It counts the agent's steps, not the requests: the
  failover's attempts at other models within one step are one call.
- `ToolCallLimitMiddleware` stops a run when its tool calls would pass `TOOL_CALL_LIMIT` (parallel calls count one
  each), before any of them runs.
- `PlanLines`, with `can_change` only, sends the to-do list to `notify` whenever a model turn changes it. Its check
  after a model call comes after `TodoListMiddleware`'s, which rejects parallel `write_todos` calls, and before
  `HumanInTheLoopMiddleware` asks: the user sees the plan before approving a change written in the same turn.
- `TodoListMiddleware`, with `can_change` only, gives the agent `write_todos` and adds `TODO_PROMPT` to the system
  prompt, outside the failover, so the failover sizes the request with it. `TODO_PROMPT` and `TODO_TOOL_DESCRIPTION`
  replace the middleware's own texts, which would add about 1.5k tokens to every call on a free tier. The list is
  kept in the state (`todos`), in a session across turns.
- `SystemAsString`, with `can_change` only, comes right after it and sends the system message as one string again, so
  no provider depends on array support for the system role.
- `SessionSummarization`, with a checkpointer and known context limits only, compacts completed turns before the
  next question reaches the failover. Its summary uses that same failover without tools.
- `LastCall` gives the last allowed model call no tools and asks it to answer from what it has read, so a run at
  the model call limit ends with that answer; the limit's middleware stays as the hard stop.
- `FreeTierFailover` wraps every model call.
- `ToolCallLines` sends one line per tool call but `write_todos` to `notify`, the same `notify` as the failover's
  notices and the plan, so all arrive in the order they happen.

Both limits count per run, that is per question, and raise at the limit (`exit_behavior="error"`); `answer` turns
that into `CallLimitReached`, whose message says which limit was reached (for model calls, only when the last call
asked for tools anyway). A run stopped there leaves nothing to keep: the session goes back to the turn before, as for
any turn that did not finish.

`build_agent` is the one way to build it: `ask` builds one per question, the session one per session (and again when
its models change), with a checkpointer that keeps the conversation, and `terllm serve` one per request without a
`root`: no tools and no instructions of its own, the conversation and its system messages are the client's.
"""

from collections.abc import Callable, Collection, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    TodoListMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.middleware.human_in_the_loop import ActionRequest, InterruptOnConfig
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.agents.middleware.types import AgentState
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolCall
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, StreamMode

from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.middleware import (
    FreeTierFailover,
    LastCall,
    NoModelAvailable,
    PlanLines,
    SessionSummarization,
    SystemAsString,
    ToolCallLines,
)
from terllm.state import State
from terllm.tools import change_tools, folder_tools

MODEL_CALL_LIMIT = 15
SESSION_MODEL_CALL_LIMIT = 30
TOOL_CALL_LIMIT = 30
TASK_CALL_LIMIT = 3

_PROMPT = """You are TerLLM, a coding assistant in the user's terminal. You were started in the folder of the \
user's project, and your tools {tools}.

Your goal is to {goal} correctly and concisely. Questions in general are welcome too.

Rules:
- Read the files before you claim anything about them; never guess what a file says.
- Name files by their path in the folder.
- Read only what the question needs: every step costs a request on a free tier.
- {changes}
- Say so plainly when you are unsure or could not find something; never invent APIs, files or facts.
- Prefer a short, direct answer; quote code only when it helps.
- Write plain text or Markdown that reads well in a terminal.{delegate}"""


def _helper(can_change: bool) -> str:
    """What a subagent does, as the prompt and `task` tell the agent that starts it."""
    if can_change:
        return "reads and searches the folder, edits files and runs commands there after the user approves each change"
    return "reads and searches the folder"


def _prompt(can_change: bool, delegate: bool) -> str:
    """The instructions of an agent that changes files or only reads, and that can start subagents or is one."""
    delegation = (
        "\n- Hand a part of the work that needs a lot of reading or many steps, such as surveying a module, to "
        f"`task`: it works in a fresh context, {_helper(can_change)}, and gives back only its answer, which keeps "
        "yours small."
    )
    if not can_change:
        return _PROMPT.format(
            tools="read and search the files in it",
            goal="answer the user's question about the code in this folder",
            changes="You can read and search, but not change files or run commands.",
            delegate=delegation if delegate else "",
        )
    return _PROMPT.format(
        tools="read, search and edit the files in it and run shell commands there",
        goal="do what the user asks with the code in this folder, or answer their question about it,",
        changes=(
            "Change only what the task needs, and read a file before you edit it. The user approves every edit and "
            "command before it runs; when they refuse one, do not repeat it: try another way or ask what they want."
        ),
        delegate=delegation if delegate else "",
    )


SYSTEM_PROMPT = _prompt(can_change=False, delegate=True)
CHANGING_PROMPT = _prompt(can_change=True, delegate=True)

TODO_PROMPT = """## To-do list

Your goal with `write_todos` is to show the user your plan for work of several steps and how far along it is.

Rules:
- Keep a list only for work of several steps; answer a simple question directly.
- Write the list before the work starts, and update it as each item finishes.
- Keep at most one item in progress.
- Call `write_todos` at most once per turn.
- Give the answer itself in a message after the last update; a finished list is not an answer."""

TODO_TOOL_DESCRIPTION = (
    "Replace your to-do list for work of several steps. Each item has its content and a status: pending, "
    "in_progress or completed."
)


class CallLimitReached(Exception):
    """The agent stopped at a call limit before it answered; the message says which one."""


def build_agent(
    models: Sequence[ModelId],
    chat_model: Callable[[ModelId], BaseChatModel],
    state: State,
    catalog: Catalog,
    clock: Callable[[], datetime],
    notify: Callable[[str], None],
    root: Path | None,
    checkpointer: BaseCheckpointSaver | None = None,
    refused: dict[str, str] | None = None,
    answered: Callable[[ModelId], None] | None = None,
    can_change: bool = False,
    delegate: bool = True,
    noticed: set[str] | None = None,
    paid: Collection[ModelId] = (),
    model_call_limit: int = MODEL_CALL_LIMIT,
) -> CompiledStateGraph:
    """The agent over `models` in priority order, working in the folder `root`, with its own `FreeTierFailover` for
    as long as it lives.

    With a `checkpointer`, the agent keeps each thread's conversation in it; `refused` is passed to
    `FreeTierFailover`, so the providers that refused their key stay skipped, and so is `answered`, which receives the
    model of each model call that succeeded, and `paid`, the models that cost money. With `can_change`, it can also
    edit files and run commands, each after an approval, which needs the `checkpointer`, and keeps a to-do list.
    Raises `KeysError` when no provider in `models` has a key. Without `root`, it has no tools and no system prompt,
    and cannot take `can_change`. With `root` and `delegate`, it also gets `task`, whose subagents are built here
    without `delegate`, with the same `can_change` and `paid`, and share `refused` and the notices already sent
    (`noticed`), with `MODEL_CALL_LIMIT` model calls each; the agent itself gets `model_call_limit`.
    """
    refused = {} if refused is None else refused
    noticed = set() if noticed is None else noticed
    tools = folder_tools(root) if root is not None else []
    delegation = []
    if root is not None and delegate:
        tools.append(
            _task(
                lambda: build_agent(
                    models,
                    chat_model,
                    state,
                    catalog,
                    clock,
                    notify,
                    root,
                    refused=refused,
                    can_change=can_change,
                    delegate=False,
                    noticed=noticed,
                    paid=paid,
                ),
                can_change,
            )
        )
        delegation = [ToolCallLimitMiddleware(tool_name="task", run_limit=TASK_CALL_LIMIT, exit_behavior="continue")]
    approval, planning = [], []
    first_model = _first_with_key(models, chat_model)
    failover = FreeTierFailover(models, chat_model, state, catalog, clock, notify, refused, answered, noticed, paid)
    summarization = []
    middleware_tools = []
    system_prompt = _prompt(can_change, delegate)
    if can_change:
        if root is None:
            raise ValueError("An agent that changes files needs the folder it works in.")
        changes = change_tools(root)
        tools += changes
        approval = [
            HumanInTheLoopMiddleware(
                {
                    tool.name: InterruptOnConfig(
                        allowed_decisions=["approve", "reject"], description="" if delegate else _subagent_task
                    )
                    for tool in changes
                }
            )
        ]
        todo = TodoListMiddleware(system_prompt=TODO_PROMPT, tool_description=TODO_TOOL_DESCRIPTION)
        middleware_tools = todo.tools
        planning = [
            PlanLines(notify),
            todo,
            SystemAsString(),
        ]
    if checkpointer is not None:
        contexts = [
            info.context
            for model in models
            if (info := catalog.lookup(model)) is not None and info.context and info.tool_call is not False
        ]
        if contexts:
            overhead = count_tokens_approximately(
                [SystemMessage(system_prompt + (TODO_PROMPT if can_change else ""))],
                tools=[*tools, *middleware_tools],
            )
            # Leave a fifth of the context for estimation error and the answer.
            budget = min(contexts) * 4 // 5 - overhead
            if budget > 0:
                summarization = [SessionSummarization(first_model, budget, failover, notify)]
    middleware = [
        *approval,
        ModelCallLimitMiddleware(run_limit=model_call_limit, exit_behavior="error"),
        ToolCallLimitMiddleware(run_limit=TOOL_CALL_LIMIT, exit_behavior="error"),
        *delegation,
        *planning,
        *summarization,
        LastCall(model_call_limit),
        failover,
        ToolCallLines(notify),
    ]
    return create_agent(
        model=first_model,
        tools=tools,
        system_prompt=system_prompt if root is not None else None,
        middleware=middleware,
        # A read-only subagent keeps nothing. One that changes files keeps its run in the main agent's checkpointer
        # (`None`), so that it can stop for an approval and go on.
        checkpointer=checkpointer if delegate or can_change else False,
    )


def answer(
    agent: CompiledStateGraph,
    prompt: str | Sequence[BaseMessage],
    config: RunnableConfig | None = None,
    approve: Callable[[list[ActionRequest]], list[bool]] | None = None,
    write: Callable[[str], None] | None = None,
) -> str:
    """Run `agent` on one prompt, or on a whole conversation given as messages, and return the text of its answer.

    With `write`, the run streams (LangGraph's `messages` stream mode): `write` gets the text of the agent's own model
    calls as it arrives, the text of a turn that goes on to call tools too; not the summaries of older turns, which
    run in another node. An agent built with `can_change` stops before every change: `approve` gets the calls of that
    model turn, in order, and returns a yes or no for each, once per subagent that stops too, and the run goes on
    until it answers. Raises `NoModelAvailable` when no model can answer, `AnswerStopped` when a model fails after its
    text was written and `CallLimitReached` when the agent stops at a call limit.
    """
    request: dict | Command = {"messages": [HumanMessage(prompt)] if isinstance(prompt, str) else list(prompt)}
    run: RunnableConfig | None = config
    modes: list[StreamMode] = ["values", "messages"] if write else ["values"]
    messages = []
    try:
        while True:
            # Subagents that stop in parallel come one per part.
            stops = {}
            for part in agent.stream(request, run, stream_mode=modes, version="v2"):
                if part["type"] == "values":
                    messages = part["data"]["messages"]
                    stops.update((stop.id, stop) for stop in part["interrupts"])
                elif write and part["type"] == "messages":
                    chunk, metadata = part["data"]
                    if metadata.get("langgraph_node") == "model" and isinstance(chunk, AIMessage) and chunk.text:
                        write(chunk.text)
            if not stops:
                break
            assert approve and config  # only an agent with a checkpointer stops, and its caller gave both
            request = Command(
                resume={
                    stop.id: {
                        "decisions": [
                            {"type": "approve" if yes else "reject"} for yes in approve(stop.value["action_requests"])
                        ]
                    }
                    for stop in stops.values()
                }
            )
            # The run stopped on the thread's newest checkpoint, not on the one `config` may name.
            run = {**config, "configurable": {"thread_id": config.get("configurable", {})["thread_id"]}}
    except ModelCallLimitExceededError as error:
        raise CallLimitReached(
            f"Stopped: the agent used its {error.run_limit} model calls for one question without an answer. "
            "Ask something narrower."
        ) from None
    except ToolCallLimitExceededError as error:
        raise CallLimitReached(
            f"Stopped: the agent reached its limit of {error.run_limit} tool calls for one question. "
            "Ask something narrower."
        ) from None
    return next(message for message in reversed(messages) if isinstance(message, AIMessage)).text


def ask(
    prompt: str,
    models: Sequence[ModelId],
    chat_model: Callable[[ModelId], BaseChatModel],
    state: State,
    catalog: Catalog,
    clock: Callable[[], datetime],
    notify: Callable[[str], None],
    root: Path,
    paid: Collection[ModelId] = (),
) -> str:
    """Answer one prompt about the folder `root` with an agent of its own, which remembers nothing afterwards.

    Raises `KeysError` when no provider in `models` has a key, `NoModelAvailable` when no model can answer and
    `CallLimitReached` when the agent stops at a call limit.
    """
    return answer(build_agent(models, chat_model, state, catalog, clock, notify, root, paid=paid), prompt)


def _task(subagent: Callable[[], CompiledStateGraph], can_change: bool) -> BaseTool:
    """`task`, which answers one description with a fresh agent from `subagent`, one that changes files with
    `can_change` and one that only reads otherwise."""

    @tool(
        description=(
            f"Hand one part of the work to a helper in a fresh context: it {_helper(can_change)}, then returns only "
            "its answer. Describe the part fully: the helper sees nothing of this conversation."
        )
    )
    def task(description: str) -> str:
        try:
            return answer(subagent(), description)
        except (CallLimitReached, NoModelAvailable) as error:
            return str(error)

    return task


def _subagent_task(tool_call: ToolCall, state: AgentState[Any], runtime: Runtime[Any]) -> str:
    """`task` and its description, a subagent's first message, which heads each change it asks for."""
    return " ".join(f"task {state['messages'][0].text}".split())


def _first_with_key(models: Sequence[ModelId], chat_model: Callable[[ModelId], BaseChatModel]) -> BaseChatModel:
    missing: dict[str, str] = {}
    for model in models:
        if model.provider in missing:
            continue
        try:
            return chat_model(model)
        except KeysError as error:
            missing[model.provider] = str(error)
    raise KeysError(" ".join(missing.values()))
