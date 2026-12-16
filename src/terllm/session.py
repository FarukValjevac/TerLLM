"""The interactive session: one conversation with the agent, until the user leaves with Ctrl-D or `/exit`.

The conversation is kept by LangGraph's `InMemorySaver`, on one thread per conversation. Each turn starts from the
checkpoint the last answered turn left, so a turn that does not finish (Ctrl-C, no model available, no key) leaves
nothing behind: neither its question nor a tool call without its result reaches the model
again. `/clear` starts a new thread.

The agent is built on the first turn and kept, so its `FreeTierFailover` serves the session. The checkpointer, the
thread and the providers that refused their key belong to the session, not to the agent: `/model` builds the agent
again on the next turn with the conversation intact and the refused providers still skipped.

A line starting with `/` is a command and never reaches the model. `/model` pins one model for this session (its
model list becomes that one model, so a limit on it is reported instead of switching) or, with `auto`, goes back to
the priority order with failover. Any valid `provider/model` ID can be pinned, also one not in the config.

Answers and command output are printed when they are finished; notices are printed dimmed as they come, on lines of
their own. Each answer is followed by a dimmed line naming the model that gave it, and the bottom toolbar shows the
model in use: the pinned one, or `auto` and the model that answered last. Both come from `FreeTierFailover`, which
reports the model of each call that succeeded.
"""

from collections.abc import Callable, Iterable, Sequence
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from prompt_toolkit import PromptSession, print_formatted_text
from prompt_toolkit.completion import CompleteEvent, Completer, Completion, WordCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.output import Output

from terllm import report
from terllm.agent import CallLimitReached, answer
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.middleware import NoModelAvailable
from terllm.state import ModelStatus

PROMPT = "> "
PICK_PROMPT = "Model (number, ID or auto; Enter keeps it): "
AUTO = "auto"
COMMANDS = {
    "/model": "pick a model to pin for this session; /model <id> pins it, /model auto goes back to failover",
    "/models": "the models your keys give access to",
    "/status": "each model: available or limited, until when, and requests today",
    "/clear": "start a new conversation",
    "/help": "this list",
    "/exit": "leave (Ctrl-D too)",
}


class Session:
    """One conversation over `models` in priority order.

    `build(models, notify=..., checkpointer=..., refused=..., answered=...)` builds the agent (`agent.build_agent` with
    its other arguments bound). `statuses(models)` returns the models' cooldowns and usage now; `providers(notify)`
    lists the providers' models (`report.list_providers` with its other arguments bound). Everything goes to `output`.
    """

    def __init__(
        self,
        models: Sequence[ModelId],
        build: Callable[..., CompiledStateGraph],
        output: Output,
        statuses: Callable[[list[ModelId]], list[ModelStatus]],
        providers: Callable[[Callable[[str], None]], list[dict]],
    ) -> None:
        self._priority = list(models)
        self._pinned: ModelId | None = None
        self._answered_by: ModelId | None = None
        self._build = build
        self._output = output
        self._statuses = statuses
        self._providers = providers
        self._checkpointer = InMemorySaver()
        self._refused: dict[str, str] = {}
        self._agent: CompiledStateGraph | None = None
        self._config = self._new_thread()
        self._ids = WordCompleter(lambda: [AUTO, *map(str, self._priority)], sentence=True)
        self._completer = _Completer(self._ids)

    @property
    def models(self) -> list[ModelId]:
        """The models in use: the pinned one, or the priority order."""
        return [self._pinned] if self._pinned else self._priority

    def toolbar(self) -> str:
        """The model in use, as the bottom toolbar shows it."""
        if self._pinned:
            return f"model: {self._pinned} (pinned)"
        if self._answered_by:
            return f"model: auto, {self._answered_by} answered last"
        return f"model: {AUTO}"

    def run(self, prompt: PromptSession) -> None:
        """Read questions and commands from `prompt` until Ctrl-D or `/exit`."""
        while True:
            try:
                text = prompt.prompt(PROMPT, completer=self._completer, bottom_toolbar=self.toolbar).strip()
            except KeyboardInterrupt:
                continue
            except EOFError:
                return
            if text.startswith("/"):
                if not self._command(text, prompt):
                    return
            elif text:
                self._turn(text)

    def _command(self, text: str, prompt: PromptSession) -> bool:
        """Run one slash command; False means leave."""
        name, _, argument = text.partition(" ")
        match name:
            case "/exit":
                return False
            case "/model":
                self._model(argument.strip(), prompt)
            case "/models":
                self._print(report.models_table(self._providers(self._notice)))
            case "/status":
                self._print(report.status_table(self._statuses(self._priority)))
            case "/clear":
                self._config = self._new_thread()
                self._notice("Started a new conversation.")
            case "/help":
                self._print(report.table([("COMMAND", "WHAT IT DOES"), *COMMANDS.items()]))
            case _:
                self._print(f"Unknown command {name}: /help lists the commands.")
        return True

    def _model(self, argument: str, prompt: PromptSession) -> None:
        if not argument:
            rows = report.status_rows(self._statuses(self._priority))
            numbered = [("#", *rows[0])] + [(str(number), *row) for number, row in enumerate(rows[1:], 1)]
            self._print(report.table(numbered))
            self._print(f"In use: {self._pinned} (pinned)" if self._pinned else "In use: automatic failover")
            try:
                argument = prompt.prompt(PICK_PROMPT, completer=self._ids).strip()
            except (KeyboardInterrupt, EOFError):
                return
            if not argument:
                return
        try:
            pinned = self._pick(argument)
        except ValueError as error:
            self._print(f"{error}: /model lists the models.")
            return
        if pinned != self._pinned:
            self._pinned = pinned
            self._agent = None
        if pinned:
            self._notice(f"Pinned {pinned} for this session: /model auto goes back to failover.")
        else:
            self._notice("Automatic failover over the models in priority order.")

    def _pick(self, text: str) -> ModelId | None:
        """The model `text` names by number or ID, or None for `auto`; raises `ValueError` when it names none."""
        if text == AUTO:
            return None
        if text.isdigit():
            if not 1 <= int(text) <= len(self._priority):
                raise ValueError(f"There is no model {text}")
            return self._priority[int(text) - 1]
        return ModelId.parse(text)

    def _turn(self, text: str) -> None:
        try:
            reply = self._answer(text)
        except KeyboardInterrupt:
            self._notice("Cancelled.")
        except KeysError as error:
            self._print(str(error))
        except CallLimitReached as error:
            self._notice(str(error))
        except NoModelAvailable as error:
            self._print(str(error))
            if self._pinned:
                self._notice(f"{self._pinned} is pinned, so nothing switches: /model auto goes back to failover.")
        else:
            self._print(reply)
            self._notice(f"— {self._answered_by}")

    def _answer(self, text: str) -> str:
        if self._agent is None:
            self._agent = self._build(
                self.models,
                notify=self._notice,
                checkpointer=self._checkpointer,
                refused=self._refused,
                answered=self._answered,
            )
        try:
            reply = answer(self._agent, text, self._config)
        except BaseException:
            # Before the first answer there is no checkpoint to go back to: the thread holds only this failed turn.
            if "checkpoint_id" not in self._config["configurable"]:
                self._config = self._new_thread()
            raise
        thread = {"configurable": {"thread_id": self._config["configurable"]["thread_id"]}}
        self._config = self._agent.get_state(thread).config
        return reply

    def _answered(self, model: ModelId) -> None:
        self._answered_by = model

    def _new_thread(self) -> RunnableConfig:
        return {"configurable": {"thread_id": uuid4().hex}}

    def _print(self, text: str) -> None:
        print_formatted_text(text, output=self._output)

    def _notice(self, line: str) -> None:
        print_formatted_text(FormattedText([("ansibrightblack", line)]), output=self._output)


class _Completer(Completer):
    """Completes the commands, and after `/model ` the model IDs."""

    def __init__(self, ids: WordCompleter) -> None:
        self._commands = WordCompleter(list(COMMANDS), sentence=True)
        self._ids = ids

    def get_completions(self, document: Document, complete_event: CompleteEvent) -> Iterable[Completion]:
        text = document.text_before_cursor
        if text.startswith("/model "):
            yield from self._ids.get_completions(Document(text.removeprefix("/model ").lstrip()), complete_event)
        elif " " not in text:
            yield from self._commands.get_completions(document, complete_event)
