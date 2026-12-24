"""The interactive session: one conversation with the agent, until the user leaves with Ctrl-D or `/exit`.

The conversation is kept by LangGraph's `SqliteSaver` in one SQLite file in TerLLM's data folder, readable by the user
only, on one thread per conversation, every key in it redacted before it is written. Each turn starts from the
checkpoint the last answered turn left, so a turn that does not finish (Ctrl-C, no model available, no key) leaves
nothing behind: neither its question nor a tool call without its result reaches the model again. The same file
remembers each folder's last thread and the checkpoint its last answered turn left, so starting the session again in a
folder continues that conversation. `/clear` starts a new thread, which becomes the folder's last. A thread that is
no folder's last is deleted when a session starts 30 days after its last checkpoint.

The agent is built on the first turn and kept, so its `FreeTierFailover` serves the session. The checkpointer, the
thread and the providers that refused their key belong to the session, not to the agent: `/model` builds the agent
again on the next turn with the conversation intact and the refused providers still skipped.

A line starting with `/` is a command and never reaches the model. `/model` pins one model for this session (its
model list becomes that one model, so a limit on it is reported instead of switching) or, with `auto`, goes back to
the priority order with failover. Any valid `provider/model` ID can be pinned, also one not in the config.

The agent can edit files and run commands in the folder `root`, each only after a yes: before a change, the session
shows it and asks. A command is shown in full with the folder it runs in; an edit as its path and a diff of at most
`MAX_SHOWN` lines of `MAX_SHOWN_CHARS` characters, every cut marked and counted in the question, where `a` shows the
whole diff. Everything shown is redacted and its control characters escaped, so it cannot fake lines on the
terminal. A change a subagent asks for is headed by its task, cut to `MAX_SHOWN_CHARS`. Only `y` or `yes` approves;
anything else, Enter, Ctrl-C or Ctrl-D refuses that one change, the agent hears so and the turn goes on: Ctrl-C
while the agent works, also in a subagent, cancels it. A cancelled turn is rolled back like any other, but the
changes already made to files stay.

Answers are printed as they arrive, word by word, redacted and escaped (`keys.shown`); a model turn that goes on to
call tools shows its text too. Command output is printed when it is finished. Notices are printed dimmed as they
come, on lines of their own, redacted and escaped as the changes are; errors are printed so too, line by line. Each
answer is followed by a dimmed line naming the model that gave it, and the bottom toolbar shows the model in use: the
pinned one, or `auto` and the model that answered last. Both come from `FreeTierFailover`, which reports the model of
each call that succeeded.
"""

import os
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta
from difflib import unified_diff
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import ormsgpack
import platformdirs
from langchain.agents.middleware.human_in_the_loop import ActionRequest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata, CheckpointTuple
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import EXT_DELTA_SNAPSHOT, EXT_NUMPY_ARRAY, JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph
from prompt_toolkit import PromptSession, print_formatted_text
from prompt_toolkit.completion import CompleteEvent, Completer, Completion, WordCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.output import Output

from terllm import report
from terllm.agent import SESSION_MODEL_CALL_LIMIT, CallLimitReached, answer
from terllm.config import ModelId
from terllm.keys import KeysError, known_keys, redact, shown
from terllm.middleware import AnswerStopped, NoModelAvailable
from terllm.state import ModelStatus

PROMPT = "> "
PICK_PROMPT = "Model (number, ID or auto; Enter keeps it): "
AUTO = "auto"
QUESTIONS = {"edit_file": "Apply?", "shell": "Run?"}
MAX_SHOWN = 20
MAX_SHOWN_CHARS = 200
KEEP = timedelta(days=30)
COMMANDS = {
    "/model": "pick a model to pin for this session; /model <id> pins it, /model auto goes back to failover",
    "/models": "the models your keys give access to",
    "/status": "each model: available or limited, until when, and requests today",
    "/clear": "start a new conversation",
    "/help": "this list",
    "/exit": "leave (Ctrl-D too)",
}


def database_path() -> Path:
    return platformdirs.user_data_path("terllm") / "sessions.sqlite"


class Checkpointer(SqliteSaver):
    """A `SqliteSaver` that writes every key redacted and reads back what this process wrote unredacted, so an approved
    call runs with the arguments that were shown. A restart resumes a last answered turn only, never a pending call,
    so the redacted file is all it needs, and a subagent's run, which matters only while it waits for an approval, is
    kept in memory only. The keys redacted are the ones `look_up_keys` last found."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._redacting = _Redacting()
        super().__init__(connection, serde=self._redacting)
        # shortcut: keeps every checkpoint of the process; keep only each thread's latest if long sessions grow large.
        self._memory = InMemorySaver()
        self.look_up_keys()

    def look_up_keys(self) -> None:
        self._redacting.known = known_keys()

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        stored = self._memory.put(config, checkpoint, metadata, new_versions)
        return stored if _subagent(config) else super().put(config, checkpoint, metadata, new_versions)

    def put_writes(
        self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str, task_path: str = ""
    ) -> None:
        self._memory.put_writes(config, writes, task_id, task_path)
        if not _subagent(config):
            super().put_writes(config, writes, task_id, task_path)

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self._memory.get_tuple(config) or super().get_tuple(config)


def _subagent(config: RunnableConfig) -> bool:
    """Whether `config` is a subagent's run (the main agent's namespace is empty), which only waits for an approval."""
    return bool(config.get("configurable", {}).get("checkpoint_ns"))


class _Redacting(JsonPlusSerializer):
    """LangGraph's serializer, with `keys.redact` run over every string value it stores."""

    known: set[str]

    def dumps_typed(self, obj: object) -> tuple[str, bytes]:
        kind, data = super().dumps_typed(obj)
        # shortcut: bytes values are stored as they are; nothing TerLLM keeps in the conversation is bytes.
        return kind, _redacted(data, self.known) if kind == "msgpack" else data


def _redacted(data: bytes, known: set[str]) -> bytes:
    """The msgpack `data` with every string value redacted. Objects are extensions holding msgpack of their own; the
    module, class and method names in them, and the map keys, stay as they are, so the conversation still loads."""

    def walk(value: Any) -> Any:
        if isinstance(value, str):
            return redact(value, known)
        if isinstance(value, list):
            return [walk(item) for item in value]
        if isinstance(value, dict):
            return {key: walk(item) for key, item in value.items()}
        return value

    def extension(code: int, inner: bytes) -> ormsgpack.Ext:
        value = ormsgpack.unpackb(inner, ext_hook=extension, option=ormsgpack.OPT_NON_STR_KEYS)
        if code == EXT_DELTA_SNAPSHOT:
            value = walk(value)
        elif code < EXT_NUMPY_ARRAY:  # (module, name, value[, method])
            value[2] = walk(value[2])
        return ormsgpack.Ext(code, ormsgpack.packb(value, option=ormsgpack.OPT_NON_STR_KEYS))

    unpacked = ormsgpack.unpackb(data, ext_hook=extension, option=ormsgpack.OPT_NON_STR_KEYS)
    return ormsgpack.packb(walk(unpacked), option=ormsgpack.OPT_NON_STR_KEYS)


def open_checkpointer(path: Path, now: datetime) -> Checkpointer:
    """The checkpointer on the SQLite file `path`, created readable by the user only (0600, its folder 0700) before
    SQLite opens it, with the conversations pruned (`_prune`). The caller closes its `conn`."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
    # The agent may checkpoint from a worker thread; `SqliteSaver` serialises its use of the connection with a lock.
    connection = sqlite3.connect(path, check_same_thread=False)
    with connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS last_thread"
            " (folder TEXT PRIMARY KEY, thread_id TEXT NOT NULL, checkpoint_id TEXT)"
        )
    checkpointer = Checkpointer(connection)
    _prune(checkpointer, now)
    return checkpointer


def _prune(checkpointer: Checkpointer, now: datetime) -> None:
    """Delete the threads that are no folder's last and whose newest checkpoint is older than `KEEP`, then vacuum the
    file so their text does not stay on disk."""
    with checkpointer.cursor(transaction=False) as cursor:
        threads = [
            row[0]
            for row in cursor.execute(
                "SELECT DISTINCT thread_id FROM checkpoints WHERE thread_id NOT IN (SELECT thread_id FROM last_thread)"
            )
        ]
    old = [
        thread
        for thread in threads
        if (latest := checkpointer.get_tuple({"configurable": {"thread_id": thread}})) is not None
        and datetime.fromisoformat(latest.checkpoint["ts"]) < now - KEEP
    ]
    if not old:
        return
    for thread in old:
        checkpointer.delete_thread(thread)
    checkpointer.conn.execute("VACUUM")
    checkpointer.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


class Session:
    """One conversation over `models` in priority order.

    `build(models, notify=..., checkpointer=..., refused=..., answered=..., can_change=..., model_call_limit=...)`
    builds the agent (`agent.build_agent` with its other arguments bound). `statuses(models)` returns the models'
    cooldowns and usage now; `providers(notify)` lists the providers' models (`report.list_providers` with its other
    arguments bound). `root` is the folder the agent works in; the session resumes its last conversation from
    `checkpointer`. Everything goes to `output`.
    """

    def __init__(
        self,
        models: Sequence[ModelId],
        build: Callable[..., CompiledStateGraph],
        output: Output,
        statuses: Callable[[list[ModelId]], list[ModelStatus]],
        providers: Callable[[Callable[[str], None]], list[dict]],
        root: Path,
        checkpointer: Checkpointer,
    ) -> None:
        self._priority = list(models)
        self._pinned: ModelId | None = None
        self._answered_by: ModelId | None = None
        self._build = build
        self._output = output
        self._statuses = statuses
        self._providers = providers
        self._root = root
        self._checkpointer = checkpointer
        self._refused: dict[str, str] = {}
        self._agent: CompiledStateGraph | None = None
        self._line = ""
        self._sent = 0
        self._known: set[str] | None = None
        self._config = self._last_thread()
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
                self._turn(text, prompt)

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
                self._use(self._new_thread())
                self._notice("Started a new conversation.")
            case "/help":
                self._print(report.table([("COMMAND", "WHAT IT DOES"), *COMMANDS.items()]))
            case _:
                self._print(shown(f"Unknown command {name}: /help lists the commands."))
        return True

    def _model(self, argument: str, prompt: PromptSession) -> None:
        if not argument:
            rows = report.status_rows(self._statuses(self._priority))
            numbered = [("#", *rows[0])] + [(str(number), *row) for number, row in enumerate(rows[1:], 1)]
            self._print(report.table(numbered))
            self._print(shown(f"In use: {self._pinned} (pinned)") if self._pinned else "In use: automatic failover")
            try:
                argument = prompt.prompt(PICK_PROMPT, completer=self._ids).strip()
            except (KeyboardInterrupt, EOFError):
                return
            if not argument:
                return
        try:
            pinned = self._pick(argument)
        except ValueError as error:
            self._error(f"{error}: /model lists the models.")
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

    def _turn(self, text: str, prompt: PromptSession) -> None:
        try:
            self._answer(text, prompt)
        except KeyboardInterrupt:
            self._notice("Cancelled.")
        except KeysError as error:
            self._error(str(error))
        except (CallLimitReached, AnswerStopped) as error:
            self._notice(str(error))
        except NoModelAvailable as error:
            self._error(str(error))
            if self._pinned:
                self._notice(f"{self._pinned} is pinned, so nothing switches: /model auto goes back to failover.")
        else:
            self._notice(f"— {self._answered_by}")

    def _answer(self, text: str, prompt: PromptSession) -> None:
        if self._agent is None:
            self._agent = self._build(
                self.models,
                notify=self._notice,
                checkpointer=self._checkpointer,
                refused=self._refused,
                answered=self._answered,
                can_change=True,
                model_call_limit=SESSION_MODEL_CALL_LIMIT,
            )
        self._known = None  # an answer that ended with a line break leaves the last lookup cached
        self._checkpointer.look_up_keys()
        try:
            answer(self._agent, text, self._config, partial(self._approve, prompt), self._stream)
        except BaseException:
            # Before the first answer there is no checkpoint to go back to: the thread holds only this failed turn.
            if "checkpoint_id" not in self._config.get("configurable", {}):
                self._use(self._new_thread())
            raise
        thread: RunnableConfig = {"configurable": {"thread_id": self._config.get("configurable", {})["thread_id"]}}
        self._use(self._agent.get_state(thread).config)

    def _approve(self, prompt: PromptSession, actions: list[ActionRequest]) -> list[bool]:
        """Show each change and ask for it in turn; only `y` or `yes` approves."""
        decisions = []
        for action in actions:
            # The model's arguments are not checked before the tool runs: any may be missing or of another type.
            name, args = action["name"], {key: str(value) for key, value in action["args"].items()}
            hidden, full = "", []
            task = ""
            if description := shown(action.get("description", "")):
                task = (
                    f"{description[:MAX_SHOWN_CHARS]}…: " if len(description) > MAX_SHOWN_CHARS else f"{description}: "
                )
            if name == "edit_file":
                self._print(f"{task}Edit {shown(args.get('path', ''))}:")
                old, new = _lines(args.get("old", "")), _lines(args.get("new", ""))
                diff = [
                    f"  {shown(line)}" for line in list(unified_diff(old, new, lineterm=""))[2:] if line[:2] != "@@"
                ]
                hidden = self._show_cut(diff)
                full = diff if hidden else []
            else:
                self._print(f"{task}Run in {shown(str(self._root))}:")
                for line in _lines(args.get("command", "")):
                    self._print(f"  {shown(line)}")
            if hidden:
                reply = self._ask(prompt, f"{QUESTIONS[name]} ({hidden}; a shows all) [y/N/a] ")
            else:
                reply = self._ask(prompt, f"{QUESTIONS[name]} [y/N] ")
            if full and reply in ("a", "all"):
                for line in full:
                    self._print(line)
                reply = self._ask(prompt, f"{QUESTIONS[name]} [y/N] ")
            decisions.append(reply in ("y", "yes"))
        return decisions

    def _show_cut(self, lines: list[str]) -> str:
        """Print at most `MAX_SHOWN` of `lines`, each cut after `MAX_SHOWN_CHARS` characters and marked `…`; returns
        what was left out, or an empty text when nothing was."""
        cut = 0
        for line in lines[:MAX_SHOWN]:
            if len(line) > MAX_SHOWN_CHARS:
                cut += 1
                line = f"{line[:MAX_SHOWN_CHARS]}…"
            self._print(line)
        more = len(lines) - MAX_SHOWN
        if more > 0:
            self._print(f"  ... {more} more lines")
        hidden = [f"{more} more lines" if more > 0 else "", f"{cut} cut short" if cut else ""]
        return ", ".join(part for part in hidden if part)

    def _ask(self, prompt: PromptSession, question: str) -> str:
        """The reply to `question`, lowercased; Ctrl-C and Ctrl-D reply nothing."""
        try:
            return prompt.prompt(question).strip().lower()
        except (KeyboardInterrupt, EOFError):
            return ""

    def _answered(self, model: ModelId) -> None:
        self._answered_by = model

    def _new_thread(self) -> RunnableConfig:
        return {"configurable": {"thread_id": uuid4().hex}}

    def _last_thread(self) -> RunnableConfig:
        """The folder's last conversation at its last answered turn, or a new one when it has none."""
        row = self._checkpointer.conn.execute(
            "SELECT thread_id, checkpoint_id FROM last_thread WHERE folder = ?", (str(self._root.resolve()),)
        ).fetchone()
        # Without an answered turn the thread holds nothing to go on from, at most a turn that did not finish.
        if row is None or row[1] is None:
            return self._new_thread()
        return {"configurable": {"thread_id": row[0], "checkpoint_id": row[1]}}

    def _use(self, config: RunnableConfig) -> None:
        """Go on from `config` and make it the folder's last conversation."""
        self._config = config
        configurable = config.get("configurable", {})
        with self._checkpointer.lock, self._checkpointer.conn as connection:
            connection.execute(
                "INSERT OR REPLACE INTO last_thread VALUES (?, ?, ?)",
                (str(self._root.resolve()), configurable["thread_id"], configurable.get("checkpoint_id")),
            )

    def _stream(self, text: str) -> None:
        """Print a piece of the answer as it arrives: whole words only, so `shown` sees every key in one piece. The
        keys are looked up once per line, not per piece."""
        *ended, self._line = (self._line + text).split("\n")
        for line in ended:
            self._write(shown(line, self._keys()), end="\n")
        words = self._line[: max(self._line.rfind(" "), self._line.rfind("\t")) + 1]
        if words:
            self._write(shown(words, self._keys()))

    def _write(self, line: str, end: str = "") -> None:
        """Print what is new in `line`, the current answer line as shown so far; `end` ends that line."""
        print_formatted_text(line[self._sent :], end=end, output=self._output, flush=True)
        self._sent = 0 if end else len(line)
        if end:
            self._known = None

    def _keys(self) -> set[str]:
        """The known keys for the answer line being streamed, looked up when it starts: a key stored while a line
        streams is redacted from the next line on."""
        if self._known is None:
            self._known = known_keys()
        return self._known

    def _end_answer_line(self) -> None:
        """End the answer line being streamed, if any, so the next output starts a line of its own."""
        if self._line or self._sent:
            line, self._line = self._line, ""
            self._write(shown(line, self._keys()), end="\n")

    def _print(self, text: str) -> None:
        self._end_answer_line()
        print_formatted_text(text, output=self._output)

    def _error(self, text: str) -> None:
        """Print an error, each of its lines through `shown`."""
        for line in text.split("\n"):
            self._print(shown(line))

    def _notice(self, line: str) -> None:
        self._end_answer_line()
        print_formatted_text(FormattedText([("ansibrightblack", shown(line))]), output=self._output)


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


def _lines(text: str) -> list[str]:
    """The lines of `text`, split at newlines only, so a carriage return stays in its line to be shown escaped."""
    return text.removesuffix("\n").split("\n") if text else []
