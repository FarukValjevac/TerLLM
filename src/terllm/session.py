"""The interactive session: one conversation with the agent, until the user leaves with Ctrl-D or `/exit`.

The conversation is kept by LangGraph's `InMemorySaver`, on one thread per session. Each turn starts from the
checkpoint the last answered turn left, so a turn that does not finish (Ctrl-C, no model available, no key) leaves
nothing behind: neither its question nor, once the agent has tools, a tool call without its result reaches the model
again.

The agent is built on the first turn and kept, so its `FreeTierFailover` serves the whole session. The checkpointer
and the thread belong to the session, not to the agent: setting `models` builds the agent again on the next turn with
the conversation intact.

Answers are printed when they are finished; failover notices are printed dimmed as they come, on lines of their own.
"""

from collections.abc import Callable, Sequence
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from prompt_toolkit import PromptSession, print_formatted_text
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.output import Output

from terllm.agent import CallLimitReached, answer
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.middleware import NoModelAvailable

PROMPT = "> "
EXIT = "/exit"


class Session:
    """One conversation over `models` in priority order.

    `build(models, notify=..., checkpointer=...)` builds the agent (`agent.build_agent` with its other arguments
    bound). Answers, notices and errors go to `output`.
    """

    def __init__(self, models: Sequence[ModelId], build: Callable[..., CompiledStateGraph], output: Output) -> None:
        self._models = list(models)
        self._build = build
        self._output = output
        self._checkpointer = InMemorySaver()
        self._agent: CompiledStateGraph | None = None
        self._config = self._new_thread()

    @property
    def models(self) -> list[ModelId]:
        return self._models

    @models.setter
    def models(self, models: Sequence[ModelId]) -> None:
        self._models = list(models)
        self._agent = None

    def run(self, prompt: PromptSession) -> None:
        """Read questions from `prompt` and answer them until Ctrl-D or `/exit`."""
        while True:
            try:
                text = prompt.prompt(PROMPT).strip()
            except KeyboardInterrupt:
                continue
            except EOFError:
                return
            if text == EXIT:
                return
            if text:
                self._turn(text)

    def _turn(self, text: str) -> None:
        try:
            reply = self._answer(text)
        except KeyboardInterrupt:
            self._notice("Cancelled.")
        except (KeysError, NoModelAvailable) as error:
            self._print(str(error))
        except CallLimitReached as error:
            self._notice(str(error))
        else:
            self._print(reply)

    def _answer(self, text: str) -> str:
        if self._agent is None:
            self._agent = self._build(self._models, notify=self._notice, checkpointer=self._checkpointer)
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

    def _new_thread(self) -> RunnableConfig:
        return {"configurable": {"thread_id": uuid4().hex}}

    def _print(self, text: str) -> None:
        print_formatted_text(text, output=self._output)

    def _notice(self, line: str) -> None:
        print_formatted_text(FormattedText([("ansibrightblack", line)]), output=self._output)
