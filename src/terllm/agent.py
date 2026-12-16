"""The agent: `create_agent` with TerLLM's instructions and `FreeTierFailover` on every model call.

The agent has no tools yet. `create_agent` needs a model of its own, but the middleware replaces it on every call; the
first model whose provider has a key serves, and finding none means no key is set at all.

`build_agent` is the one way to build it: `ask` builds one per question, the session one per session (and again when
its models change), with a checkpointer that keeps the conversation.
"""

from collections.abc import Callable, Sequence
from datetime import datetime

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.middleware import FreeTierFailover
from terllm.state import State

SYSTEM_PROMPT = """You are TerLLM, a coding assistant in the user's terminal.

Your goal is to answer the user's question, about their code or in general, correctly and concisely.

Rules:
- Say so plainly when you are unsure or do not know; never invent APIs, files or facts.
- Prefer a short, direct answer; add code only when it helps.
- Write plain text or Markdown that reads well in a terminal."""


def build_agent(
    models: Sequence[ModelId],
    chat_model: Callable[[ModelId], BaseChatModel],
    state: State,
    catalog: Catalog,
    clock: Callable[[], datetime],
    notify: Callable[[str], None],
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """The agent over `models` in priority order, with its own `FreeTierFailover` for as long as it lives.

    With a `checkpointer`, the agent keeps each thread's conversation in it. Raises `KeysError` when no provider in
    `models` has a key.
    """
    return create_agent(
        model=_first_with_key(models, chat_model),
        system_prompt=SYSTEM_PROMPT,
        middleware=[FreeTierFailover(models, chat_model, state, catalog, clock, notify)],
        checkpointer=checkpointer,
    )


def answer(agent: CompiledStateGraph, prompt: str, config: RunnableConfig | None = None) -> str:
    """Run `agent` on one prompt and return the text of its answer.

    Raises `NoModelAvailable` when no model can answer.
    """
    messages = agent.invoke({"messages": [HumanMessage(prompt)]}, config)["messages"]
    return next(message for message in reversed(messages) if isinstance(message, AIMessage)).text


def ask(
    prompt: str,
    models: Sequence[ModelId],
    chat_model: Callable[[ModelId], BaseChatModel],
    state: State,
    catalog: Catalog,
    clock: Callable[[], datetime],
    notify: Callable[[str], None],
) -> str:
    """Answer one prompt with an agent of its own, which remembers nothing afterwards.

    Raises `KeysError` when no provider in `models` has a key and `NoModelAvailable` when no model can answer.
    """
    return answer(build_agent(models, chat_model, state, catalog, clock, notify), prompt)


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
