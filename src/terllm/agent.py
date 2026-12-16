"""The agent: `create_agent` with TerLLM's instructions and `FreeTierFailover` on every model call.

The agent has no tools yet. `create_agent` needs a model of its own, but the middleware replaces it on every call; the
first model whose provider has a key serves, and finding none means no key is set at all.
"""

from collections.abc import Callable, Sequence
from datetime import datetime

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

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


def ask(
    prompt: str,
    models: Sequence[ModelId],
    chat_model: Callable[[ModelId], BaseChatModel],
    state: State,
    catalog: Catalog,
    clock: Callable[[], datetime],
    notify: Callable[[str], None],
) -> str:
    """Run the agent on one prompt and return the text of its answer.

    Raises `KeysError` when no provider in `models` has a key and `NoModelAvailable` when no model can answer.
    """
    agent = create_agent(
        model=_first_with_key(models, chat_model),
        system_prompt=SYSTEM_PROMPT,
        middleware=[FreeTierFailover(models, chat_model, state, catalog, clock, notify)],
    )
    messages = agent.invoke({"messages": [HumanMessage(prompt)]})["messages"]
    return next(message for message in reversed(messages) if isinstance(message, AIMessage)).text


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
