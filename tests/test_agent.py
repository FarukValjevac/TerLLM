import re
from datetime import UTC, datetime
from itertools import chain
from typing import Any

import httpx2
import openai
import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, SystemMessage
from pydantic import Field

from terllm import agent
from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.middleware import NoModelAvailable
from terllm.state import State

NOW = datetime(2026, 12, 16, 9, tzinfo=UTC)
GEMINI = ModelId("gemini", "gemini-middle")
OPENROUTER = ModelId("openrouter", "vendor/model:free")


class Recording(GenericFakeChatModel):
    """A fake chat model that keeps the messages of every call and raises the exceptions among its replies."""

    calls: list[Any] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        reply = next(self.messages)
        if isinstance(reply, Exception):
            raise reply
        self.messages = chain([reply], self.messages)
        return super()._generate(messages, stop, run_manager, **kwargs)


def unauthorized() -> openai.AuthenticationError:
    request = httpx2.Request("POST", "https://example.invalid/chat/completions")
    response = httpx2.Response(401, json={"error": {"code": 401, "message": "bad key"}}, request=request)
    return openai.AuthenticationError("unauthorized", response=response, body=None)


def ask(tmp_path, chat_model, models=(GEMINI, OPENROUTER)):
    notices = []
    answer = agent.ask(
        "What does main.py do?",
        list(models),
        chat_model,
        State(tmp_path / "state.json"),
        Catalog({}),
        lambda: NOW,
        notices.append,
    )
    return answer, notices


def test_the_answer_is_the_text_of_the_last_ai_message(tmp_path):
    model = Recording(messages=iter([AIMessage(content=[{"type": "text", "text": "It prints "}, "hello."])]))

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
        return GenericFakeChatModel(messages=iter(["From OpenRouter."]))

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
    model = Recording(messages=iter([unauthorized(), "From Gemini."]))

    with pytest.raises(NoModelAvailable, match="gemini"):
        ask(tmp_path, lambda model_id: model, models=(GEMINI,))
    answer, _ = ask(tmp_path, lambda model_id: model, models=(GEMINI,))

    assert answer == "From Gemini."


def test_the_system_prompt_states_rules_not_numbered_steps():
    assert not re.search(r"^\s*\d+[.)]", agent.SYSTEM_PROMPT, re.MULTILINE)
