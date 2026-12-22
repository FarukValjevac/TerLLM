"""Smoke tests against the real providers with your keys: `uv run pytest -m live`. They spend free-tier requests."""

import io
import json
from datetime import UTC, datetime
from functools import partial

import platformdirs
import pytest
from prompt_toolkit.output.plain_text import PlainTextOutput
from typer.testing import CliRunner

from terllm import agent
from terllm.catalog import load_catalog
from terllm.cli import app
from terllm.config import DEFAULT_PRIORITY, ModelId
from terllm.keys import ENV_VARS, KeysError, read_key
from terllm.models import chat_model, http_client
from terllm.session import PROMPT, QUESTIONS, Session
from terllm.state import State

pytestmark = pytest.mark.live

runner = CliRunner()
FIRST = {provider: next(m for m in DEFAULT_PRIORITY if m.startswith(f"{provider}/")) for provider in ENV_VARS}
QUESTION = "What number does answer.py assign to ANSWER? Reply with the number only."


@pytest.fixture
def keys():
    """Both providers' keys, read the usual way; a missing one fails the run naming the provider, never the key."""
    found = {}
    for provider in ENV_VARS:
        try:
            found[provider] = read_key(provider)
        except KeysError as error:
            pytest.fail(f"The live tests need a {provider} key. {error}", pytrace=False)
    return found


@pytest.fixture
def home(tmp_path, monkeypatch, keys):
    """TerLLM's config, state and cache in `tmp_path`, run in a sample folder; returns a function writing the config."""
    for name in ("user_config_path", "user_state_path", "user_cache_path"):
        monkeypatch.setattr(platformdirs, name, lambda *args, **kwargs: tmp_path)
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "answer.py").write_text("ANSWER = 42\n")
    (folder / "notes.txt").write_text("hello world\n")
    monkeypatch.chdir(folder)

    def configure(**config):
        (tmp_path / "config.json").write_text(json.dumps(config))

    return configure


def assert_no_key(keys, tmp_path, *texts):
    """No key in `texts` or any file under `tmp_path`; a failure names the provider, never the key."""
    written = [path.read_text(errors="replace") for path in tmp_path.rglob("*") if path.is_file()]
    leaked = [provider for provider, key in keys.items() if any(key in text for text in [*texts, *written])]
    assert leaked == []


@pytest.mark.parametrize("provider", list(ENV_VARS))
def test_ask_is_answered_by_each_provider(home, keys, tmp_path, provider):
    home(pin=FIRST[provider])

    result = runner.invoke(app, ["ask", QUESTION])

    assert result.exit_code == 0, result.stderr
    assert "42" in result.stdout
    assert_no_key(keys, tmp_path, result.output)


def test_ask_fails_over_to_the_other_provider(home, keys, tmp_path):
    home(priority=["gemini/no-such-model", FIRST["openrouter"]])

    result = runner.invoke(app, ["ask", QUESTION])

    assert result.exit_code == 0, result.stderr
    assert f"Using {FIRST['openrouter']}." in result.stderr
    assert "42" in result.stdout
    assert_no_key(keys, tmp_path, result.output)


class Typist:
    """Types `lines` at the session prompt, then Ctrl-D; approves every edit and refuses every command."""

    def __init__(self, *lines):
        self.lines = list(lines)
        self.asked = []

    def prompt(self, message, **kwargs):
        self.asked.append(message)
        if message != PROMPT:
            return "y" if message.startswith(QUESTIONS["edit_file"]) else "n"
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)


def test_session_applies_an_approved_edit(home, keys, tmp_path):
    folder = tmp_path / "project"
    models = [ModelId.parse(FIRST["gemini"]), ModelId.parse(FIRST["openrouter"])]
    state = State(tmp_path / "state.json")
    clock = partial(datetime.now, UTC)
    out = io.StringIO()
    typist = Typist("In notes.txt, replace the word hello with bye. Use edit_file.")

    with http_client() as client:
        build = partial(
            agent.build_agent,
            chat_model=lambda model: chat_model(model, client),
            state=state,
            catalog=load_catalog(client, clock()),
            clock=clock,
            root=folder,
        )
        Session(
            models, build, PlainTextOutput(out), statuses=lambda models: [], providers=lambda notify: [], root=folder
        ).run(typist)

    assert any(message.startswith(QUESTIONS["edit_file"]) for message in typist.asked), out.getvalue()
    assert (folder / "notes.txt").read_text() == "bye world\n"
    assert_no_key(keys, tmp_path, out.getvalue())
