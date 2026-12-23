"""Smoke tests against the real providers with your keys: `uv run pytest -m live`. They spend free-tier requests."""

import json

import platformdirs
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from typer.testing import CliRunner

from terllm import cli
from terllm.config import DEFAULT_PRIORITY
from terllm.keys import ENV_VARS, KeysError, read_key, redact
from terllm.session import Session

pytestmark = pytest.mark.live

runner = CliRunner()
# Each provider's default models in order: a test checks the provider, not whether one free model is busy right now.
OF = {provider: [m for m in DEFAULT_PRIORITY if m.startswith(f"{provider}/")] for provider in ENV_VARS}
QUESTION = "What number does answer.py assign to ANSWER? Reply with the number only."
CTRL_D = "\x04"


class HiddenKey(str):
    """A key whose `repr` hides it, as pytest prints a failing test's arguments."""

    def __repr__(self) -> str:
        return "'[REDACTED]'"


@pytest.fixture
def keys():
    """Both providers' keys, read the usual way; a missing one fails the run naming the provider, never the key."""
    found, missing = {}, []
    for provider in ENV_VARS:
        try:
            found[provider] = HiddenKey(read_key(provider))
        except KeysError as error:
            missing.append(str(error))
    if missing:
        pytest.fail(f"The live tests need a key for every provider. {' '.join(missing)}", pytrace=False)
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


def assert_no_key(keys, tmp_path, result):
    """No key in the output, the exception or any file under `tmp_path`; a failure names the provider, never the key.

    Runs before the other asserts, whose messages show the output.
    """
    written = [path.read_text(errors="replace") for path in tmp_path.rglob("*") if path.is_file()]
    texts = [result.output, repr(result.exception), *written]
    leaked = [provider for provider, key in keys.items() if any(key in text for text in texts)]
    if leaked:
        # No traceback: it would print this function's arguments, and `result` holds the leaked text.
        pytest.fail(f"A key leaked for {', '.join(leaked)}.", pytrace=False)


def failed(result):
    return f"{result.output}\n{redact(repr(result.exception))}"


@pytest.mark.parametrize("provider", list(ENV_VARS))
def test_ask_is_answered_by_each_provider(home, keys, tmp_path, provider):
    home(priority=OF[provider])

    result = runner.invoke(cli.app, ["ask", QUESTION])

    assert_no_key(keys, tmp_path, result)
    assert result.exit_code == 0, failed(result)
    assert "42" in result.stdout


def test_ask_fails_over_to_the_other_provider(home, keys, tmp_path):
    home(priority=["gemini/no-such-model", *OF["openrouter"]])

    result = runner.invoke(cli.app, ["ask", QUESTION])

    assert_no_key(keys, tmp_path, result)
    assert result.exit_code == 0, failed(result)
    assert "Using openrouter/" in result.stderr
    assert "42" in result.stdout


def test_session_applies_an_approved_edit(home, keys, tmp_path, monkeypatch):
    home(priority=list(DEFAULT_PRIORITY))
    monkeypatch.setattr(cli, "_is_terminal", lambda: True)
    asked = []

    def approve(self, prompt, actions):
        """Approves every edit and refuses every command, so a real model never runs one on this machine."""
        asked.extend(action["name"] for action in actions)
        return [action["name"] == "edit_file" for action in actions]

    monkeypatch.setattr(Session, "_approve", approve)

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text(f"In notes.txt, replace the word hello with bye. Use edit_file.\r{CTRL_D}")
        result = runner.invoke(cli.app, [])

    assert_no_key(keys, tmp_path, result)
    assert result.exit_code == 0, failed(result)
    assert "edit_file" in asked, failed(result)
    assert (tmp_path / "project" / "notes.txt").read_text() == "bye world\n"
