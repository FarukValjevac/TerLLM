import json
from importlib.metadata import version
from pathlib import Path

import httpx2
import keyring
import platformdirs
import pytest
from keyring.backends import fail
from langchain_core.language_models import GenericFakeChatModel
from typer.testing import CliRunner

from terllm import cli
from terllm.cli import app

runner = CliRunner()


def test_version_comes_from_the_package_metadata():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output == f"terllm {version('terllm')}\n"


def test_no_arguments_shows_help():
    result = runner.invoke(app, [])
    assert result.exit_code == 2
    assert "Usage" in result.output


KEY = "test-key-not-real"
WARNING = "may use your prompts, including your source code, to train"


def test_key_set_stores_the_key_without_echoing_it(memory_keyring):
    result = runner.invoke(app, ["key", "set", "openrouter"], input=f"{KEY}\n")
    assert result.exit_code == 0
    assert memory_keyring.passwords == {("terllm", "openrouter"): KEY}
    assert KEY not in result.output
    assert WARNING not in result.output


def test_key_set_gemini_prints_the_training_warning_once(memory_keyring):
    result = runner.invoke(app, ["key", "set", "gemini"], input=f"{KEY}\n")
    assert result.exit_code == 0
    assert memory_keyring.passwords == {("terllm", "gemini"): KEY}
    assert result.output.count(WARNING) == 1
    assert KEY not in result.output


def test_key_set_rejects_an_unknown_provider_before_asking_for_a_key(memory_keyring):
    result = runner.invoke(app, ["key", "set", "openai"], input=f"{KEY}\n")
    assert result.exit_code == 1
    assert "Known providers: gemini, openrouter" in result.output
    assert "API key" not in result.output
    assert memory_keyring.passwords == {}


def test_key_remove_deletes_the_key(memory_keyring):
    memory_keyring.set_password("terllm", "gemini", KEY)
    result = runner.invoke(app, ["key", "remove", "gemini"])
    assert result.exit_code == 0
    assert memory_keyring.passwords == {}
    assert KEY not in result.output


def test_key_remove_without_a_key_fails_clearly():
    result = runner.invoke(app, ["key", "remove", "gemini"])
    assert result.exit_code == 1
    assert "No gemini key in the OS keychain" in result.output


def test_key_remove_rejects_an_unknown_provider():
    result = runner.invoke(app, ["key", "remove", "openai"])
    assert result.exit_code == 1
    assert "Known providers: gemini, openrouter" in result.output


@pytest.mark.parametrize(
    ("command", "env_var"), [(["set", "openrouter"], "OPENROUTER_API_KEY"), (["remove", "gemini"], "GEMINI_API_KEY")]
)
def test_key_commands_without_a_keychain_name_the_environment_variable(command, env_var):
    keyring.set_keyring(fail.Keyring())
    result = runner.invoke(app, ["key", *command], input=f"{KEY}\n")
    assert result.exit_code == 1
    assert f"The OS keychain could not be used. Set {env_var} instead." in result.output
    assert KEY not in result.output
    assert "Traceback" not in result.output


FAILURES = Path(__file__).parent / "fixtures" / "failures"
ANSWER = "The entry point is cli.py."
NOT_FOUND = httpx2.Response(404)


def recorded(name):
    recorded = json.loads((FAILURES / f"{name}.json").read_text())
    return httpx2.Response(recorded["status"], json=recorded["body"], headers=recorded["headers"])


@pytest.fixture
def ask_server(tmp_path, monkeypatch, serve):
    """`ask` with its folders in `tmp_path`, two models and an HTTP client answered by a `MockServer`."""
    for name in ("user_config_path", "user_state_path", "user_cache_path"):
        monkeypatch.setattr(platformdirs, name, lambda *args, **kwargs: tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"priority": ["gemini/gemini-x", "openrouter/vendor/model:free"]}))

    def start(*replies):
        server = serve(*replies)
        monkeypatch.setattr(cli, "http_client", lambda: server.client)
        return server

    return start


@pytest.mark.parametrize(
    ("args", "stdin"),
    [(["ask", "Where is main?"], None), (["ask"], "Where is main?\n"), (["ask", "-"], "Where is main?\n")],
)
def test_ask_prints_only_the_answer_on_stdout(ask_server, monkeypatch, args, stdin):
    ask_server(NOT_FOUND)
    monkeypatch.setattr(cli, "chat_model", lambda model, client: GenericFakeChatModel(messages=iter([ANSWER])))

    result = runner.invoke(app, args, input=stdin)

    assert result.exit_code == 0
    assert result.stdout == f"{ANSWER}\n"
    assert result.stderr == ""


def test_ask_sends_notices_to_stderr_only(ask_server, memory_keyring, monkeypatch):
    memory_keyring.set_password("terllm", "gemini", KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    server = ask_server(NOT_FOUND, recorded("gemini_openai_429_resource_exhausted"), recorded("openrouter_200_answer"))

    result = runner.invoke(app, ["ask", "Where is main?"])

    assert result.exit_code == 0
    assert result.stdout == f"{ANSWER}\n"
    assert "gemini/gemini-x: rate limited until" in result.stderr
    assert "Using openrouter/vendor/model:free." in result.stderr
    assert [request.method for request in server.requests] == ["GET", "POST", "POST"]


def test_ask_without_any_key_says_how_to_add_one(ask_server):
    server = ask_server(NOT_FOUND)

    result = runner.invoke(app, ["ask", "Where is main?"])

    assert result.exit_code == 1
    assert result.stdout == ""
    for text in ("terllm key set gemini", "GEMINI_API_KEY", "terllm key set openrouter", "OPENROUTER_API_KEY"):
        assert text in result.stderr
    assert "Traceback" not in result.stderr
    assert [request.method for request in server.requests] == ["GET"]


def test_ask_when_no_model_is_available_exits_3(ask_server, memory_keyring, monkeypatch):
    memory_keyring.set_password("terllm", "gemini", KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    ask_server(NOT_FOUND, recorded("gemini_openai_429_resource_exhausted"), recorded("openrouter_401_invalid_key"))

    result = runner.invoke(app, ["ask", "Where is main?"])

    assert result.exit_code == 3
    assert result.stdout == ""
    assert "No model is available" in result.stderr
    assert "Traceback" not in result.stderr


def test_ask_with_an_invalid_config_exits_1(ask_server, tmp_path):
    ask_server(NOT_FOUND)
    (tmp_path / "config.json").write_text("{")

    result = runner.invoke(app, ["ask", "Where is main?"])

    assert result.exit_code == 1
    assert "is not valid JSON" in result.stderr


@pytest.mark.parametrize(("args", "stdin"), [(["ask", "  "], None), (["ask"], ""), (["ask", "-"], "\n")])
def test_ask_without_a_question_is_a_usage_error(ask_server, args, stdin):
    server = ask_server(NOT_FOUND)

    result = runner.invoke(app, args, input=stdin)

    assert result.exit_code == 2
    assert "The question is empty" in result.stderr
    assert server.requests == []
