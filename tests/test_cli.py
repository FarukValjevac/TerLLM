from importlib.metadata import version

import keyring
import pytest
from keyring.backends import fail
from typer.testing import CliRunner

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
