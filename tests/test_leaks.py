"""No command may write a key to stdout, stderr, an exception or a file it writes.

Covered today: `key set` and `key remove`. `ask` (US-04), `status` and `models` (US-05) join with one row each in
INVOCATIONS: a command missing from it fails `test_every_command_is_in_the_leak_table`. The state file is checked
with the files under the config folder once it exists (US-04).
"""

import sys
import traceback

import platformdirs
import pytest
import typer
from typer.core import TyperGroup
from typer.testing import CliRunner

from terllm import cli, keys

KEYCHAIN_KEY = "keychain-key-not-real"
ENV_KEY = "env-key-not-real"
TYPED_KEY = "typed-key-not-real"
FAKE_KEYS = (KEYCHAIN_KEY, ENV_KEY, TYPED_KEY)

# Command path -> invocations (arguments, stdin) that cover its success and error paths.
INVOCATIONS = {
    ("key", "set"): [(["key", "set", "gemini"], f"{TYPED_KEY}\n"), (["key", "set", "openai"], f"{TYPED_KEY}\n")],
    ("key", "remove"): [(["key", "remove", "gemini"], None), (["key", "remove", "openrouter"], None)],
}


def _command_paths(command, path=()):
    if isinstance(command, TyperGroup):
        return {leaf for name, sub in command.commands.items() for leaf in _command_paths(sub, (*path, name))}
    return {path}


def test_every_command_is_in_the_leak_table():
    assert _command_paths(typer.main.get_command(cli.app)) == set(INVOCATIONS)


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(platformdirs, "user_config_path", lambda *args, **kwargs: tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("args", "stdin"),
    [invocation for invocations in INVOCATIONS.values() for invocation in invocations]
    + [([*path, "--help"], None) for path in INVOCATIONS],
)
def test_no_command_writes_a_key(args, stdin, memory_keyring, monkeypatch, config_dir):
    memory_keyring.set_password("terllm", "gemini", KEYCHAIN_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", ENV_KEY)
    result = CliRunner().invoke(cli.app, args, input=stdin)
    exception = "".join(traceback.format_exception(result.exception)) if result.exception else ""
    files = "".join(path.read_text(errors="replace") for path in config_dir.rglob("*") if path.is_file())
    for key in FAKE_KEYS:
        assert key not in result.stdout
        assert key not in result.stderr
        assert key not in exception
        assert key not in files


def test_an_unexpected_error_prints_no_key(memory_keyring, monkeypatch, capsys):
    memory_keyring.set_password("terllm", "gemini", KEYCHAIN_KEY)

    def fail(provider):
        raise RuntimeError(f"request failed: {KEYCHAIN_KEY}, Authorization: Bearer {TYPED_KEY}")

    monkeypatch.setattr(keys, "delete_key", fail)
    monkeypatch.setattr(sys, "argv", ["terllm", "key", "remove", "gemini"])
    with pytest.raises(SystemExit) as exit_info:
        cli.run()
    assert exit_info.value.code == 1
    output = capsys.readouterr()
    assert "RuntimeError: request failed: [REDACTED], Authorization: Bearer [REDACTED]" in output.err
    for key in FAKE_KEYS:
        assert key not in output.out + output.err


def test_tracebacks_never_show_local_variables():
    assert cli.app.pretty_exceptions_show_locals is False
