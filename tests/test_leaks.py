"""No command may write a key to stdout, stderr, an exception or a file it writes.

Covered today: `key set` and `key remove`. `ask` (US-04), `status` and `models` (US-05) join with one row each in
INVOCATIONS: a command missing from it fails `test_every_command_is_in_the_leak_table`. The config and state folders
both point at one temporary folder, and every file in it is scanned.
"""

import sys
import traceback
from datetime import UTC, datetime, timedelta

import platformdirs
import pytest
import typer
from typer.core import TyperGroup
from typer.testing import CliRunner

from terllm import cli, keys
from terllm.config import ModelId
from terllm.limits import Failure, FailureKind
from terllm.state import State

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
def user_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(platformdirs, "user_config_path", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(platformdirs, "user_state_path", lambda *args, **kwargs: tmp_path)
    return tmp_path


def _files(folder):
    return "".join(path.read_text(errors="replace") for path in folder.rglob("*") if path.is_file())


@pytest.mark.parametrize(
    ("args", "stdin"),
    [invocation for invocations in INVOCATIONS.values() for invocation in invocations]
    + [([*path, "--help"], None) for path in INVOCATIONS],
)
def test_no_command_writes_a_key(args, stdin, memory_keyring, monkeypatch, user_dir):
    memory_keyring.set_password("terllm", "gemini", KEYCHAIN_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", ENV_KEY)
    result = CliRunner().invoke(cli.app, args, input=stdin)
    exception = "".join(traceback.format_exception(result.exception)) if result.exception else ""
    files = _files(user_dir)
    for key in FAKE_KEYS:
        assert key not in result.stdout
        assert key not in result.stderr
        assert key not in exception
        assert key not in files


def test_the_state_file_never_holds_a_key(user_dir):
    now = datetime(2026, 12, 14, 12, tzinfo=UTC)
    message = f"request failed: {KEYCHAIN_KEY}, Authorization: Bearer {TYPED_KEY}, {ENV_KEY}"
    state = State()
    model = ModelId.parse("gemini/gemini-4-hydrogen")

    state.record_failure(model, Failure(FailureKind.RATE_LIMITED, now + timedelta(minutes=1), False, message), now)
    state.record_request(model, now)

    assert state.path.parent == user_dir
    assert state.path.exists()
    for key in FAKE_KEYS:
        assert key not in _files(user_dir)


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
