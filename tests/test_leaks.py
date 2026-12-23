"""No command may write a key to stdout, stderr, an exception or a file it writes.

Covered today: every command: the session (`terllm` alone), `key set`, `key remove`, `ask`, `status`, `models` and
`serve`, whose responses are scanned too, and the session's stored conversation. A
new command joins with one row in INVOCATIONS: a command missing from it fails
`test_every_command_is_in_the_leak_table`. The config, state and cache folders all point at one temporary folder, and
every file in it is scanned. The session runs as on a terminal, its row's stdin typed into its prompt. Every HTTP
request of a command is answered offline: a model call or a model list with a 401 whose body echoes the key it was
sent, anything else with a 404.
"""

import sys
import threading
import traceback
from datetime import UTC, datetime, timedelta
from http.server import ThreadingHTTPServer

import httpx2
import platformdirs
import pytest
import typer
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.base import empty_checkpoint
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from typer.core import TyperGroup
from typer.testing import CliRunner

from terllm import cli, keys
from terllm.config import ModelId
from terllm.limits import Failure, FailureKind
from terllm.session import open_checkpointer
from terllm.state import State

KEYCHAIN_KEY = "keychain-key-not-real"
ENV_KEY = "env-key-not-real"
TYPED_KEY = "typed-key-not-real"
FAKE_KEYS = (KEYCHAIN_KEY, ENV_KEY, TYPED_KEY)
OPENED = datetime(2026, 12, 16, 9, tzinfo=UTC)

# Command path -> invocations (arguments, stdin) that cover its success and error paths.
INVOCATIONS = {
    (): [([], "Where is main?\r/models\r/status\r/model 1\rWhere is main?\r/exit\r")],
    ("key", "set"): [(["key", "set", "gemini"], f"{TYPED_KEY}\n"), (["key", "set", "openai"], f"{TYPED_KEY}\n")],
    ("key", "remove"): [(["key", "remove", "gemini"], None), (["key", "remove", "openrouter"], None)],
    ("ask",): [(["ask", "Where is main?"], None), (["ask"], "Where is main?\n")],
    ("status",): [(["status"], None), (["status", "--json"], None)],
    ("models",): [(["models"], None), (["models", "--json"], None)],
    ("serve",): [(["serve", "--port", "0"], None)],
}


def _command_paths(command, path=()):
    if isinstance(command, TyperGroup):
        paths = {leaf for name, sub in command.commands.items() for leaf in _command_paths(sub, (*path, name))}
        return paths | {path} if command.invoke_without_command else paths
    return {path}


def test_every_command_is_in_the_leak_table():
    assert _command_paths(typer.main.get_command(cli.app)) == set(INVOCATIONS)


@pytest.fixture
def user_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(platformdirs, "user_config_path", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(platformdirs, "user_state_path", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(platformdirs, "user_cache_path", lambda *args, **kwargs: tmp_path)
    return tmp_path


def _echo_the_key(request):
    if not request.url.path.endswith(("/chat/completions", "/models")):
        return httpx2.Response(404)
    sent = request.headers["authorization"]
    body = {"error": {"code": 401, "message": f"Invalid key {sent.removeprefix('Bearer ')} in '{sent}'"}}
    return httpx2.Response(401, json=body, headers={"x-echo": sent})


@pytest.fixture
def echo_server(monkeypatch):
    monkeypatch.setattr(cli, "http_client", lambda: httpx2.Client(transport=httpx2.MockTransport(_echo_the_key)))


@pytest.fixture
def served(monkeypatch, loopback):
    """Instead of serving until Ctrl-C, `terllm serve` answers a chat completion and a model list, then stops; the
    responses are kept."""
    responses = []
    serve_forever = ThreadingHTTPServer.serve_forever

    def serve_twice(server, poll_interval=0.5):
        threading.Thread(target=serve_forever, args=(server, 0.01), daemon=True).start()
        with httpx2.Client(base_url=f"http://127.0.0.1:{server.server_port}/v1") as client:
            responses.append(client.post("/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]}))
            responses.append(client.get("/models"))
        server.shutdown()

    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", serve_twice)
    return responses


def _files(folder):
    return "".join(path.read_text(errors="replace") for path in folder.rglob("*") if path.is_file())


@pytest.mark.parametrize(
    ("args", "stdin"),
    [invocation for invocations in INVOCATIONS.values() for invocation in invocations]
    + [([*path, "--help"], None) for path in INVOCATIONS],
)
def test_no_command_writes_a_key(args, stdin, memory_keyring, monkeypatch, user_dir, echo_server, request):
    served = request.getfixturevalue("served") if args[:1] == ["serve"] else []
    memory_keyring.set_password("terllm", "gemini", KEYCHAIN_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", ENV_KEY)
    if args:
        result = CliRunner().invoke(cli.app, args, input=stdin)
    else:
        monkeypatch.setattr(cli, "_is_terminal", lambda: True)
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            pipe.send_text(stdin)
            result = CliRunner().invoke(cli.app, args)
        assert result.exit_code == 0
        assert "No model is available" in result.stdout, "the session row must reach the refused-key path"
        assert result.stdout.count("HTTP 401") == 2, "the session's /models must reach the refused-key path"
    if args[:1] == ["ask"] and "--help" not in args:
        assert result.exit_code == 3, "the ask row must reach the refused-key path, where the key is echoed"
    if args[:1] == ["models"] and "--help" not in args:
        assert result.stderr.count("HTTP 401") == 2, "the models row must reach the refused-key path"
    if args[:1] == ["serve"] and "--help" not in args:
        assert [response.status_code for response in served] == [503, 200], "the serve row must reach the refused key"
    responses = "".join(response.text for response in served)
    exception = "".join(traceback.format_exception(result.exception)) if result.exception else ""
    files = _files(user_dir)
    for key in FAKE_KEYS:
        assert key not in result.stdout
        assert key not in result.stderr
        assert key not in exception
        assert key not in files
        assert key not in responses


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


def test_the_stored_conversation_never_holds_a_key(memory_keyring, monkeypatch, tmp_path):
    memory_keyring.set_password("terllm", "gemini", KEYCHAIN_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", ENV_KEY)
    messages = [
        HumanMessage(f"Is {KEYCHAIN_KEY} valid?"),
        ToolMessage(f"OPENROUTER_API_KEY={ENV_KEY}", tool_call_id="call-read"),
        AIMessage(f"Send Authorization: Bearer {TYPED_KEY}"),
    ]
    checkpointer = open_checkpointer(tmp_path / "sessions.sqlite", OPENED)
    config = {"configurable": {"thread_id": "1", "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"messages": messages}

    saved = checkpointer.put(config, checkpoint, {}, {})
    checkpointer.put_writes(saved, [("messages", messages)], "task-1")
    checkpointer.conn.close()
    checkpointer = open_checkpointer(tmp_path / "sessions.sqlite", OPENED)
    stored = checkpointer.get_tuple(saved)
    checkpointer.conn.close()

    assert stored is not None
    files = b"".join(path.read_bytes() for path in tmp_path.glob("sessions.sqlite*"))
    for key in FAKE_KEYS:
        assert key.encode() not in files
    redacted = ["Is [REDACTED] valid?", "OPENROUTER_API_KEY=[REDACTED]", "Send Authorization: Bearer [REDACTED]"]
    assert [message.text for message in stored.checkpoint["channel_values"]["messages"]] == redacted
    [(_, channel, written)] = stored.pending_writes or []
    assert (channel, [message.text for message in written]) == ("messages", redacted)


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
