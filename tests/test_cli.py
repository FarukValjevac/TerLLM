import json
from datetime import UTC, datetime
from importlib.metadata import version
from itertools import repeat
from pathlib import Path

import httpx2
import keyring
import platformdirs
import pytest
from conftest import FakeChatModel
from keyring.backends import fail
from langchain_core.messages import AIMessage, ToolCall
from typer.testing import CliRunner

from terllm import agent, cli
from terllm.cli import app
from terllm.middleware import NoModelAvailable, PlanLines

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
    monkeypatch.setattr(cli, "chat_model", lambda model, client: FakeChatModel(messages=iter([ANSWER])))

    result = runner.invoke(app, args, input=stdin)

    assert result.exit_code == 0
    assert result.stdout == f"{ANSWER}\n"
    assert result.stderr == ""


def test_ask_says_on_stderr_when_a_paid_model_answered(ask_server, monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"priority": [], "paid": ["openrouter/vendor/paid"]}))
    ask_server(NOT_FOUND)
    monkeypatch.setattr(cli, "chat_model", lambda model, client: FakeChatModel(messages=iter([ANSWER])))

    result = runner.invoke(app, ["ask", "Where is main?"])

    assert result.exit_code == 0
    assert result.stdout == f"{ANSWER}\n"
    assert result.stderr == "Answered by the paid model openrouter/vendor/paid.\n"


def test_ask_keeps_control_characters_raw_on_stdout(ask_server, monkeypatch):
    raw_answer = "first\thi\x1b]0;pwned\x07\r\u202efake\nsecond line"
    ask_server(NOT_FOUND)
    monkeypatch.setattr(cli, "chat_model", lambda model, client: FakeChatModel(messages=iter([raw_answer])))

    result = runner.invoke(app, ["ask", "Show raw"])

    assert result.exit_code == 0
    assert result.stdout == f"{raw_answer}\n"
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


def test_ask_reads_the_current_folder_and_prints_tool_lines_and_notices_on_stderr_in_order(
    ask_server, memory_keyring, monkeypatch, tmp_path
):
    memory_keyring.set_password("terllm", "gemini", KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "cli.py").write_text("def main(): ...\n")
    monkeypatch.chdir(tmp_path / "project")
    read = {"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "cli.py"}'}}
    message = {"role": "assistant", "content": None, "tool_calls": [read]}
    calling = httpx2.Response(200, json={"choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]})
    server = ask_server(
        NOT_FOUND, calling, recorded("gemini_openai_429_resource_exhausted"), recorded("openrouter_200_answer")
    )

    result = runner.invoke(app, ["ask", "Where is main?"])

    assert result.exit_code == 0
    assert result.stdout == f"{ANSWER}\n"
    first, second = result.stderr.splitlines()
    assert first == "read_file cli.py"
    assert second.startswith("gemini/gemini-x: rate limited until")
    assert second.endswith("Using openrouter/vendor/model:free.")
    assert "def main(): ..." in json.loads(server.requests[-1].content)["messages"][-1]["content"]


TRICK = "hi\x1b]0;pwned\x07\r‮fake"
TRICK_SHOWN = "hi\\x1b]0;pwned\\x07\\r\\u202efake"


def test_ask_prints_a_tool_line_redacted_and_escaped_on_stderr(ask_server, monkeypatch, tmp_path):
    ask_server(NOT_FOUND)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    search = ToolCall(name="grep_search", args={"pattern": f"{TRICK} {KEY}"}, id="call")
    replies = iter([AIMessage("", tool_calls=[search]), ANSWER])
    monkeypatch.setattr(cli, "chat_model", lambda model, client: FakeChatModel(messages=replies))

    result = runner.invoke(app, ["ask", "Where is main?"])

    assert result.exit_code == 0
    assert result.stdout == f"{ANSWER}\n"
    assert result.stderr == "grep_search hi\\x1b]0;pwned\\x07 \\u202efake [REDACTED]\n"


def test_a_plan_on_stderr_keeps_its_lines_and_each_item_is_redacted_and_escaped(monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    todos = [{"content": f"Run {TRICK} {KEY}", "status": "in_progress"}, {"content": "Say so", "status": "pending"}]
    plan = AIMessage("", tool_calls=[ToolCall(name="write_todos", args={"todos": todos}, id="call-plan")])

    PlanLines(cli._notify).after_model({"messages": [plan]}, None)

    assert capsys.readouterr().err == f"Plan:\n  [~] Run {TRICK_SHOWN} [REDACTED]\n  [ ] Say so\n"


def test_ask_prints_an_error_line_by_line_with_its_control_characters_escaped(ask_server, monkeypatch, tmp_path):
    ask_server(NOT_FOUND)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    error = NoModelAvailable(f"No model is available: {TRICK}\nsecond line {KEY}")
    monkeypatch.setattr(cli, "chat_model", lambda model, client: FakeChatModel(messages=iter([error])))

    result = runner.invoke(app, ["ask", "Where is main?"])

    assert result.exit_code == 3
    assert result.stdout == ""
    assert result.stderr == f"No model is available: {TRICK_SHOWN}\nsecond line [REDACTED]\n"


def test_a_key_error_holding_what_the_user_typed_is_printed_escaped(memory_keyring):
    result = runner.invoke(app, ["key", "remove", TRICK])

    assert result.exit_code == 1
    assert result.stderr == f"Unknown provider '{TRICK_SHOWN}'. Known providers: gemini, openrouter.\n"


def test_ask_stopped_at_a_call_limit_exits_4_with_the_reason_on_stderr(ask_server, monkeypatch, tmp_path):
    ask_server(NOT_FOUND)
    monkeypatch.chdir(tmp_path)
    loop = AIMessage("", tool_calls=[ToolCall(name="glob_search", args={"pattern": "*.py"}, id="call")])
    monkeypatch.setattr(cli, "chat_model", lambda model, client: FakeChatModel(messages=repeat(loop)))

    result = runner.invoke(app, ["ask", "Where is main?"])

    assert result.exit_code == 4
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1] == (
        f"Stopped: the agent used its {agent.MODEL_CALL_LIMIT} model calls for one question without an answer. "
        "Ask something narrower."
    )
    assert "Traceback" not in result.stderr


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


CATALOGUE_URL = "https://models.dev/api.json"
GEMINI_MODELS = "https://generativelanguage.googleapis.com/v1beta/openai/models"
OPENROUTER_MODELS = "https://openrouter.ai/api/v1/models"
FIXTURES = Path(__file__).parent / "fixtures"
NOW = datetime(2026, 12, 16, 9, 30, tzinfo=UTC)


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def ok(name):
    return httpx2.Response(200, json=fixture(name))


@pytest.fixture
def models_server(tmp_path, monkeypatch, memory_keyring):
    """`models` with its cache in `tmp_path`, a fixed clock, both keys and replies chosen by URL."""
    monkeypatch.setattr(platformdirs, "user_cache_path", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(cli, "_clock", lambda: NOW)
    memory_keyring.set_password("terllm", "gemini", KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    requests = []

    def start(**replies):
        replies = {
            CATALOGUE_URL: ok("models_dev_api.json"),
            GEMINI_MODELS: ok("models/gemini.json"),
            OPENROUTER_MODELS: ok("models/openrouter.json"),
        } | {url: reply for url, reply in replies.items()}

        def handle(request):
            requests.append(str(request.url))
            reply = replies[str(request.url)]
            if isinstance(reply, Exception):
                raise reply
            return reply

        monkeypatch.setattr(cli, "http_client", lambda: httpx2.Client(transport=httpx2.MockTransport(handle)))
        return requests

    return start


TABLE = """\
MODEL                                              CONTEXT  TOOLS
gemini/gemini-3.8-flash                            1048576  yes
gemini/gemini-4-hydrogen                           1048576  yes
gemini/gemini-embedding-001                        2048     no
gemini/imagen-4.0-generate-001                     ?        ?
openrouter/google/gemma-4-31b-it:free              262144   yes
openrouter/nvidia/nemotron-3-ultra-550b-a55b:free  1000000  yes
openrouter/scaledown/toolcall:free                 ?        ?
openrouter/z-ai/glm-5.3:free                       1048576  yes
"""


def test_models_prints_a_table_joined_with_the_catalogue(models_server):
    requests = models_server()

    result = runner.invoke(app, ["models"])

    assert result.exit_code == 0
    assert result.stdout == TABLE
    assert result.stderr == ""
    assert requests == [CATALOGUE_URL, GEMINI_MODELS, OPENROUTER_MODELS]


EVIL_LIST = httpx2.Response(200, json={"data": [{"id": "evil/\x1b[2Jmodel\u202e:free"}]})


def test_a_model_id_holding_control_characters_is_escaped_in_the_table_and_kept_in_json(models_server):
    models_server(**{OPENROUTER_MODELS: EVIL_LIST})

    table = runner.invoke(app, ["models"])
    as_json = runner.invoke(app, ["models", "--json"])

    assert table.exit_code == 0
    assert table.stdout.splitlines()[-1] == "openrouter/evil/\\x1b[2Jmodel\\u202e:free  ?        ?"
    assert "\x1b" not in table.stdout
    assert "\x1b" not in as_json.stdout
    [model] = json.loads(as_json.stdout)["providers"][1]["models"]
    assert model["id"] == "openrouter/evil/\x1b[2Jmodel\u202e:free"


def test_models_json_gives_the_same_data(models_server):
    models_server()

    result = runner.invoke(app, ["models", "--json"])

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["catalogue_fetched_at"] == NOW.isoformat()
    assert [(p["provider"], p["status"]) for p in data["providers"]] == [("gemini", "ok"), ("openrouter", "ok")]
    rows = [[model["id"], model["context"], model["tool_call"]] for p in data["providers"] for model in p["models"]]
    cell = {None: "?", True: "yes", False: "no"}
    assert [[r[0], str(r[1]) if r[1] is not None else "?", cell[r[2]]] for r in rows] == [
        line.split() for line in TABLE.splitlines()[1:]
    ]


def test_a_failing_provider_goes_to_stderr_and_the_others_still_list(models_server):
    models_server(**{GEMINI_MODELS: httpx2.Response(500, json={"error": {"message": "Internal error"}})})

    result = runner.invoke(app, ["models"])

    assert result.exit_code == 0
    assert result.stderr == 'gemini: could not list models: HTTP 500: {"error":{"message":"Internal error"}}\n'
    assert result.stdout.splitlines()[1].split() == ["gemini", "failed"]
    assert "openrouter/z-ai/glm-5.3:free" in result.stdout


def test_models_with_every_provider_failing_exits_1(models_server):
    models_server(**{GEMINI_MODELS: httpx2.ConnectError("offline"), OPENROUTER_MODELS: httpx2.Response(503)})

    result = runner.invoke(app, ["models"])

    assert result.exit_code == 1
    assert "gemini: could not list models: ConnectError: offline" in result.stderr
    assert "openrouter: could not list models: HTTP 503" in result.stderr


def test_a_provider_without_a_key_is_listed_as_no_key(models_server, memory_keyring):
    memory_keyring.delete_password("terllm", "gemini")
    requests = models_server()

    result = runner.invoke(app, ["models", "--json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["providers"][0] == {"provider": "gemini", "status": "no key", "models": []}
    assert GEMINI_MODELS not in requests


def test_models_without_any_key_exits_1(models_server, memory_keyring, monkeypatch):
    memory_keyring.delete_password("terllm", "gemini")
    monkeypatch.delenv("OPENROUTER_API_KEY")
    models_server()

    result = runner.invoke(app, ["models"])

    assert result.exit_code == 1
    assert result.stdout == "MODEL       CONTEXT  TOOLS\ngemini      no key\nopenrouter  no key\n"


def test_models_offline_uses_an_old_catalogue_and_says_so(models_server, tmp_path):
    cache = {"fetched_at": "2026-12-14T18:05:00+00:00", "data": fixture("models_dev_api.json")}
    (tmp_path / "models.dev.json").write_text(json.dumps(cache), encoding="utf-8")
    models_server(**{CATALOGUE_URL: httpx2.ConnectError("offline")})

    result = runner.invoke(app, ["models"])

    assert result.exit_code == 0
    assert result.stdout == TABLE
    assert result.stderr == "The models.dev catalogue could not be refreshed: it is from 2026-12-14 18:05 UTC.\n"


def test_models_without_a_catalogue_shows_unknown_and_says_so(models_server):
    models_server(**{CATALOGUE_URL: httpx2.ConnectError("offline")})

    result = runner.invoke(app, ["models", "--json"])

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["catalogue_fetched_at"] is None
    assert {(m["context"], m["tool_call"]) for p in data["providers"] for m in p["models"]} == {(None, None)}
    assert "catalogue could not be loaded" in result.stderr
