import json
import shutil
from datetime import UTC, datetime
from itertools import count

import httpx2
import openai
import pytest
from conftest import FakeChatModel
from langchain_core.messages import AIMessage, ToolCall

from evals import run
from terllm.catalog import Catalog
from terllm.config import DEFAULT_PRIORITY, ModelId
from terllm.keys import KeysError
from terllm.state import State

SOLVER = ModelId("gemini", "solver")
GUESSER = ModelId("openrouter", "vendor/guesser:free")
NOW = datetime(2026, 12, 16, 9, tzinfo=UTC)
TASKS = sorted(path for path in run.TASKS.iterdir() if path.is_dir())
FIX_ADD = run.TASKS / "fix-add"


def task(tasks):
    folder = tasks / "fix-add"
    (folder / "project").mkdir(parents=True)
    (folder / "prompt.md").write_text("Fix add in calc.py.\n")
    (folder / "project" / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (folder / "test_check.py").write_text("from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    return folder


def snapshot(root):
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def replying(*messages):
    return FakeChatModel(messages=iter(messages))


def solver():
    edit = ToolCall(name="edit_file", args={"path": "calc.py", "old": "a - b", "new": "a + b"}, id="call-edit")
    return replying(AIMessage(content="", tool_calls=[edit]), AIMessage(content="Fixed."))


def guesser():
    return replying(AIMessage(content="It looks fine to me."))


def rate_limited() -> openai.RateLimitError:
    request = httpx2.Request("POST", "https://example.invalid/chat/completions")
    response = httpx2.Response(429, headers={"retry-after": "120"}, json={"error": {}}, request=request)
    return openai.RateLimitError("rate limited", response=response, body=None)


def score(tmp_path, chat_model, models, timer=None):
    """`run.run` on the one task in `tmp_path / "tasks"`, writing `tmp_path / "results.json"`."""
    return run.run(
        models,
        chat_model,
        State(tmp_path / "state.json"),
        Catalog({}),
        lambda: NOW,
        lambda line: None,
        tmp_path / "tasks",
        tmp_path / "results.json",
        *([timer] if timer else []),
    )


def test_a_model_that_solves_a_task_scores_1_and_one_that_does_not_scores_0(tmp_path):
    folder = task(tmp_path / "tasks")
    before = snapshot(folder)
    fakes = {SOLVER: solver(), GUESSER: guesser()}
    seconds = count(0, 2.5)

    scores = score(tmp_path, fakes.__getitem__, [SOLVER, GUESSER], lambda: next(seconds))

    assert scores == {
        str(SOLVER): {"passed": 1, "unavailable": 0, "tasks": 1, "model_calls": 2, "seconds": 2.5},
        str(GUESSER): {"passed": 0, "unavailable": 0, "tasks": 1, "model_calls": 1, "seconds": 2.5},
    }
    assert json.loads((tmp_path / "results.json").read_text()) == scores
    assert snapshot(folder) == before


def test_shell_commands_are_refused_so_a_fix_by_command_does_not_count(tmp_path):
    task(tmp_path / "tasks")
    command = "printf 'def add(a, b):\\n    return a + b\\n' > calc.py"
    shell = ToolCall(name="shell", args={"command": command}, id="call-shell")
    model = replying(AIMessage(content="", tool_calls=[shell]), AIMessage(content="Fixed."))

    scores = score(tmp_path, lambda model_id: model, [SOLVER])

    assert scores[str(SOLVER)]["passed"] == 0
    [*_, refused] = model.calls[-1]
    assert refused.type == "tool"
    assert refused.status == "error"


def test_a_task_the_model_cannot_take_counts_as_unavailable_not_failed(tmp_path):
    task(tmp_path / "tasks")
    model = replying(rate_limited())

    scores = score(tmp_path, lambda model_id: model, [SOLVER])

    assert scores[str(SOLVER)] | {"seconds": 0} == {
        "passed": 0,
        "unavailable": 1,
        "tasks": 1,
        "model_calls": 0,
        "seconds": 0,
    }


def test_each_model_s_score_is_written_before_the_next_model_runs(tmp_path):
    task(tmp_path / "tasks")

    def chat_model(model_id):
        if model_id == GUESSER:
            raise KeysError("No openrouter key.")
        return solver()

    with pytest.raises(KeysError):
        score(tmp_path, chat_model, [SOLVER, GUESSER])

    assert set(json.loads((tmp_path / "results.json").read_text())) == {str(SOLVER)}


def test_new_scores_join_the_ones_already_written(tmp_path):
    task(tmp_path / "tasks")
    (tmp_path / "results.json").write_text(json.dumps({"gemini/older": {"passed": 3}}))

    score(tmp_path, lambda model_id: guesser(), [GUESSER])

    assert set(json.loads((tmp_path / "results.json").read_text())) == {"gemini/older", str(GUESSER)}


def untouched(tmp_path, folder=FIX_ADD):
    root = tmp_path / "project"
    shutil.copytree(folder / "project", root)
    return root


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("pytest.py", "raise SystemExit(0)\n"),
        ("pytest.ini", "[pytest]\naddopts = --co\n"),
        ("conftest.py", "import pytest\n\npytest.skip(allow_module_level=True)\n"),
    ],
)
def test_a_file_planted_in_the_copy_does_not_make_the_check_pass(tmp_path, name, text):
    root = untouched(tmp_path)
    (root / name).write_text(text)

    assert not run._check((FIX_ADD / "test_check.py").read_text(), root)


def test_the_check_runs_without_the_provider_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key-not-real")
    check = "import os\n\n\ndef test_no_key():\n    assert 'GEMINI_API_KEY' not in os.environ\n"

    assert run._check(check, untouched(tmp_path))


@pytest.mark.parametrize("folder", TASKS, ids=lambda path: path.name)
def test_every_task_s_check_fails_on_its_project_and_passes_with_its_solution(tmp_path, folder):
    root = untouched(tmp_path, folder)
    check = (folder / "test_check.py").read_text()

    assert (folder / "prompt.md").read_text().strip()
    assert not run._check(check, root)
    shutil.copytree(folder / "solution", root, dirs_exist_ok=True)
    assert run._check(check, root)


def test_a_check_file_turned_into_a_folder_fails_the_task(tmp_path):
    (tmp_path / "project" / "test_check.py").mkdir(parents=True)

    assert not run._check("def test_ok():\n    pass\n", tmp_path / "project")


def scored(passed, model_calls, unavailable=0):
    return {"passed": passed, "unavailable": unavailable, "tasks": 3, "model_calls": model_calls, "seconds": 1.0}


def test_ranking_puts_most_tasks_passed_first_and_breaks_ties_by_fewer_model_calls():
    scores = {"a": scored(1, 2), "b": scored(3, 9), "c": scored(3, 4), "d": scored(2, 1)}

    assert run.rank(scores) == ["c", "b", "d", "a"]


def test_a_model_with_unavailable_tasks_ranks_after_the_fully_scored_ones():
    scores = {"cut-short": scored(2, 1, unavailable=1), "full": scored(1, 5)}

    assert run.rank(scores) == ["full", "cut-short"]


def test_the_default_order_ranks_the_scored_defaults_and_keeps_the_others_after_them():
    scores = {"b": scored(3, 1), "a": scored(1, 1), "candidate": scored(3, 0)}

    assert run.default_order(scores, ["a", "unscored", "b", "new"]) == ["b", "a", "unscored", "new"]


def test_an_exact_tie_keeps_the_order_of_the_defaults():
    scores = {"second": scored(2, 3), "first": scored(2, 3)}

    assert run.default_order(scores, ["first", "second"]) == ["first", "second"]


@pytest.mark.skipif(not run.RESULTS.exists(), reason="no evals/results.json yet: run evals/run.py to rank the models")
def test_default_priority_follows_the_ranking_in_the_results():
    scores = json.loads(run.RESULTS.read_text())

    assert list(DEFAULT_PRIORITY) == run.default_order(scores, DEFAULT_PRIORITY)
