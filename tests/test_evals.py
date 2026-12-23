import json
import shutil
from datetime import UTC, datetime
from itertools import count

import pytest
from conftest import FakeChatModel
from langchain_core.messages import AIMessage, ToolCall

from evals import run
from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.state import State

SOLVER = ModelId("gemini", "solver")
GUESSER = ModelId("openrouter", "vendor/guesser:free")
NOW = datetime(2026, 12, 16, 9, tzinfo=UTC)


def task(tasks):
    folder = tasks / "fix-add"
    (folder / "project").mkdir(parents=True)
    (folder / "prompt.md").write_text("Fix add in calc.py.\n")
    (folder / "project" / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (folder / "test_check.py").write_text("from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    return folder


def snapshot(root):
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def models():
    edit = ToolCall(name="edit_file", args={"path": "calc.py", "old": "a - b", "new": "a + b"}, id="call-edit")
    return {
        SOLVER: FakeChatModel(messages=iter([AIMessage(content="", tool_calls=[edit]), AIMessage(content="Fixed.")])),
        GUESSER: FakeChatModel(messages=iter([AIMessage(content="It looks fine to me.")])),
    }


def test_a_model_that_solves_a_task_scores_1_and_one_that_does_not_scores_0(tmp_path):
    folder = task(tmp_path / "tasks")
    before = snapshot(folder)
    fakes = models()
    results = tmp_path / "results.json"
    seconds = count(0, 2.5)

    scores = run.run(
        [SOLVER, GUESSER],
        fakes.__getitem__,
        State(tmp_path / "state.json"),
        Catalog({}),
        lambda: NOW,
        lambda line: None,
        tmp_path / "tasks",
        results,
        lambda: next(seconds),
    )

    assert scores == {
        str(SOLVER): {"passed": 1, "tasks": 1, "model_calls": 2, "seconds": 2.5},
        str(GUESSER): {"passed": 0, "tasks": 1, "model_calls": 1, "seconds": 2.5},
    }
    assert json.loads(results.read_text()) == scores
    assert snapshot(folder) == before


def test_new_scores_join_the_ones_already_written(tmp_path):
    task(tmp_path / "tasks")
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"gemini/older": {"passed": 3}}))

    run.run(
        [GUESSER],
        models().__getitem__,
        State(tmp_path / "state.json"),
        Catalog({}),
        lambda: NOW,
        lambda line: None,
        tmp_path / "tasks",
        results,
    )

    assert set(json.loads(results.read_text())) == {"gemini/older", str(GUESSER)}


@pytest.mark.parametrize("folder", sorted(p for p in run.TASKS.iterdir() if p.is_dir()), ids=lambda p: p.name)
def test_every_task_has_a_prompt_and_a_check_that_fails_on_the_untouched_project(tmp_path, folder):
    root = tmp_path / "project"
    shutil.copytree(folder / "project", root)

    assert (folder / "prompt.md").read_text().strip()
    assert not run._check(folder, root)
