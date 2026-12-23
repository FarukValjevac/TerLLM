"""Score models on the coding tasks in `evals/tasks/` and write `evals/results.json`.

Run by hand with real keys, never in CI: `uv run python evals/run.py [provider/model ...]`, the configured models
without arguments. Each model is scored on its own, pinned, so there is no failover.

A task is a folder with `prompt.md`, the files the agent works on in `project/`, a hidden `test_check.py` and a
reference fix in `solution/`. The project is copied to a temporary folder and the agent works there: every edit is
approved and every shell command refused, so nothing it writes runs unattended. Then `test_check.py` is written into
the copy and run with pytest; the task passes when it does. Results per model: tasks passed, tasks the model could not
take (`unavailable`: rate-limited or cooling down), successful model calls and seconds, merged into the file after
each model. `default_order` turns the results into the default model order, and the runner prints it to paste
into `DEFAULT_PRIORITY`.
"""

import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain.agents.middleware.human_in_the_loop import ActionRequest
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from terllm import agent, keys
from terllm.catalog import Catalog, load_catalog
from terllm.config import DEFAULT_PRIORITY, ConfigError, ModelId, load_config
from terllm.files import write_atomic
from terllm.middleware import NoModelAvailable
from terllm.models import chat_model, http_client
from terllm.state import State

TASKS = Path(__file__).parent / "tasks"
RESULTS = Path(__file__).parent / "results.json"
CHECK_TIMEOUT = 120


def run(
    models: Sequence[ModelId],
    chat_model: Callable[[ModelId], BaseChatModel],
    state: State,
    catalog: Catalog,
    clock: Callable[[], datetime],
    notify: Callable[[str], None],
    tasks: Path = TASKS,
    results: Path = RESULTS,
    timer: Callable[[], float] = time.monotonic,
) -> dict[str, dict]:
    """Score each of `models` on every task in `tasks` and merge each model's score into `results` as soon as it is
    done; returns all of them."""
    scores = json.loads(results.read_text()) if results.exists() else {}
    folders = sorted(path for path in tasks.iterdir() if path.is_dir())
    for model in models:
        passed, unavailable, calls = 0, 0, []
        start = timer()
        for task in folders:
            notify(f"{model}: {task.name}")
            # Read before the agent runs, so nothing it does can change the check.
            check = (task / "test_check.py").read_text()
            with TemporaryDirectory() as temp:
                root = Path(temp) / "project"
                shutil.copytree(task / "project", root)
                built = agent.build_agent(
                    [model],
                    chat_model,
                    state,
                    catalog,
                    clock,
                    notify,
                    root,
                    InMemorySaver(),
                    answered=calls.append,
                    can_change=True,
                )
                try:
                    agent.answer(
                        built,
                        (task / "prompt.md").read_text(),
                        {"configurable": {"thread_id": task.name}},
                        approve=_approve,
                    )
                except agent.CallLimitReached as error:
                    notify(str(error))
                except NoModelAvailable as error:
                    notify(str(error))
                    unavailable += 1
                    continue
                passed += _check(check, root)
        scores[str(model)] = {
            "passed": passed,
            "unavailable": unavailable,
            "tasks": len(folders),
            "model_calls": len(calls),
            "seconds": round(timer() - start, 1),
        }
        write_atomic(results, json.dumps(scores, indent=2) + "\n")
    return scores


def rank(scores: dict[str, dict]) -> list[str]:
    """The models in `scores`, best first: fully scored models before those with unavailable tasks (their score is
    incomplete, so it cannot be compared), then most tasks passed, then fewest model calls."""
    return sorted(
        scores,
        key=lambda model: (scores[model]["unavailable"] > 0, -scores[model]["passed"], scores[model]["model_calls"]),
    )


def default_order(scores: dict[str, dict], defaults: Sequence[str]) -> list[str]:
    """`defaults` reordered by `rank`: the ranked defaults first, then those without results in their own order.
    Exact ties keep their order in `defaults`. Scored models that are not in `defaults` are left out; adding one is a
    choice, not a ranking."""
    ranked = rank({model: scores[model] for model in defaults if model in scores})
    return ranked + [model for model in defaults if model not in scores]


def _approve(requests: list[ActionRequest]) -> list[bool]:
    """Yes to every edit, no to every shell command: the agent never runs code unattended."""
    return [request["name"] == "edit_file" for request in requests]


def _check(check: str, root: Path) -> bool:
    """Whether `check` passes as `test_check.py` in the task's copy `root`, without the keys in the environment.

    The check replaces any `test_check.py` the agent wrote. `-B` keeps a stale `.pyc` from an earlier check from
    standing in for the solved code. `-P`, `--noconftest` and an empty ini beside the copy,
    where the agent cannot write, keep the copy's own files (a `pytest.py`, a `conftest.py`, a `pytest.ini`) from
    changing how pytest runs. The ini's folder is pytest's root folder, so it must hold the copy: from an unrelated
    folder, pytest walks the whole system temp folder.
    """
    target = root / "test_check.py"
    if target.is_dir():  # the agent made a folder of that name: the check cannot run, so the task fails
        return False
    target.write_text(check)
    ini = root.parent / "pytest.ini"
    ini.write_text("")
    command = [sys.executable, "-B", "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--noconftest", "-c", ini]
    try:
        finished = subprocess.run(
            [*command, root / "test_check.py"],
            cwd=root,
            env=keys.without_keys(),
            capture_output=True,
            timeout=CHECK_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return False
    return finished.returncode == 0


def _notify(line: str) -> None:
    print(keys.shown(line), file=sys.stderr)


def main(arguments: Sequence[str]) -> None:
    models = [ModelId.parse(text) for text in arguments] or load_config().models()
    with http_client() as client:
        scores = run(
            models,
            lambda model: chat_model(model, client),
            State(),
            load_catalog(client, datetime.now(UTC)),
            lambda: datetime.now(UTC),
            _notify,
        )
    for model in models:
        _notify(f"{model}: {json.dumps(scores[str(model)])}")
    _notify(f"DEFAULT_PRIORITY: {', '.join(default_order(scores, DEFAULT_PRIORITY))}")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, ConfigError, keys.KeysError) as error:
        _notify(str(error))
        sys.exit(1)
