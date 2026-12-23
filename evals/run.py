"""Score models on the coding tasks in `evals/tasks/` and write `evals/results.json`.

Run by hand with real keys, never in CI: `uv run python evals/run.py [provider/model ...]`, the configured models
without arguments. Each model is scored on its own, pinned, so there is no failover.

A task is a folder with `prompt.md`, the files the agent works on in `project/` and a hidden `test_check.py`. The
project is copied to a temporary folder, the agent works there with every change approved, then `test_check.py` is
copied in and run with pytest; the task passes when it does. Results per model: tasks passed, successful model calls
and seconds, merged into the results already in the file.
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

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from terllm import agent, keys
from terllm.catalog import Catalog, load_catalog
from terllm.config import ConfigError, ModelId, load_config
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
    """Score each of `models` on every task in `tasks` and merge the scores into `results`; returns all of them."""
    scores = json.loads(results.read_text()) if results.exists() else {}
    folders = sorted(path for path in tasks.iterdir() if path.is_dir())
    for model in models:
        passed, calls = 0, []
        start = timer()
        for task in folders:
            notify(f"{model}: {task.name}")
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
                        approve=lambda requests: [True] * len(requests),
                    )
                except (agent.CallLimitReached, NoModelAvailable) as error:
                    notify(str(error))
                passed += _check(task, root)
        scores[str(model)] = {
            "passed": passed,
            "tasks": len(folders),
            "model_calls": len(calls),
            "seconds": round(timer() - start, 1),
        }
    write_atomic(results, json.dumps(scores, indent=2) + "\n")
    return scores


def _check(task: Path, root: Path) -> bool:
    """Whether the task's check passes in its copy `root`; the copy replaces any check the agent wrote."""
    shutil.copy(task / "test_check.py", root)
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_check.py"]
    try:
        return subprocess.run(command, cwd=root, capture_output=True, timeout=CHECK_TIMEOUT).returncode == 0
    except subprocess.TimeoutExpired:
        return False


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


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, ConfigError, keys.KeysError) as error:
        _notify(str(error))
        sys.exit(1)
