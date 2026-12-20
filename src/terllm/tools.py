"""The agent's tools: read and search the working folder, never outside it, and change it after approval.

`folder_tools` gives `read_file` of our own and the `glob_search` (files by name) and `grep_search` (files by text)
tools of LangChain's `FilesystemFileSearchMiddleware`, wrapped. Paths are relative to the working folder; a leading
`/` means the working folder, as in the search results. A path is allowed only when it resolves, following symlinks,
to the folder or below it: `..`, absolute paths elsewhere and symlinks that point out are refused. The search tools
apply the same rule themselves.

Free tiers may train on prompts, so files whose names look secret (`SECRETS`, and `.git/config`, whose remote URL can
hold a token) are refused by `read_file` and left out of every search result, also when reached through a symlink.
This is a mitigation, not a guarantee: a secret in any other file is read like the rest. Templates such as
`.env.example` stay readable.

Search results also never show anything inside `SKIPPED` (version control, virtual environments, dependencies,
caches) and stop after `MAX_RESULTS` lines; `read_file` can still open a file there when asked by path. Output lines
are cut after `MAX_LINE_CHARS` characters and `read_file` returns at most `MAX_LINES` lines, refusing binary files.
Every problem comes back to the agent as the tool's answer, so the run goes on.

`change_tools` gives `edit_file` and `shell`, which change things; the agent gets them only where the user approves
each call. `edit_file` replaces one exact piece of text, found exactly once, or creates a new file; it follows the
same path and secret rules as `read_file` and writes atomically. `shell` runs one command with `/bin/sh` in the
working folder, with stdin closed, without the provider key variables (`keys.ENV_VARS`) and stopped after
`SHELL_TIMEOUT` seconds; its output is redacted and keeps the last `MAX_LINES` lines, cut like `read_file`'s. The
working folder is only where a command starts, not a sandbox: it runs with the user's rights and can reach anything
they can, which is why every command needs a yes. A command that times out or is interrupted is killed with every
process it started. LangChain's `ShellToolMiddleware` is not used: it feeds every command to one persistent shell
on its stdin, so stdin cannot be closed and a `cd` carries over to the next command.
"""

import os
import signal
import subprocess
from contextlib import suppress
from fnmatch import fnmatch
from itertools import islice
from pathlib import Path

from langchain.agents.middleware import FilesystemFileSearchMiddleware
from langchain_core.tools import BaseTool, StructuredTool, tool

from terllm.files import write_atomic
from terllm.keys import ENV_VARS, redact

SKIPPED = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox"}
)
SECRETS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "credentials*",
    "*.p12",
    "*.pfx",
)
TEMPLATES = (".env.example", ".env.sample")
MAX_RESULTS = 200
MAX_LINES = 500
MAX_LINE_CHARS = 2000
SHELL_TIMEOUT = 120
STOP_WAIT = 5


def folder_tools(root: Path) -> list[BaseTool]:
    """`read_file`, `glob_search` and `grep_search` over `root` only."""
    search = FilesystemFileSearchMiddleware(root_path=str(root), use_ripgrep=False)
    return [_read_file(search.root_path), *(_trimmed(tool, search.root_path) for tool in search.tools)]


def change_tools(root: Path) -> list[BaseTool]:
    """`edit_file` and `shell` in `root`; give them to an agent only behind an approval for every call."""
    root = root.resolve()
    return [_edit_file(root), _shell(root)]


def _inside(root: Path, path: str) -> Path | None:
    """The resolved `path` under `root` (already resolved), or None when it leads outside or is no path at all."""
    try:
        candidate = (root / path.lstrip("/")).resolve()
    except ValueError:
        return None
    return candidate if candidate.is_relative_to(root) else None


def _secret(file: Path) -> bool:
    """Whether a resolved file looks like it holds a secret."""
    if file.name in TEMPLATES:
        return False
    return any(fnmatch(file.name, pattern) for pattern in SECRETS) or file.parts[-2:] == (".git", "config")


def _read_file(root: Path) -> BaseTool:
    @tool(parse_docstring=True)
    def read_file(path: str, start: int = 1, lines: int = MAX_LINES) -> str:
        """Read a text file of the working folder, with line numbers.

        Args:
            path: The file, relative to the working folder (`src/app.py` or `/src/app.py`).
            start: The first line to show, counting from 1.
            lines: How many lines to show, at most 500.
        """
        file = _inside(root, path)
        if file is None:
            return f"Refused: {path} is not inside the working folder."
        if _secret(file):
            return f"Refused: {path} may hold secrets."
        if not file.exists():
            return f"Not found: {path}"
        if not file.is_file():
            return f"Not a file: {path}"
        try:
            with file.open("rb") as binary:
                if b"\0" in binary.read(8192):
                    return f"Not shown: {path} is a binary file."
            with file.open(encoding="utf-8", errors="replace") as text:
                first = max(start, 1)
                count = min(max(lines, 1), MAX_LINES)
                shown = list(islice(text, first - 1, first - 1 + count))
                rest = sum(1 for _ in text)
        except OSError as error:
            return f"Cannot read {path}: {error.strerror}"
        if not shown:
            return f"{path} has no line {first}."
        numbered = [f"{first + offset:>6}\t{_cut_line(line.rstrip('\n'))}" for offset, line in enumerate(shown)]
        if rest:
            numbered.append(f"... cut: {rest} more lines, read on from line {first + len(shown)}")
        return "\n".join(numbered)

    return read_file


def _cut_line(line: str) -> str:
    if len(line) <= MAX_LINE_CHARS:
        return line
    return f"{line[:MAX_LINE_CHARS]} ... cut: {len(line) - MAX_LINE_CHARS} more characters"


def _trimmed(search: BaseTool, root: Path) -> BaseTool:
    """`search` without results in `SKIPPED` or secret files, with cut lines and at most `MAX_RESULTS` of them."""

    def shown(line: str) -> bool:
        path = line.split(":", 1)[0]
        file = _inside(root, path)
        return SKIPPED.isdisjoint(path.split("/")) and file is not None and not _secret(file)

    def run(**arguments: object) -> str:
        answer = search.invoke(arguments)
        if not answer.startswith("/"):
            return answer
        kept = [_cut_line(line) for line in answer.splitlines() if shown(line)]
        if not kept:
            return "No results outside the skipped folders (.git, .venv, node_modules, caches) and secret files."
        if len(kept) > MAX_RESULTS:
            return "\n".join([*kept[:MAX_RESULTS], f"... cut: {len(kept) - MAX_RESULTS} more results"])
        return "\n".join(kept)

    return StructuredTool.from_function(
        run, name=search.name, description=search.description, args_schema=search.args_schema
    )


def _edit_file(root: Path) -> BaseTool:
    @tool(parse_docstring=True)
    def edit_file(path: str, old: str, new: str) -> str:
        """Replace one exact piece of text in a file of the working folder, or create a new file.

        Args:
            path: The file, relative to the working folder (`src/app.py` or `/src/app.py`).
            old: The exact text to replace, with its whitespace, found exactly once in the file; empty to create a
                new file.
            new: The text to put in its place, or the whole content of the new file.
        """
        file = _inside(root, path)
        if file is None:
            return f"Refused: {path} is not inside the working folder."
        if _secret(file):
            return f"Refused: {path} may hold secrets."
        if not old:
            if file.exists():
                return f"Refused: {path} exists. Give the exact text to replace."
            return _write(file, path, new, f"Created {path}.")
        if not file.exists():
            return f"Not found: {path}"
        if not file.is_file():
            return f"Not a file: {path}"
        try:
            data = file.read_bytes()
        except OSError as error:
            return f"Cannot read {path}: {error.strerror}"
        if b"\0" in data:
            return f"Refused: {path} is a binary file."
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return f"Refused: {path} is not UTF-8 text."
        found = text.count(old)
        if found == 0:
            return f"Not changed: the old text is not in {path}. Read the file again and copy the text exactly."
        if found > 1:
            return (
                f"Not changed: the old text is in {path} {found} times. "
                "Include more of the lines around it so it is found once."
            )
        return _write(file, path, text.replace(old, new, 1), f"Edited {path}.")

    return edit_file


def _write(file: Path, path: str, text: str, done: str) -> str:
    try:
        write_atomic(file, text)
    except OSError as error:
        return f"Cannot write {path}: {error.strerror}"
    return done


def _shell(root: Path) -> BaseTool:
    @tool(parse_docstring=True)
    def shell(command: str) -> str:
        """Run a shell command in the working folder and get its output and exit code.

        It runs with `/bin/sh`, without input, and is stopped when it runs too long.

        Args:
            command: The command, such as `uv run pytest -q`.
        """
        environment = {name: value for name, value in os.environ.items() if name not in ENV_VARS.values()}
        with subprocess.Popen(
            command,
            shell=True,
            cwd=root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        ) as process:
            try:
                output, _ = process.communicate(timeout=SHELL_TIMEOUT)
            except subprocess.TimeoutExpired:
                output = _stop(process)
                return redact(f"{_tail(output)}\nStopped: the command ran longer than {SHELL_TIMEOUT} seconds.")
            except BaseException:
                _stop(process)
                raise
        return redact(f"{_tail(output)}\nExit code: {process.returncode}")

    return shell


def _stop(process: subprocess.Popen[str]) -> str:
    """Kill the command with every process it started and return its output so far.

    The command runs in a session of its own, so Ctrl-C never reaches it: this is how it ends when TerLLM stops
    waiting for it. A process that left the session can still hold the output pipe open; after `STOP_WAIT` seconds
    the pipe is closed and whatever it held is lost.
    """
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    try:
        output, _ = process.communicate(timeout=STOP_WAIT)
    except subprocess.TimeoutExpired:
        assert process.stdout  # the command is started with stdout=PIPE
        process.stdout.close()
        process.wait()
        return ""
    return output


def _tail(output: str) -> str:
    """The last `MAX_LINES` lines of `output`, each cut like `read_file`'s, with a marker for the lines left out."""
    lines = output.splitlines()
    shown = [_cut_line(line) for line in lines[-MAX_LINES:]]
    if len(lines) > MAX_LINES:
        shown.insert(0, f"... cut: {len(lines) - MAX_LINES} earlier lines")
    return "\n".join(shown) or "(no output)"
