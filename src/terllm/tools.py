"""The agent's tools: read a file and search the working folder, never outside it.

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
"""

from fnmatch import fnmatch
from itertools import islice
from pathlib import Path

from langchain.agents.middleware import FilesystemFileSearchMiddleware
from langchain_core.tools import BaseTool, StructuredTool, tool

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


def folder_tools(root: Path) -> list[BaseTool]:
    """`read_file`, `glob_search` and `grep_search` over `root` only."""
    search = FilesystemFileSearchMiddleware(root_path=str(root), use_ripgrep=False)
    return [_read_file(search.root_path), *(_trimmed(tool, search.root_path) for tool in search.tools)]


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
