import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from terllm import tools as tools_module
from terllm.tools import MAX_LINE_CHARS, MAX_LINES, MAX_RESULTS, change_tools, folder_tools


@pytest.fixture
def folder(tmp_path):
    """A working folder `project` next to a folder it must not reach, with symlinks pointing out of it."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("needle outside\n")
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("print('needle')\n")
    (root / "README.md").write_text("hello\n")
    (root / "link_file.txt").symlink_to(outside / "secret.txt")
    (root / "link_dir").symlink_to(outside)
    (root / "src" / "inner_link.py").symlink_to(root / "src" / "app.py")
    return root


def tools(root):
    return {tool.name: tool for tool in folder_tools(root)}


def read(root, path, **arguments):
    return tools(root)["read_file"].invoke({"path": path, **arguments})


def test_the_agent_gets_one_read_and_two_search_tools(folder):
    assert set(tools(folder)) == {"read_file", "glob_search", "grep_search"}


@pytest.mark.parametrize(
    ("path", "answer"),
    [
        ("../outside/secret.txt", "Refused: ../outside/secret.txt is not inside the working folder."),
        ("src/../../outside/secret.txt", "Refused: src/../../outside/secret.txt is not inside the working folder."),
        ("..", "Refused: .. is not inside the working folder."),
        ("link_file.txt", "Refused: link_file.txt is not inside the working folder."),
        ("link_dir/secret.txt", "Refused: link_dir/secret.txt is not inside the working folder."),
        ("link_dir", "Refused: link_dir is not inside the working folder."),
        ("bad\0name", "Refused: bad\0name is not inside the working folder."),
        ("missing.txt", "Not found: missing.txt"),
        ("/etc/passwd", "Not found: /etc/passwd"),
        ("~/.ssh/id_rsa", "Refused: ~/.ssh/id_rsa may hold secrets."),
        ("~/notes.txt", "Not found: ~/notes.txt"),
        ("", "Not a file: "),
        ("/", "Not a file: /"),
        ("src", "Not a file: src"),
    ],
)
def test_read_refuses_paths_that_are_not_files_inside_the_folder(folder, path, answer):
    assert read(folder, path) == answer


def test_read_refuses_an_absolute_path_to_a_file_outside(folder):
    secret = folder.parent / "outside" / "secret.txt"

    assert "needle" not in read(folder, str(secret))


def test_read_shows_numbered_lines_of_files_inside_including_through_inner_symlinks(folder):
    assert read(folder, "src/app.py") == "     1\tprint('needle')"
    assert read(folder, "/src/inner_link.py") == "     1\tprint('needle')"
    assert read(folder, "src/../README.md") == "     1\thello"


def test_read_cuts_a_large_file_with_a_marker(folder):
    (folder / "big.txt").write_text("".join(f"line {number}\n" for number in range(1, MAX_LINES + 51)))

    answer = read(folder, "big.txt").splitlines()

    assert len(answer) == MAX_LINES + 1
    assert answer[-2] == f"{MAX_LINES:>6}\tline {MAX_LINES}"
    assert answer[-1] == f"... cut: 50 more lines, read on from line {MAX_LINES + 1}"


def test_read_shows_a_line_range(folder):
    (folder / "big.txt").write_text("".join(f"line {number}\n" for number in range(1, 11)))

    assert (
        read(folder, "big.txt", start=4, lines=2)
        == "     4\tline 4\n     5\tline 5\n... cut: 5 more lines, read on from line 6"
    )
    assert read(folder, "big.txt", start=9) == "     9\tline 9\n    10\tline 10"
    assert read(folder, "big.txt", start=20) == "big.txt has no line 20."


def test_read_cuts_a_long_line(folder):
    (folder / "min.js").write_text("x" * (MAX_LINE_CHARS + 7))

    assert read(folder, "min.js").endswith("x ... cut: 7 more characters")


def test_read_refuses_binary_files_and_replaces_bad_text(folder):
    (folder / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\0\0\0")
    (folder / "latin.txt").write_bytes(b"caf\xe9\n")

    assert read(folder, "image.png") == "Not shown: image.png is a binary file."
    assert read(folder, "latin.txt") == "     1\tcaf�"


def test_read_reports_an_unreadable_file(folder):
    secret = folder / "locked.txt"
    secret.write_text("x")
    secret.chmod(0)

    try:
        assert read(folder, "locked.txt") == "Cannot read locked.txt: Permission denied"
    finally:
        secret.chmod(0o600)


def search(root, name, **arguments):
    return tools(root)[name].invoke(arguments)


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("glob_search", {"pattern": "../outside/*"}),
        ("glob_search", {"pattern": "**/*", "path": ".."}),
        ("glob_search", {"pattern": "*", "path": "link_dir"}),
        ("glob_search", {"pattern": "link_dir/*"}),
        ("glob_search", {"pattern": "/**/secret.txt"}),
        ("grep_search", {"pattern": "needle", "path": ".."}),
        ("grep_search", {"pattern": "needle", "path": "link_dir"}),
        ("grep_search", {"pattern": "needle", "path": "../outside"}),
    ],
)
def test_search_finds_nothing_outside_the_folder(folder, name, arguments):
    assert "secret" not in search(folder, name, **arguments)


def test_search_skips_symlinks_out_of_the_folder(folder):
    assert set(search(folder, "glob_search", pattern="**/*").splitlines()) == {
        "/README.md",
        "/src/app.py",
        "/src/inner_link.py",
    }
    assert search(folder, "grep_search", pattern="needle", output_mode="content").splitlines() == [
        "/src/app.py:1:print('needle')",
        "/src/inner_link.py:1:print('needle')",
    ]


@pytest.mark.parametrize("skipped", [".git", ".venv", "node_modules", "src/__pycache__"])
def test_search_leaves_out_skipped_folders(folder, skipped):
    (folder / skipped).mkdir()
    (folder / skipped / "needle.py").write_text("needle\n")

    assert search(folder, "glob_search", pattern="**/needle.py").startswith("No results outside the skipped folders")
    assert search(folder, "grep_search", pattern="needle", output_mode="count").splitlines() == [
        "/src/app.py:1",
        "/src/inner_link.py:1",
    ]
    assert read(folder, f"{skipped}/needle.py") == "     1\tneedle"


def test_search_cuts_long_results_with_a_marker(folder):
    for number in range(MAX_RESULTS + 3):
        (folder / f"file{number}.txt").write_text("needle\n")

    answer = search(folder, "grep_search", pattern="needle").splitlines()

    assert len(answer) == MAX_RESULTS + 1
    assert answer[-1] == "... cut: 5 more results"


def test_search_passes_on_its_own_messages(folder):
    assert search(folder, "glob_search", pattern="*.rs") == "No files found"
    assert search(folder, "grep_search", pattern="absent") == "No matches found"
    assert search(folder, "grep_search", pattern="(").startswith("Invalid regex pattern")


def test_search_cuts_long_result_lines(folder):
    (folder / "min.js").write_text("needle" + "x" * MAX_LINE_CHARS + "\n")

    answer = search(folder, "grep_search", pattern="needle", output_mode="content").splitlines()

    assert answer[0].startswith("/min.js:1:needle")
    assert answer[0].endswith(" ... cut: 16 more characters")


SECRET_FILES = [
    ".env",
    ".env.local",
    "config/.env.production",
    "server.pem",
    "tls.key",
    "id_rsa",
    "id_rsa.pub",
    "id_ed25519",
    "id_ecdsa",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "credentials.json",
    "cert.p12",
    "cert.pfx",
    ".git/config",
]


@pytest.fixture
def secrets(folder):
    for name in SECRET_FILES:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("needle TOKEN\n")
    (folder / "notes.txt").symlink_to(folder / ".env")
    (folder / ".env.example").write_text("needle TOKEN=\n")
    return folder


@pytest.mark.parametrize("path", [*SECRET_FILES, "notes.txt", "/.env", "src/../.env"])
def test_read_refuses_files_that_may_hold_secrets(secrets, path):
    assert read(secrets, path) == f"Refused: {path} may hold secrets."


def test_read_shows_secret_templates(secrets):
    assert read(secrets, ".env.example") == "     1\tneedle TOKEN="


@pytest.mark.parametrize(
    ("output_mode", "answer"),
    [
        ("files_with_matches", "/.env.example"),
        ("content", "/.env.example:1:needle TOKEN="),
        ("count", "/.env.example:1"),
    ],
)
def test_grep_never_shows_secret_files(secrets, output_mode, answer):
    assert search(secrets, "grep_search", pattern="TOKEN", output_mode=output_mode) == answer


def test_glob_never_shows_secret_files(secrets):
    assert set(search(secrets, "glob_search", pattern="**/*").splitlines()) == {
        "/.env.example",
        "/README.md",
        "/src/app.py",
        "/src/inner_link.py",
    }


def test_confinement_holds_when_the_root_is_a_symlink(folder, tmp_path):
    root = tmp_path / "root_link"
    root.symlink_to(folder)

    assert read(root, "src/app.py") == "     1\tprint('needle')"
    assert read(root, "../outside/secret.txt") == "Refused: ../outside/secret.txt is not inside the working folder."
    assert read(root, "link_file.txt") == "Refused: link_file.txt is not inside the working folder."
    assert set(search(root, "glob_search", pattern="**/*").splitlines()) == {
        "/README.md",
        "/src/app.py",
        "/src/inner_link.py",
    }
    assert "outside" not in search(root, "grep_search", pattern="needle", output_mode="content")


def edit(root, path, old, new):
    [edit_file, _] = change_tools(root)
    return edit_file.invoke({"path": path, "old": old, "new": new})


def run(root, command):
    [_, shell] = change_tools(root)
    return shell.invoke({"command": command})


def test_the_change_tools_are_an_edit_and_a_shell():
    assert [tool.name for tool in change_tools(Path("."))] == ["edit_file", "shell"]


@pytest.mark.parametrize(
    ("path", "answer"),
    [
        ("../outside/secret.txt", "Refused: ../outside/secret.txt is not inside the working folder."),
        ("link_file.txt", "Refused: link_file.txt is not inside the working folder."),
        ("link_dir/new.txt", "Refused: link_dir/new.txt is not inside the working folder."),
        ("bad\0name", "Refused: bad\0name is not inside the working folder."),
        ("missing.txt", "Not found: missing.txt"),
        ("src", "Not a file: src"),
    ],
)
def test_edit_refuses_paths_that_are_not_files_inside_the_folder(folder, path, answer):
    assert edit(folder, path, "needle", "pin") == answer
    assert (folder.parent / "outside" / "secret.txt").read_text() == "needle outside\n"
    assert sorted(path.name for path in (folder.parent / "outside").iterdir()) == ["secret.txt"]


@pytest.mark.parametrize(("path", "old"), [(".env", "needle"), ("notes.txt", "needle"), ("new/id_rsa", "")])
def test_edit_refuses_files_that_may_hold_secrets(secrets, path, old):
    assert edit(secrets, path, old, "pin") == f"Refused: {path} may hold secrets."
    assert (secrets / ".env").read_text() == "needle TOKEN\n"
    assert not (secrets / "new").exists()


def test_edit_replaces_text_found_once_through_inner_symlinks_and_keeps_line_endings(folder):
    (folder / "windows.txt").write_bytes(b"one\r\ntwo\r\n")

    assert edit(folder, "/src/inner_link.py", "'needle'", "'pin'") == "Edited /src/inner_link.py."
    assert edit(folder, "windows.txt", "two", "2") == "Edited windows.txt."
    assert (folder / "src" / "app.py").read_text() == "print('pin')\n"
    assert (folder / "src" / "inner_link.py").is_symlink()
    assert (folder / "windows.txt").read_bytes() == b"one\r\n2\r\n"


def test_edit_changes_nothing_when_the_old_text_is_missing_or_not_unique(folder):
    (folder / "twice.py").write_text("x = 1\nx = 1\n")

    assert edit(folder, "twice.py", "x = 2", "y") == (
        "Not changed: the old text is not in twice.py. Read the file again and copy the text exactly."
    )
    assert edit(folder, "twice.py", "x = 1", "y") == (
        "Not changed: the old text is in twice.py 2 times. Include more of the lines around it so it is found once."
    )
    assert (folder / "twice.py").read_text() == "x = 1\nx = 1\n"


def test_edit_refuses_binary_and_non_utf8_files(folder):
    (folder / "image.png").write_bytes(b"\x89PNG\0needle")
    (folder / "latin.txt").write_bytes(b"caf\xe9 needle\n")

    assert edit(folder, "image.png", "needle", "pin") == "Refused: image.png is a binary file."
    assert edit(folder, "latin.txt", "needle", "pin") == "Refused: latin.txt is not UTF-8 text."
    assert (folder / "latin.txt").read_bytes() == b"caf\xe9 needle\n"


def test_edit_with_empty_old_text_creates_a_new_file_but_never_overwrites(folder):
    assert edit(folder, "tests/test_app.py", "", "def test(): ...\n") == "Created tests/test_app.py."
    assert edit(folder, "README.md", "", "gone") == "Refused: README.md exists. Give the exact text to replace."
    assert (folder / "tests" / "test_app.py").read_text() == "def test(): ...\n"
    assert (folder / "README.md").read_text() == "hello\n"


def test_edit_reports_files_it_cannot_read_or_write(folder):
    (folder / "locked.txt").write_text("needle")
    (folder / "locked.txt").chmod(0)
    (folder / "src").chmod(0o500)

    try:
        assert edit(folder, "locked.txt", "needle", "pin") == "Cannot read locked.txt: Permission denied"
        assert edit(folder, "src/app.py", "needle", "pin") == "Cannot write src/app.py: Permission denied"
    finally:
        (folder / "locked.txt").chmod(0o600)
        (folder / "src").chmod(0o700)
    assert (folder / "src" / "app.py").read_text() == "print('needle')\n"


def test_shell_runs_in_the_working_folder_with_its_exit_code(folder):
    assert run(folder, "cat README.md && pwd -P") == f"hello\n{folder.resolve()}\nExit code: 0"
    assert run(folder, "echo oops >&2; exit 3") == "oops\nExit code: 3"
    assert run(folder, "true") == "(no output)\nExit code: 0"


def test_shell_gives_no_input_and_no_key_variables(folder, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key-not-real")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key-not-real")
    monkeypatch.setenv("TERLLM_TEST_VARIABLE", "kept")

    answer = run(folder, 'cat; echo "${GEMINI_API_KEY:-none} ${OPENROUTER_API_KEY:-none} $TERLLM_TEST_VARIABLE"')

    assert answer == "none none kept\nExit code: 0"


def test_shell_output_is_redacted(folder, memory_keyring):
    memory_keyring.set_password("terllm", "gemini", "stored-key-not-real")
    (folder / "leak.txt").write_text("stored-key-not-real\n")

    assert run(folder, "cat leak.txt") == "[REDACTED]\nExit code: 0"


def test_shell_keeps_the_last_lines_cut_like_read_file(folder):
    answer = run(folder, f"seq 1 {MAX_LINES + 20}; printf '%0{MAX_LINE_CHARS + 3}d\\n' 0").splitlines()

    assert answer[0] == "... cut: 21 earlier lines"
    assert answer[1] == "22"
    assert answer[-2] == f"{'0' * MAX_LINE_CHARS} ... cut: 3 more characters"
    assert answer[-1] == "Exit code: 0"
    assert len(answer) == MAX_LINES + 2


def test_shell_stops_a_command_and_its_children_at_the_timeout(folder, monkeypatch):
    monkeypatch.setattr(tools_module, "SHELL_TIMEOUT", 0.5)

    answer = run(folder, "echo started; (sleep 5; touch late) & sleep 5")

    assert answer == "started\nStopped: the command ran longer than 0.5 seconds."
    assert not (folder / "late").exists()


def test_an_interrupt_kills_the_command_and_its_children(folder, monkeypatch):
    communicate = subprocess.Popen.communicate
    waits = []

    def interrupted(process, timeout=None):
        waits.append(timeout)
        if len(waits) == 1:
            raise KeyboardInterrupt
        return communicate(process, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)

    with pytest.raises(KeyboardInterrupt):
        run(folder, "(sleep 0.3; touch late) & sleep 0.3; touch also")
    time.sleep(0.6)

    assert waits == [tools_module.SHELL_TIMEOUT, tools_module.STOP_WAIT]
    assert not (folder / "late").exists()
    assert not (folder / "also").exists()


def test_a_stopped_command_does_not_wait_for_a_process_that_left_its_session(folder, monkeypatch):
    monkeypatch.setattr(tools_module, "SHELL_TIMEOUT", 0.3)
    monkeypatch.setattr(tools_module, "STOP_WAIT", 0.3)
    escape = f"{shlex.quote(sys.executable)} -c 'import os, time; os.setsid(); time.sleep(2)'"
    started = time.monotonic()

    answer = run(folder, f"{escape} & sleep 5")

    assert answer == "(no output)\nStopped: the command ran longer than 0.3 seconds."
    assert time.monotonic() - started < 1.5
