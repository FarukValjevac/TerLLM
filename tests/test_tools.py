import pytest

from terllm.tools import MAX_LINE_CHARS, MAX_LINES, MAX_RESULTS, FolderTools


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
    return {tool.name: tool for tool in FolderTools(root).tools}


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
        ("~/.ssh/id_rsa", "Not found: ~/.ssh/id_rsa"),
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
