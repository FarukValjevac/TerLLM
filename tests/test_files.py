import os

import pytest

from terllm import files
from terllm.files import write_atomic


def test_writes_the_text_and_creates_the_folder(tmp_path):
    path = tmp_path / "folder" / "state.json"

    write_atomic(path, "{}")
    write_atomic(path, '{"new": 1}')

    assert path.read_text(encoding="utf-8") == '{"new": 1}'
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_a_crash_mid_write_keeps_the_old_file_and_removes_the_temp_file(tmp_path, monkeypatch, step):
    path = tmp_path / "state.json"
    write_atomic(path, '{"old": 1}')

    def crash(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(files.os, step, crash)
    with pytest.raises(KeyboardInterrupt):
        write_atomic(path, '{"new": 1}')

    assert path.read_text(encoding="utf-8") == '{"old": 1}'
    assert list(tmp_path.iterdir()) == [path]


def test_a_replaced_file_keeps_its_permissions_and_a_new_one_gets_the_usual_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "_UMASK", 0o027)
    script = tmp_path / "run.sh"
    script.write_text("echo old\n")
    script.chmod(0o700)

    write_atomic(script, "echo new\n")
    write_atomic(tmp_path / "new.txt", "new\n")

    assert script.stat().st_mode & 0o777 == 0o700
    assert (tmp_path / "new.txt").stat().st_mode & 0o777 == 0o640


def test_the_umask_is_read_without_changing_it():
    assert os.umask(files._UMASK) == files._UMASK


def test_a_private_file_is_readable_by_its_owner_only_even_when_it_was_not(tmp_path):
    path = tmp_path / "state.json"
    write_atomic(path, "{}", private=True)
    assert path.stat().st_mode & 0o777 == 0o600

    path.chmod(0o644)
    write_atomic(path, "{}", private=True)

    assert path.stat().st_mode & 0o777 == 0o600
