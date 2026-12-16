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
