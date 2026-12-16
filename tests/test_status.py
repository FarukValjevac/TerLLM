import json
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import platformdirs
import pytest
from typer.testing import CliRunner

from terllm import cli, report
from terllm.cli import app

runner = CliRunner()

BEFORE = datetime(2026, 12, 14, 12, 30, tzinfo=UTC)
AFTER = datetime(2026, 12, 14, 13, 0, 1, tzinfo=UTC)
# 19:00 on 14 December in Pacific time: still Gemini's day, already OpenRouter's next day.
NEXT_UTC_DAY = datetime(2026, 12, 15, 3, tzinfo=UTC)
MODELS = ["gemini/gemini-x", "openrouter/vendor/model:free", "gemini/gemini-y"]
SAMPLE_STATE = {
    "cooldowns": {
        "gemini/gemini-x": {"kind": "rate limited", "until": "2026-12-14T13:00:00+00:00", "is_estimate": True},
        "openrouter/vendor/model:free": {
            "kind": "model gone",
            "until": "2026-12-15T12:00:00+00:00",
            "is_estimate": False,
        },
    },
    "usage": {
        "gemini/gemini-x": {"day": "2026-12-14", "requests": 7},
        "openrouter/vendor/model:free": {"day": "2026-12-14", "requests": 3},
    },
}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Config and state in `tmp_path` with a sample state file; building an HTTP client fails the test."""
    for name in ("user_config_path", "user_state_path", "user_cache_path"):
        monkeypatch.setattr(platformdirs, name, lambda *args, **kwargs: tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"priority": MODELS}))
    (tmp_path / "state.json").write_text(json.dumps(SAMPLE_STATE))

    def no_network():
        raise AssertionError("status must not build an HTTP client")

    monkeypatch.setattr(cli, "http_client", no_network)
    return tmp_path


def status(monkeypatch, now, *args, zone=None):
    monkeypatch.setattr(cli, "_clock", lambda: now)
    monkeypatch.setattr(report, "local_zone", lambda: zone)
    return runner.invoke(app, ["status", *args])


def cells(result):
    """The table's cells, split on the two or more spaces between columns."""
    return [[cell.strip() for cell in line.split("  ") if cell.strip()] for line in result.stdout.splitlines()]


def test_shows_each_model_in_priority_order(folder, monkeypatch):
    result = status(monkeypatch, BEFORE)

    assert result.exit_code == 0
    assert result.stderr == ""
    assert cells(result) == [
        ["MODEL", "STATUS", "UNTIL", "FAILURE", "REQUESTS TODAY"],
        ["gemini/gemini-x", "limited", "2026-12-14 13:00:00 UTC (estimated)", "rate limited", "7"],
        ["openrouter/vendor/model:free", "limited", "2026-12-15 12:00:00 UTC", "model gone", "3"],
        ["gemini/gemini-y", "available", "-", "-", "0"],
    ]


def test_shows_times_in_the_local_zone(folder, monkeypatch):
    result = status(monkeypatch, BEFORE, zone=ZoneInfo("Europe/Berlin"))

    assert result.exit_code == 0
    assert cells(result)[1][2] == "2026-12-14 14:00:00 CET (estimated)"
    assert cells(result)[2][2] == "2026-12-15 13:00:00 CET"


def test_an_expired_cooldown_shows_as_available_without_writing_the_state_file(folder, monkeypatch):
    state_file = folder / "state.json"
    before = (state_file.read_bytes(), state_file.stat().st_mtime_ns)

    limited = status(monkeypatch, BEFORE)
    expired = status(monkeypatch, AFTER)

    assert cells(limited)[1][:2] == ["gemini/gemini-x", "limited"]
    assert cells(expired)[1] == ["gemini/gemini-x", "available", "-", "-", "7"]
    assert cells(expired)[2][:2] == ["openrouter/vendor/model:free", "limited"]
    assert (state_file.read_bytes(), state_file.stat().st_mtime_ns) == before
    assert sorted(path.name for path in folder.iterdir()) == ["config.json", "state.json"]


def test_requests_today_count_per_provider_day(folder, monkeypatch):
    result = status(monkeypatch, NEXT_UTC_DAY)

    assert [row[-1] for row in cells(result)[1:]] == ["7", "0", "0"]


def test_json_gives_the_same_data_with_utc_times(folder, monkeypatch):
    result = status(monkeypatch, AFTER, "--json", zone=ZoneInfo("Europe/Berlin"))

    assert result.exit_code == 0
    assert json.loads(result.stdout) == [
        {
            "model": "gemini/gemini-x",
            "available": True,
            "until": None,
            "is_estimate": None,
            "failure": None,
            "requests_today": 7,
        },
        {
            "model": "openrouter/vendor/model:free",
            "available": False,
            "until": "2026-12-15T12:00:00+00:00",
            "is_estimate": False,
            "failure": "model gone",
            "requests_today": 3,
        },
        {
            "model": "gemini/gemini-y",
            "available": True,
            "until": None,
            "is_estimate": None,
            "failure": None,
            "requests_today": 0,
        },
    ]


def test_without_a_state_file_every_model_is_available_and_no_file_is_made(folder, monkeypatch):
    (folder / "state.json").unlink()

    result = status(monkeypatch, BEFORE)

    assert result.exit_code == 0
    assert [row[1:] for row in cells(result)[1:]] == [["available", "-", "-", "0"]] * 3
    assert sorted(path.name for path in folder.iterdir()) == ["config.json"]


def test_an_invalid_config_exits_1(folder, monkeypatch):
    (folder / "config.json").write_text("{")

    result = status(monkeypatch, BEFORE)

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "is not valid JSON" in result.stderr
