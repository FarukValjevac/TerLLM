import json
import multiprocessing
import os
from datetime import UTC, date, datetime, timedelta

import platformdirs
import pytest

from terllm.config import ModelId
from terllm.limits import Failure, FailureKind
from terllm.state import Cooldown, ModelStatus, State, provider_day, state_path

NOW = datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC)
SECOND = timedelta(seconds=1)
HYDROGEN = ModelId.parse("gemini/gemini-4-hydrogen")
FLASH = ModelId.parse("gemini/gemini-3.8-flash")
GLM = ModelId.parse("openrouter/z-ai/glm-5.3:free")
WRITES = 200


@pytest.fixture
def path(tmp_path):
    return tmp_path / "state" / "state.json"


def rate_limited(until, is_estimate=False):
    return Failure(FailureKind.RATE_LIMITED, until, is_estimate, "gemini rate limit hit")


def test_the_state_file_lives_in_the_user_state_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(platformdirs, "user_state_path", lambda *args, **kwargs: tmp_path)

    assert state_path() == tmp_path / "state.json"
    assert State().path == tmp_path / "state.json"


def test_a_missing_file_is_empty_state(path):
    state = State(path)

    assert state.cooldown(HYDROGEN, NOW) is None
    assert state.usage(HYDROGEN, NOW) == 0
    assert not path.exists()


def test_keeps_a_cooldown_until_it_expires(path):
    until = NOW + timedelta(minutes=5)
    State(path).record_failure(HYDROGEN, rate_limited(until, is_estimate=True), NOW)

    state = State(path)
    assert state.cooldown(HYDROGEN, NOW) == Cooldown(FailureKind.RATE_LIMITED, until, True)
    assert state.cooldown(HYDROGEN, until - SECOND) is not None
    assert state.cooldown(HYDROGEN, until) is None
    assert state.cooldown(FLASH, NOW) is None


def test_the_state_file_is_private(path):
    State(path).record_failure(HYDROGEN, rate_limited(NOW + SECOND), NOW)

    assert path.stat().st_mode & 0o777 == 0o600


def test_a_new_failure_replaces_the_cooldown(path):
    state = State(path)
    state.record_failure(GLM, rate_limited(NOW + timedelta(hours=1)), NOW)
    gone = Failure(FailureKind.MODEL_GONE, NOW + timedelta(hours=24), False, "openrouter no longer serves this model")

    state.record_failure(GLM, gone, NOW)

    assert state.cooldown(GLM, NOW) == Cooldown(FailureKind.MODEL_GONE, NOW + timedelta(hours=24), False)


@pytest.mark.parametrize("kind", [FailureKind.KEY_OR_ACCOUNT, FailureKind.REQUEST_AT_FAULT])
def test_a_failure_without_a_cooldown_time_is_not_kept(path, kind):
    State(path).record_failure(HYDROGEN, Failure(kind, None, False, "skipping"), NOW)

    assert State(path).cooldown(HYDROGEN, NOW) is None
    assert not path.exists()


def test_expired_cooldowns_and_old_usage_are_dropped_on_write(path):
    state = State(path)
    state.record_failure(HYDROGEN, rate_limited(NOW + SECOND), NOW)
    state.record_request(GLM, NOW)
    later = NOW + timedelta(days=1)

    state.record_request(FLASH, later)

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "cooldowns": {},
        "usage": {str(FLASH): {"day": "2026-12-15", "requests": 1}},
    }


def test_counts_requests_per_model(path):
    state = State(path)

    assert [state.record_request(HYDROGEN, NOW) for _ in range(3)] == [1, 2, 3]
    state.record_request(GLM, NOW)

    assert state.usage(HYDROGEN, NOW) == 3
    assert state.usage(GLM, NOW) == 1
    assert state.usage(FLASH, NOW) == 0


def test_status_gives_each_models_cooldown_and_usage_in_order_without_writing(path):
    state = State(path)
    state.record_failure(HYDROGEN, rate_limited(NOW + SECOND, is_estimate=True), NOW)
    state.record_request(HYDROGEN, NOW)
    state.record_request(GLM, NOW)
    written = (path.read_bytes(), path.stat().st_mtime_ns)

    assert state.status([GLM, HYDROGEN, FLASH], NOW) == [
        ModelStatus(GLM, None, 1),
        ModelStatus(HYDROGEN, Cooldown(FailureKind.RATE_LIMITED, NOW + SECOND, True), 1),
        ModelStatus(FLASH, None, 0),
    ]
    assert state.status([HYDROGEN], NOW + SECOND) == [ModelStatus(HYDROGEN, None, 1)]
    assert (path.read_bytes(), path.stat().st_mtime_ns) == written


# Gemini's day starts at midnight Pacific: 08:00 UTC in winter (PST), 07:00 UTC in summer (PDT). 2026-03-08 is the
# day clocks move forward, so it ends at 07:00 UTC on 2026-03-09.
@pytest.mark.parametrize(
    ("model", "midnight", "day"),
    [
        (HYDROGEN, datetime(2026, 12, 14, 8, tzinfo=UTC), date(2026, 12, 14)),
        (HYDROGEN, datetime(2026, 7, 14, 7, tzinfo=UTC), date(2026, 7, 14)),
        (HYDROGEN, datetime(2026, 3, 8, 8, tzinfo=UTC), date(2026, 3, 8)),
        (HYDROGEN, datetime(2026, 3, 9, 7, tzinfo=UTC), date(2026, 3, 9)),
        (HYDROGEN, datetime(2026, 11, 2, 8, tzinfo=UTC), date(2026, 11, 2)),
        (GLM, datetime(2026, 12, 15, 0, tzinfo=UTC), date(2026, 12, 15)),
        (GLM, datetime(2026, 7, 15, 0, tzinfo=UTC), date(2026, 7, 15)),
    ],
)
def test_usage_resets_at_the_providers_midnight(path, model, midnight, day):
    state = State(path)
    state.record_request(model, midnight - SECOND)
    state.record_request(model, midnight - SECOND)

    assert provider_day(model.provider, midnight - SECOND) == day - timedelta(days=1)
    assert provider_day(model.provider, midnight) == day
    assert state.usage(model, midnight - SECOND) == 2
    assert state.usage(model, midnight) == 0
    assert state.record_request(model, midnight) == 1


@pytest.mark.parametrize(
    ("model", "utc_midnight"),
    [(HYDROGEN, datetime(2026, 12, 15, 0, tzinfo=UTC)), (GLM, datetime(2026, 12, 15, 8, tzinfo=UTC))],
)
def test_usage_does_not_reset_at_the_other_providers_midnight(path, model, utc_midnight):
    state = State(path)
    state.record_request(model, utc_midnight - SECOND)

    assert state.usage(model, utc_midnight) == 1


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        "\udcff",
        '{"cooldowns": {}}',
        '{"cooldowns": {"gemini/x": {"kind": "bored", "until": "2026-12-14T13:00:00+00:00", "is_estimate": false}},'
        ' "usage": {}}',
        '{"cooldowns": {"gemini/x": {"kind": "transient", "until": "2026-12-14T13:00:00", "is_estimate": false}},'
        ' "usage": {}}',
        '{"cooldowns": {}, "usage": {"nobody/x": {"day": "2026-12-14", "requests": 1}}}',
        '{"cooldowns": {}, "usage": {"gemini/x": {"day": "2026-12-14", "requests": "1"}}}',
        '{"cooldowns": {"gemini/x": {"kind": "transient", "until": "2026-12-14T13:00:00+00:00", "is_estimate": "yes"}},'
        ' "usage": {}}',
        '{"cooldowns": {}, "usage": {"gemini/x": {"day": "2026-12-14", "requests": true}}}',
        '{"cooldowns": [], "usage": {}}',
    ],
)
def test_a_corrupt_file_counts_as_empty_and_is_replaced_on_write(path, content):
    path.parent.mkdir()
    path.write_text(content, encoding="utf-8", errors="surrogateescape")
    state = State(path)

    assert state.usage(ModelId.parse("gemini/x"), NOW) == 0
    assert state.cooldown(ModelId.parse("gemini/x"), NOW) is None
    assert state.record_request(HYDROGEN, NOW) == 1
    assert State(path).usage(HYDROGEN, NOW) == 1


def test_an_unreadable_file_counts_as_empty(path):
    path.mkdir(parents=True)  # a folder where the file should be: reading raises IsADirectoryError, an OSError
    state = State(path)

    assert state.usage(HYDROGEN, NOW) == 0
    assert state.cooldown(HYDROGEN, NOW) is None


def test_a_failed_write_raises_and_keeps_the_file(path, monkeypatch):
    state = State(path)
    state.record_request(HYDROGEN, NOW)

    def fail(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        state.record_request(HYDROGEN, NOW)
    monkeypatch.undo()

    assert state.usage(HYDROGEN, NOW) == 1
    assert sorted(p.name for p in path.parent.iterdir()) == ["state.json", "state.json.lock"]


def _count_requests(path, times, start):
    state = State(path)
    start.wait()
    for _ in range(times):
        state.record_request(GLM, NOW)


def _crash_while_writing(path):
    def crash(source, target):
        os._exit(1)

    os.replace = crash
    State(path).record_request(GLM, NOW)


@pytest.fixture
def spawn():
    return multiprocessing.get_context("spawn")


def test_two_processes_writing_at_once_lose_no_update(path, spawn):
    State(path).record_request(GLM, NOW)
    start = spawn.Barrier(2, timeout=30)
    writers = [spawn.Process(target=_count_requests, args=(path, WRITES, start), daemon=True) for _ in range(2)]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join(timeout=60)

    assert [writer.exitcode for writer in writers] == [0, 0]
    assert State(path).usage(GLM, NOW) == 1 + 2 * WRITES


def test_a_process_killed_mid_write_leaves_the_file_readable(path, spawn):
    State(path).record_request(GLM, NOW)
    writer = spawn.Process(target=_crash_while_writing, args=(path,), daemon=True)
    writer.start()
    writer.join(timeout=60)

    assert writer.exitcode == 1
    state = State(path)
    assert state.usage(GLM, NOW) == 1
    assert state.record_request(GLM, NOW) == 2
