"""Cooldowns and usage per model, kept in `state.json` in the user state folder so every TerLLM process shares them.

A cooldown is the failure class, the time until which the model is not used, and whether that time is an estimate.
A failure without a cooldown time (a refused key, a request at fault) is about one run or one request and is not kept.
Usage is the number of requests per model in the current provider day: Gemini's day starts at midnight Pacific time,
OpenRouter's at midnight UTC.

Every change reads, changes and writes the file inside a file lock, so two processes never lose each other's update,
and writes it atomically, so a crash never leaves a broken file. Reads take no lock: they see the old file or the new
one. Expired cooldowns and usage from an earlier day are ignored when read and dropped on the next write. A missing or
unreadable file counts as empty, because the state is only an optimisation; a file that cannot be written raises
`OSError`. The file holds model IDs, failure classes, times and counts only: no keys, prompts or responses.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

import platformdirs
from filelock import FileLock

from terllm.config import ModelId
from terllm.files import write_atomic
from terllm.limits import Failure, FailureKind

DAY_ZONES: dict[str, tzinfo] = {"gemini": ZoneInfo("America/Los_Angeles"), "openrouter": UTC}


def state_path() -> Path:
    return platformdirs.user_state_path("terllm") / "state.json"


def provider_day(provider: str, now: datetime) -> date:
    """The provider's calendar day that `now` falls on; its usage counts reset when it changes."""
    return now.astimezone(DAY_ZONES[provider]).date()


@dataclass(frozen=True)
class Cooldown:
    kind: FailureKind
    until: datetime
    is_estimate: bool


@dataclass(frozen=True)
class ModelStatus:
    model: ModelId
    cooldown: Cooldown | None
    requests_today: int


@dataclass(frozen=True)
class _Usage:
    day: date
    requests: int


@dataclass
class _Data:
    cooldowns: dict[str, Cooldown]
    usage: dict[str, _Usage]

    def prune(self, now: datetime) -> None:
        self.cooldowns = {model: c for model, c in self.cooldowns.items() if c.until > now}
        self.usage = {
            model: u for model, u in self.usage.items() if u.day == provider_day(ModelId.parse(model).provider, now)
        }

    def dumps(self) -> str:
        cooldowns = {
            model: {"kind": c.kind.value, "until": c.until.isoformat(), "is_estimate": c.is_estimate}
            for model, c in self.cooldowns.items()
        }
        usage = {model: {"day": u.day.isoformat(), "requests": u.requests} for model, u in self.usage.items()}
        return json.dumps({"cooldowns": cooldowns, "usage": usage}, indent=2)


def _time(text: str) -> datetime:
    time = datetime.fromisoformat(text)
    if time.tzinfo is None:
        raise ValueError("naive time")
    return time


def _typed[T](value: object, kind: type[T]) -> T:
    if type(value) is not kind:
        raise ValueError(f"expected {kind.__name__}")
    return value


def _parse(text: str) -> _Data:
    raw = json.loads(text)
    cooldowns = {
        str(ModelId.parse(model)): Cooldown(FailureKind(c["kind"]), _time(c["until"]), _typed(c["is_estimate"], bool))
        for model, c in raw["cooldowns"].items()
    }
    usage = {
        str(ModelId.parse(model)): _Usage(date.fromisoformat(u["day"]), _typed(u["requests"], int))
        for model, u in raw["usage"].items()
    }
    return _Data(cooldowns, usage)


class State:
    """The shared state file; `now` is the injected, timezone-aware clock."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or state_path()
        self._lock = FileLock(self.path.with_name(self.path.name + ".lock"))

    def _read(self) -> _Data:
        try:
            return _parse(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return _Data({}, {})

    @contextmanager
    def _change(self, now: datetime) -> Iterator[_Data]:
        """Read, change and write the file while holding the lock."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            data = self._read()
            yield data
            data.prune(now)
            write_atomic(self.path, data.dumps(), private=True)

    def record_failure(self, model: ModelId, failure: Failure, now: datetime) -> None:
        """Keep the failure's cooldown; a failure without a cooldown time changes nothing."""
        if failure.cooldown_until is None:
            return
        with self._change(now) as data:
            data.cooldowns[str(model)] = Cooldown(failure.kind, failure.cooldown_until, failure.is_estimate)

    def cooldown(self, model: ModelId, now: datetime) -> Cooldown | None:
        """The model's cooldown, or None when it has none or it has expired."""
        return self._cooldown(self._read(), model, now)

    def record_request(self, model: ModelId, now: datetime) -> int:
        """Count one request in the model's current provider day; returns the new count."""
        with self._change(now) as data:
            requests = self._usage(data, model, now) + 1
            data.usage[str(model)] = _Usage(provider_day(model.provider, now), requests)
        return requests

    def usage(self, model: ModelId, now: datetime) -> int:
        """The requests sent to the model in its current provider day."""
        return self._usage(self._read(), model, now)

    def status(self, models: list[ModelId], now: datetime) -> list[ModelStatus]:
        """Each model's cooldown and usage from one read of the file, in the given order; writes nothing."""
        data = self._read()
        return [ModelStatus(m, self._cooldown(data, m, now), self._usage(data, m, now)) for m in models]

    @staticmethod
    def _cooldown(data: _Data, model: ModelId, now: datetime) -> Cooldown | None:
        cooldown = data.cooldowns.get(str(model))
        return cooldown if cooldown and cooldown.until > now else None

    @staticmethod
    def _usage(data: _Data, model: ModelId, now: datetime) -> int:
        usage = data.usage.get(str(model))
        return usage.requests if usage and usage.day == provider_day(model.provider, now) else 0
