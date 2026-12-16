"""The models.dev catalogue: context size, output limit and tool support per TerLLM model, cached for a day.

The catalogue is fetched at most once per UTC calendar day of the injected clock: a cache fetched earlier on the same
UTC date is used as it is, one from an earlier date is refreshed. The fetch time is stored inside the cache file, so
no file time or real clock is involved. When the fetch fails (no network, a non-2xx answer, a body that is not a JSON
object), the cache is used whatever its age; without a cache every model is unknown. A cache that cannot be read is
treated as no cache. A cache that cannot be written is skipped. Only the providers TerLLM uses are kept.
"""

import contextlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import platformdirs

from terllm.config import ModelId
from terllm.files import write_atomic

URL = "https://models.dev/api.json"
PROVIDERS = {"gemini": "google", "openrouter": "openrouter"}


@dataclass(frozen=True)
class ModelInfo:
    """What models.dev says about a model; a field it does not give is None."""

    context: int | None
    output: int | None
    tool_call: bool | None


def _number(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class Catalog:
    """The catalogue and when it was fetched from models.dev; `fetched_at` is None when there is none."""

    data: dict
    fetched_at: datetime | None = None

    def is_stale(self, now: datetime) -> bool:
        """True when the catalogue was fetched before `now`'s UTC date, or never."""
        return self.fetched_at is None or self.fetched_at.astimezone(UTC).date() < now.astimezone(UTC).date()

    def lookup(self, model: ModelId) -> ModelInfo | None:
        """The catalogue entry of a model, or None when models.dev does not list it."""
        models = _object(_object(self.data.get(PROVIDERS[model.provider])).get("models"))
        entry = models.get(model.model)
        if not isinstance(entry, dict):
            return None
        limit = _object(entry.get("limit"))
        tool_call = entry.get("tool_call")
        return ModelInfo(
            _number(limit.get("context")),
            _number(limit.get("output")),
            tool_call if isinstance(tool_call, bool) else None,
        )


def cache_path() -> Path:
    return platformdirs.user_cache_path("terllm") / "models.dev.json"


def _read_cache(path: Path) -> Catalog | None:
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
        fetched_at = datetime.fromisoformat(cache["fetched_at"])
        data = cache["data"]
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if fetched_at.tzinfo is None or not isinstance(data, dict):
        return None
    return Catalog(data, fetched_at)


def load_catalog(client: httpx2.Client, now: datetime, path: Path | None = None) -> Catalog:
    """The catalogue, from the cache when it was fetched on today's UTC date, otherwise from models.dev.

    `now` must be timezone-aware (the injected clock gives UTC).
    """
    path = path or cache_path()
    cached = _read_cache(path)
    if cached and not cached.is_stale(now):
        return cached
    try:
        response = client.get(URL)
        response.raise_for_status()
        data = response.json()
    except (httpx2.HTTPError, ValueError):
        data = None
    if not isinstance(data, dict):
        return cached or Catalog({})
    data = {key: data[key] for key in PROVIDERS.values() if key in data}
    with contextlib.suppress(OSError):
        write_atomic(path, json.dumps({"fetched_at": now.isoformat(), "data": data}), private=True)
    return Catalog(data, now)
