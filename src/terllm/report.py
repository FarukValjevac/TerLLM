"""What `terllm models` and `terllm status` show, as text or JSON: the commands and the session print it the same way.

Tables are plain text with left-aligned columns two spaces apart, the first row the header, every cell redacted
and escaped (`keys.shown`); JSON stays the data as it is, its control characters escaped by JSON itself. Problems
that do not stop a listing (a provider that fails, an old or missing catalogue) go to `notify`, one line each.
"""

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, tzinfo

import httpx2

from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.keys import KeysError, shown
from terllm.models import BASE_URLS, ListError, list_models
from terllm.state import ModelStatus

Row = tuple[str, ...]


def table(rows: Sequence[Row]) -> str:
    """`rows` in aligned columns, every cell through `keys.shown`: a model ID comes from a provider."""
    cells = [[shown(cell) for cell in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(cells[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in cells
    )


def list_providers(client: httpx2.Client, catalog: Catalog, now: datetime, notify: Callable[[str], None]) -> list[dict]:
    """Each provider with its status (`ok`, `no key` or `failed`) and its models, joined with the catalogue."""
    providers = [_provider(provider, client, catalog, notify) for provider in BASE_URLS]
    if catalog.fetched_at is None:
        notify("The models.dev catalogue could not be loaded: context size and tool support are unknown.")
    elif catalog.is_stale(now):
        fetched_at = catalog.fetched_at.astimezone(UTC)
        notify(f"The models.dev catalogue could not be refreshed: it is from {fetched_at:%Y-%m-%d %H:%M} UTC.")
    return providers


def _provider(provider: str, client: httpx2.Client, catalog: Catalog, notify: Callable[[str], None]) -> dict:
    try:
        found = list_models(provider, client)
    except KeysError:
        return {"provider": provider, "status": "no key", "models": []}
    except ListError as error:
        notify(f"{provider}: could not list models: {error}")
        return {"provider": provider, "status": "failed", "models": []}
    return {"provider": provider, "status": "ok", "models": [_model(model, catalog) for model in found]}


def _model(model: ModelId, catalog: Catalog) -> dict:
    info = catalog.lookup(model)
    return {
        "id": str(model),
        "context": info.context if info else None,
        "tool_call": info.tool_call if info else None,
    }


def _cell(value: int | bool | None) -> str:
    if value is None:
        return "?"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def models_table(providers: list[dict]) -> str:
    rows: list[Row] = [("MODEL", "CONTEXT", "TOOLS")]
    for entry in providers:
        rows += [(model["id"], _cell(model["context"]), _cell(model["tool_call"])) for model in entry["models"]]
        if not entry["models"]:
            rows.append((entry["provider"], "no models" if entry["status"] == "ok" else entry["status"], ""))
    return table(rows)


def models_json(providers: list[dict], catalog: Catalog) -> str:
    fetched = catalog.fetched_at.isoformat() if catalog.fetched_at else None
    return json.dumps({"catalogue_fetched_at": fetched, "providers": providers}, indent=2)


def local_zone() -> tzinfo | None:
    """The zone `status` and the session show times in; None is the system's local zone. Tests replace it."""
    return None


def status_rows(statuses: list[ModelStatus]) -> list[Row]:
    """The header and one row per model; times in `local_zone()`."""
    zone = local_zone()
    return [("MODEL", "STATUS", "UNTIL", "FAILURE", "REQUESTS TODAY")] + [
        (
            str(s.model),
            "available" if s.cooldown is None else "limited",
            _until(s, zone),
            str(s.cooldown.kind) if s.cooldown else "-",
            str(s.requests_today),
        )
        for s in statuses
    ]


def status_table(statuses: list[ModelStatus]) -> str:
    return table(status_rows(statuses))


def _until(status: ModelStatus, zone: tzinfo | None) -> str:
    if status.cooldown is None:
        return "-"
    until = status.cooldown.until.astimezone(zone)
    return f"{until:%Y-%m-%d %H:%M:%S %Z}" + (" (estimated)" if status.cooldown.is_estimate else "")


def status_json(statuses: list[ModelStatus]) -> str:
    return json.dumps([_status_json(s) for s in statuses], indent=2)


def _status_json(status: ModelStatus) -> dict[str, object]:
    cooldown = status.cooldown
    return {
        "model": str(status.model),
        "available": cooldown is None,
        "until": cooldown.until.astimezone(UTC).isoformat() if cooldown else None,
        "is_estimate": cooldown.is_estimate if cooldown else None,
        "failure": str(cooldown.kind) if cooldown else None,
        "requests_today": status.requests_today,
    }
