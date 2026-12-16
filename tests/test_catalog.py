import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import httpx2
import pytest

from terllm import files
from terllm.catalog import URL, Catalog, ModelInfo, load_catalog
from terllm.config import ModelId

RECORDED = json.loads((Path(__file__).parent / "fixtures" / "models_dev_api.json").read_text(encoding="utf-8"))
CATALOGUE = {key: RECORDED[key] for key in ("google", "openrouter")}
MORNING = datetime(2026, 12, 14, 0, 0, 1, tzinfo=UTC)
NIGHT = datetime(2026, 12, 14, 23, 59, 59, tzinfo=UTC)
NEXT_DAY = datetime(2026, 12, 15, 0, 0, 0, tzinfo=UTC)
HYDROGEN = ModelId.parse("gemini/gemini-4-hydrogen")
GLM = ModelId.parse("openrouter/z-ai/glm-5.3:free")


@pytest.fixture
def path(tmp_path):
    return tmp_path / "cache" / "models.dev.json"


def test_fetches_the_catalogue_and_caches_only_terllm_providers(serve, path):
    server = serve(httpx2.Response(200, json=RECORDED))

    catalog = load_catalog(server.client, MORNING, path)

    assert [(request.method, str(request.url)) for request in server.requests] == [("GET", URL)]

    assert "anthropic" in RECORDED
    assert catalog.data == CATALOGUE
    assert catalog.fetched_at == MORNING
    assert catalog.lookup(HYDROGEN) == ModelInfo(1048576, 65536, True)
    assert json.loads(path.read_text(encoding="utf-8")) == {"fetched_at": MORNING.isoformat(), "data": CATALOGUE}
    assert [p.name for p in path.parent.iterdir()] == [path.name]
    assert path.stat().st_mode & 0o777 == 0o600


def test_a_second_call_on_the_same_utc_day_reads_the_cache(serve, path):
    server = serve(httpx2.Response(200, json=CATALOGUE))

    load_catalog(server.client, MORNING, path)
    catalog = load_catalog(server.client, NIGHT, path)

    assert len(server.requests) == 1
    assert catalog.fetched_at == MORNING
    assert catalog.lookup(GLM) == ModelInfo(1048576, 131072, True)


def test_the_first_call_after_midnight_utc_fetches_again(serve, path):
    newer = json.loads(json.dumps(CATALOGUE))
    newer["google"]["models"]["gemini-4-hydrogen"]["limit"]["output"] = 1
    server = serve(httpx2.Response(200, json=CATALOGUE), httpx2.Response(200, json=newer))

    load_catalog(server.client, NIGHT, path)
    catalog = load_catalog(server.client, NEXT_DAY, path)

    assert len(server.requests) == 2
    assert catalog.lookup(HYDROGEN).output == 1
    assert json.loads(path.read_text(encoding="utf-8"))["fetched_at"] == NEXT_DAY.isoformat()


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.ConnectError("offline"),
        httpx2.ReadTimeout("slow"),
        httpx2.Response(503),
        httpx2.Response(200, text="<html>not json</html>"),
        httpx2.Response(200, json=["not", "an", "object"]),
    ],
)
def test_a_failed_fetch_falls_back_to_an_old_cache(serve, path, failure):
    server = serve(httpx2.Response(200, json=CATALOGUE), failure)
    load_catalog(server.client, NIGHT, path)

    catalog = load_catalog(server.client, NEXT_DAY, path)

    assert catalog.lookup(HYDROGEN) == ModelInfo(1048576, 65536, True)
    assert catalog.fetched_at == NIGHT
    assert json.loads(path.read_text(encoding="utf-8"))["fetched_at"] == NIGHT.isoformat()


def test_offline_without_a_cache_every_model_is_unknown(serve, path):
    server = serve(httpx2.ConnectError("offline"))

    catalog = load_catalog(server.client, MORNING, path)

    assert catalog.lookup(HYDROGEN) is None
    assert catalog.lookup(GLM) is None
    assert catalog.fetched_at is None
    assert not path.exists()


def test_a_cache_folder_that_cannot_be_created_still_gives_the_catalogue(serve, tmp_path):
    (tmp_path / "cache").write_text("a file, not a folder", encoding="utf-8")
    server = serve(httpx2.Response(200, json=CATALOGUE))

    catalog = load_catalog(server.client, MORNING, tmp_path / "cache" / "models.dev.json")

    assert catalog.lookup(HYDROGEN) == ModelInfo(1048576, 65536, True)


def test_a_failed_replace_removes_the_temp_file(serve, path, monkeypatch):
    def fail(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(files.os, "replace", fail)
    server = serve(httpx2.Response(200, json=CATALOGUE))

    catalog = load_catalog(server.client, MORNING, path)

    assert catalog.lookup(GLM) == ModelInfo(1048576, 131072, True)
    assert list(path.parent.iterdir()) == []


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        '{"data": {}}',
        '{"fetched_at": "yesterday", "data": {}}',
        '{"fetched_at": "2026-12-14T00:00:00", "data": {}}',
        '{"fetched_at": "2026-12-14T00:00:00+00:00", "data": []}',
    ],
)
def test_a_corrupt_cache_counts_as_no_cache(serve, path, content):
    path.parent.mkdir()
    path.write_text(content, encoding="utf-8")
    server = serve(httpx2.Response(200, json=CATALOGUE))

    catalog = load_catalog(server.client, MORNING, path)

    assert len(server.requests) == 1
    assert catalog.lookup(HYDROGEN) is not None


def test_a_corrupt_cache_while_offline_gives_unknown(serve, path):
    path.parent.mkdir()
    path.write_bytes(b"\xff\xfe")
    server = serve(httpx2.ConnectError("offline"))

    assert load_catalog(server.client, MORNING, path).lookup(HYDROGEN) is None


@pytest.mark.parametrize(
    ("model", "info"),
    [
        ("gemini/gemini-3.8-flash", ModelInfo(1048576, 65536, True)),
        ("gemini/gemini-embedding-001", ModelInfo(2048, 1, False)),
        ("openrouter/nvidia/nemotron-3-ultra-550b-a55b:free", ModelInfo(1000000, 65536, True)),
        ("openrouter/google/gemma-4-31b-it:free", ModelInfo(262144, 32768, True)),
        ("gemini/gemma-4-31b-it:free", None),
        ("openrouter/gemini-4-hydrogen", None),
        ("openrouter/z-ai/glm-5.3", None),
        ("gemini/no-such-model", None),
    ],
)
def test_lookup_by_terllm_model_id(model, info):
    assert Catalog(CATALOGUE).lookup(ModelId.parse(model)) == info


@pytest.mark.parametrize(
    ("entry", "info"),
    [
        ({}, ModelInfo(None, None, None)),
        ({"limit": {"context": 1000}}, ModelInfo(1000, None, None)),
        ({"limit": "big", "tool_call": "yes"}, ModelInfo(None, None, None)),
        ({"limit": {"context": True, "output": 1.5}, "tool_call": False}, ModelInfo(None, None, False)),
    ],
)
def test_a_missing_or_odd_field_is_none(entry, info):
    catalog = Catalog({"google": {"models": {"m": entry}}})

    assert catalog.lookup(ModelId("gemini", "m")) == info


@pytest.mark.parametrize("data", [{}, {"google": []}, {"google": {"models": []}}, {"google": {"models": {"m": 1}}}])
def test_a_catalogue_of_an_unexpected_shape_gives_unknown(data):
    assert Catalog(data).lookup(ModelId("gemini", "m")) is None


@pytest.mark.parametrize(
    ("fetched_at", "stale"),
    [
        (MORNING, False),
        (NIGHT, False),
        (datetime(2026, 12, 13, 23, 59, 59, tzinfo=UTC), True),
        (datetime(2026, 12, 14, 1, 0, tzinfo=timezone(timedelta(hours=2))), True),
        (datetime(2026, 12, 13, 20, 0, tzinfo=timezone(timedelta(hours=-5))), False),
        (None, True),
    ],
)
def test_a_catalogue_is_stale_when_fetched_before_today_utc(fetched_at, stale):
    assert Catalog({}, fetched_at).is_stale(NIGHT) is stale
