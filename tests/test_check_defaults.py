import json
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest

from terllm.catalog import URL
from terllm.check_defaults import check

RECORDED = json.loads((Path(__file__).parent / "fixtures" / "models_dev_api.json").read_text(encoding="utf-8"))
NOW = datetime(2026, 12, 14, tzinfo=UTC)
IDS = ("gemini/gemini-4-hydrogen", "openrouter/z-ai/glm-5.3:free")


def test_ids_are_checked_against_the_provider_catalogue(serve, capsys):
    server = serve(httpx2.Response(200, json=RECORDED))

    assert check(server.client, NOW, IDS) == 0
    assert "All 2 model IDs are listed" in capsys.readouterr().out
    assert [(request.method, str(request.url)) for request in server.requests] == [("GET", URL)]
    assert "authorization" not in server.requests[0].headers


def test_reports_every_missing_id_including_paid_openrouter_model(serve, capsys):
    recorded = json.loads(json.dumps(RECORDED))
    recorded["openrouter"]["models"]["z-ai/glm-5.3"] = {}
    server = serve(httpx2.Response(200, json=recorded))
    missing = ["gemini/no-such-model", "openrouter/no-such/model:free", "openrouter/z-ai/glm-5.3"]

    assert check(server.client, NOW, [*IDS, *missing]) == 1
    assert capsys.readouterr().out.splitlines()[1:] == [f"  {model}" for model in missing]


@pytest.mark.parametrize(
    "failure",
    [httpx2.ConnectError("offline"), httpx2.Response(503), httpx2.Response(200, text="not json")],
)
def test_fetch_failure_fails_without_claiming_models_are_missing(serve, capsys, failure):
    server = serve(failure)

    assert check(server.client, NOW, IDS) == 1
    assert "Could not fetch the live catalogue" in capsys.readouterr().out
