"""Live, uncached verification of the default model IDs for release and scheduled CI."""

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx2

from terllm.catalog import URL, load_catalog
from terllm.config import DEFAULT_PRIORITY, ModelId
from terllm.models import http_client


def check(client: httpx2.Client, now: datetime, ids: Sequence[str]) -> int:
    # Never let a local or stale cache hide an ID removed from the live catalogue.
    with TemporaryDirectory() as directory:
        catalog = load_catalog(client, now, Path(directory) / "models.json")
    if catalog.fetched_at is None:
        print(f"Could not fetch the live catalogue from {URL}.")
        return 1

    models = [ModelId.parse(text) for text in ids]
    missing = [
        model
        for model in models
        if catalog.lookup(model) is None or (model.provider == "openrouter" and not model.model.endswith(":free"))
    ]
    if missing:
        print("Missing model IDs from the Gemini and OpenRouter :free catalogue:")
        for model in missing:
            print(f"  {model}")
        return 1
    print(f"All {len(models)} model IDs are listed in the catalogue.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="*", help="Additional provider/model IDs to check alongside the defaults")
    args = parser.parse_args()
    with http_client(timeout=30) as client:
        return check(client, datetime.now(UTC), [*DEFAULT_PRIORITY, *args.model])


if __name__ == "__main__":
    raise SystemExit(main())
