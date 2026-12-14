import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_lock_and_release_manifest_agree_on_the_version():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    lock = next(p["version"] for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"] if p["name"] == "terllm")
    manifest = json.loads((ROOT / ".release-please-manifest.json").read_text())["."]
    assert pyproject == lock == manifest
