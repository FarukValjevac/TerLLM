import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "maintainer-approval.sh"
HEAD = "a" * 40
OLD = "b" * 40


def review(login, state, sha=HEAD):
    return {"user": {"login": login}, "state": state, "commit_id": sha}


def run(tmp_path, author, reviews):
    fake_gh = tmp_path / "gh"
    fake_gh.write_text(f"#!/bin/sh\ncat <<'JSON'\n{json.dumps(reviews)}\nJSON\n")
    fake_gh.chmod(fake_gh.stat().st_mode | stat.S_IEXEC)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "REPO": "FarukValjevac/TerLLM",
        "PR": "1",
        "AUTHOR": author,
        "HEAD_SHA": HEAD,
        "MAINTAINER": "FarukValjevac",
    }
    return subprocess.run([str(SCRIPT)], env=env, capture_output=True, text=True).returncode


@pytest.mark.parametrize(
    ("author", "reviews", "passes"),
    [
        ("FarukValjevac", [], True),
        ("contributor", [review("FarukValjevac", "APPROVED")], True),
        ("contributor", [review("Subhadip-Paul2006", "APPROVED")], False),
        ("contributor", [review("FarukValjevac", "APPROVED", sha=OLD)], False),
        ("contributor", [review("FarukValjevac", "APPROVED"), review("FarukValjevac", "CHANGES_REQUESTED")], False),
        ("contributor", [review("FarukValjevac", "APPROVED"), review("FarukValjevac", "COMMENTED")], True),
        ("Subhadip-Paul2006", [review("Subhadip-Paul2006", "APPROVED")], False),
        ("contributor", [], False),
    ],
    ids=[
        "by the lead maintainer",
        "lead maintainer approved the head",
        "only the co-maintainer approved",
        "approval of an older commit",
        "changes requested after approval",
        "comment after approval",
        "co-maintainer's own pull request",
        "no reviews",
    ],
)
def test_maintainer_approval(tmp_path, author, reviews, passes):
    assert (run(tmp_path, author, reviews) == 0) is passes
