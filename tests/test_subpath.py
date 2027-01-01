"""Tests for serving the app under a reverse-proxy subpath via BASE_PATH."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api
import config
import main


@pytest.mark.parametrize("raw,expected", [
    ("", "/"),
    ("/", "/"),
    ("pet-tagger", "/pet-tagger"),
    ("/pet-tagger", "/pet-tagger"),
    ("/pet-tagger/", "/pet-tagger"),
    (" /a/b/ ", "/a/b"),
])
def test_normalize_base_path(raw, expected):
    assert config.normalize_base_path(raw) == expected


@pytest.fixture
def root_client():
    # No "with": the lifespan (poller, embed cache) is not needed for request tests.
    return TestClient(main.app)


def test_default_root_paths_unchanged(root_client, monkeypatch):
    monkeypatch.setattr(config, "BASE_PATH", "/")
    assert root_client.get("/").status_code == 200
    assert '<meta name="base-path" content="">' in root_client.get("/").text
    assert 'href="/static/style.css?v=16"' in root_client.get("/").text
    assert root_client.get("/accuracy.html").status_code == 200
    assert root_client.get("/static/app.js?v=25").status_code == 200
    assert root_client.get("/health").status_code == 200
    cfg = root_client.get("/api/config")
    assert cfg.status_code == 200
    assert cfg.json()["base_path"] == "/"
    assert api._crop_thumb("asset-1", [1, 2, 3, 4]) == "/api/crop/asset-1?bbox=1,2,3,4"
    assert api._crop_thumb("asset-1", None) == "/api/thumb/asset-1"
    assert api._slim_asset({"id": "asset-1", "localDateTime": "2026-01-01"})["thumb"] == "/api/crop/asset-1"


def _run_subpath_checks(base_path: str, strip_prefix: bool):
    """Run assertions in a fresh interpreter so BASE_PATH is read at startup."""
    script = """
import sys
sys.path.insert(0, "tests")
import conftest  # stub heavy ML packages, as pytest does

from fastapi.testclient import TestClient
import api, main

BASE = "/immich-pet-tagger"
c = TestClient(main.app)
headers = {"X-Forwarded-Prefix": BASE}

def check(cond, msg):
    if not cond:
        raise AssertionError(msg)

r = c.get(BASE + "/")
check(r.status_code == 200, f"root: {r.status_code}")
check('<meta name="base-path" content="/immich-pet-tagger">' in r.text, "missing meta base-path")
check('href="/immich-pet-tagger/static/style.css?v=16"' in r.text, "css not prefixed")
check('href="/immich-pet-tagger/accuracy.html"' in r.text, "accuracy link not prefixed")
check('src="/immich-pet-tagger/static/app.js?v=25"' in r.text, "app.js not prefixed")
check("__BASE_PATH__" not in r.text, "placeholder left in HTML")
check('href="/static/' not in r.text and 'href="/accuracy.html"' not in r.text, "unprefixed link in HTML")

r = c.get(BASE + "/static/app.js?v=25")
check(r.status_code == 200, f"app.js: {r.status_code}")
check("fetch(BASE + path" in r.text, "api() not using BASE")
check("__BASE_PATH__" not in r.text, "placeholder left in JS")

r = c.get(BASE + "/accuracy.html")
check(r.status_code == 200, f"accuracy.html: {r.status_code}")
check('<meta name="base-path" content="/immich-pet-tagger">' in r.text, "accuracy meta missing")
check("fetch(BASE + '/api/config')" in r.text, "accuracy fetch not using BASE")
check('src="${BASE}/api/thumb/' in r.text, "accuracy thumb not using BASE")

for path in (BASE + "/api/config", BASE + "/api/status", BASE + "/health", "/health"):
    check(c.get(path).status_code == 200, f"{path}: {c.get(path).status_code}")
check(c.get(BASE + "/api/config").json()["base_path"] == BASE, "wrong base_path in /api/config")

check(api._crop_thumb("asset-1", [1, 2, 3, 4]) == BASE + "/api/crop/asset-1?bbox=1,2,3,4", "crop thumb")
check(api._crop_thumb("asset-1", None) == BASE + "/api/thumb/asset-1", "plain thumb")
check(api._slim_asset({"id": "asset-1", "localDateTime": "2026-01-01"})["thumb"] == BASE + "/api/crop/asset-1", "slim asset")
api.data.load_negatives = lambda data_dir: [{"asset_id": "asset-1", "bbox": [1, 2, 3, 4]}]
r = c.get(BASE + "/api/negatives")
check(r.status_code == 200 and r.json()["assets"][0]["thumb"] == BASE + "/api/crop/asset-1?bbox=1,2,3,4", "negatives thumb")

# CSRF protection still applies under the subpath.
check(c.post(BASE + "/api/scan/stop", headers={"Origin": "http://evil.example"}).status_code == 403, "csrf not enforced")
check(c.post(BASE + "/api/scan/stop").status_code == 200, "same-origin POST blocked")

if STRIP:
    # Proxy stripped the prefix and told us about it.
    check(c.get("/api/config", headers=headers).status_code == 200, "strip-prefix /api/config")
    check(c.get("/", headers=headers).status_code == 200, "strip-prefix /")
    check(c.get("/api/config").status_code == 404, "unprefixed route served without header")
    check(c.post("/api/scan/stop", headers={**headers, "Origin": "http://evil.example"}).status_code == 403,
          "csrf not enforced with stripped prefix")
else:
    # Pass-through proxy: the full path arrives at the app as-is.
    check(c.get("/api/config").status_code == 404, "unprefixed route served")

print("OK")
"""
    repo_root = Path(__file__).resolve().parent.parent
    env = {**os.environ, "BASE_PATH": base_path, "PYTHONPATH": str(repo_root / "app")}
    proc = subprocess.run(
        [sys.executable, "-c", f"STRIP = {strip_prefix!r}\n" + textwrap.dedent(script)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "OK" in proc.stdout


def test_subpath_pass_through_proxy():
    _run_subpath_checks("/immich-pet-tagger", strip_prefix=False)


def test_subpath_strip_prefix_proxy():
    _run_subpath_checks("/immich-pet-tagger", strip_prefix=True)
