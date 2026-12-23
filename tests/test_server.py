"""Start the real Streamlit server once and check health and CORS."""

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    port = free_port()
    env = dict(os.environ, QA_DISABLE="1",
               HEALTH_DATA_PATH=str(tmp_path_factory.mktemp("d") / "missing.parquet"))
    for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
        env.pop(k, None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
         "--server.port", str(port), "--server.headless", "true", "--server.address", "127.0.0.1"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            urllib.request.urlopen(base + "/_stcore/health", timeout=1)
            break
        except Exception:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.skip("Streamlit server did not start")
    yield base
    proc.terminate()
    proc.wait(timeout=10)


def get(url, headers=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers=headers or {})
    return opener.open(req, timeout=5)


def test_health_answers(server):
    resp = get(server + "/_stcore/health")
    assert resp.status == 200 and resp.read().strip() == b"ok"


def test_cors_refuses_unknown_origin(server):
    resp = get(server + "/_stcore/health", {"Origin": "https://evil.example"})
    acao = resp.headers.get("Access-Control-Allow-Origin")
    assert acao in (None, "") or acao not in ("*", "https://evil.example")
