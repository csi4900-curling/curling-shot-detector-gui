"""Starts the single camera service on a free port, against a temporary data directory."""
from functools import partial
from http.server import ThreadingHTTPServer
import http.client
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import pytest

ROOT = Path(__file__).resolve().parents[2]  # services/gamestate
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.server import Handler  # noqa: E402
from api.service import GameStateService  # noqa: E402

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not installed")


class Client:
    def __init__(self, port):
        self.port = port

    def request(self, method, path, body=None, headers=None, raw=False):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = dict(headers or {})
        data = None
        if body is not None:
            data = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode()
            h.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=data, headers=h)
        r = conn.getresponse()
        payload = r.read()
        conn.close()
        if raw:
            return r, payload
        try:
            return r.status, json.loads(payload) if payload else None
        except json.JSONDecodeError:
            return r.status, payload

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, body=None, csd=True, **kw):
        headers = kw.pop("headers", {})
        if csd:
            headers["X-CSD"] = "1"
        return self.request("POST", path, body=body if body is not None else {}, headers=headers, **kw)


def start(data, fake=True, profile=None):
    service = GameStateService(data=data, fake=fake, fake_stage_s=0.15, profile=profile)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, service=service))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, service


@pytest.fixture
def fake_server(tmp_path, monkeypatch):
    monkeypatch.setenv("CSD_QUIET", "1")
    server, service = start(tmp_path / "data", fake=True)
    yield Client(server.server_port), service
    server.shutdown()
    service.app.pool.shutdown(wait=True, cancel_futures=True)


@pytest.fixture
def real_server(tmp_path, monkeypatch):
    """The service without --fake: the pipeline's assets are not installed here."""
    monkeypatch.setenv("CSD_QUIET", "1")
    server, service = start(tmp_path / "data", fake=False)
    yield Client(server.server_port), service
    server.shutdown()
    service.app.pool.shutdown(wait=True, cancel_futures=True)


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    if not HAVE_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    path = tmp_path_factory.mktemp("media") / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=25",
                    "-t", "8", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path.read_bytes()
