"""Tests of the Multi camera API against temp dirs and a fake pipeline.

The server runs in a thread on a free port; analyses go through the real
job queue and runner subprocess in --fake mode (standard library only).
One test runs the real classifier (classify_curling) against a stub
OpenAI-compatible server when requests and pydantic are importable.

    python -m pytest api/tests        # from services/llm-video/
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import pytest

from api.config import Settings
from api.pipeline_runner import TINY_JPEG
from api.server import make_server


if TYPE_CHECKING:
    from collections.abc import Iterator


FFMPEG = shutil.which("ffmpeg")
HAS_CLASSIFIER_DEPS = all(
    importlib.util.find_spec(m) is not None for m in ("requests", "pydantic")
)
SECRET = "sk-test-SECRET-0123456789"


class Client:
    """A tiny HTTP client for one test server."""

    def __init__(self, port: int) -> None:
        self.port = port

    def req(
        self,
        method: str,
        path: str,
        body: bytes | dict | None = None,
        headers: dict[str, str] | None = None,
        *,
        csd: bool = True,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = dict(headers or {})
        if csd and method == "POST":
            h["X-CSD"] = "1"
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        try:
            conn.request(method, "/" + path, body=data, headers=h)
            r = conn.getresponse()
            payload = r.read()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, payload
        finally:
            conn.close()

    def json(
        self, method: str, path: str, body: bytes | dict | None = None
    ) -> tuple[int, dict]:
        status, _h, payload = self.req(method, path, body)
        return status, json.loads(payload or b"null")

    def wait_job(self, vid: str, timeout: float = 60.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            _s, job = self.json("GET", f"job?v={vid}")
            if job["state"] not in ("queued", "running"):
                return job
            time.sleep(0.1)
        pytest.fail(f"job of {vid} did not finish in {timeout} s")


@pytest.fixture(scope="module")
def video_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 50 s synthetic H.264 video (skips without ffmpeg)."""
    if FFMPEG is None:
        pytest.skip("ffmpeg is not installed")
    out = tmp_path_factory.mktemp("src") / "game.mp4"
    subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=5",
            "-t",
            "50",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
    )
    return out


def _start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    fake: bool = True,
    env: dict[str, str] | None = None,
) -> Iterator[Client]:
    values = {
        "CSD_MEDIA_DIR": str(tmp_path / "media"),
        "CSD_RUNS_DIR": str(tmp_path / "runs"),
        "CSD_FAKE_DELAY": "0.01",
        "CSD_LLM_BACKEND": "openai",
        "CSD_LLM_MODE": "sheet",
        "OPENAI_API_KEY": "",
        "GEMINI_API_KEY": "",
        **(env or {}),
    }
    for k, v in values.items():
        monkeypatch.setenv(k, v)
    settings = Settings.from_env(fake=fake)
    server, app = make_server(settings, "127.0.0.1", 0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield Client(server.server_address[1])
    finally:
        app.jobs.shutdown()
        server.shutdown()
        server.server_close()


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Client]:
    """A fake-pipeline server on temp dirs."""
    yield from _start(monkeypatch, tmp_path)


@pytest.fixture
def slow_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Client]:
    """A fake-pipeline server slow enough to cancel."""
    yield from _start(monkeypatch, tmp_path, env={"CSD_FAKE_DELAY": "0.4"})


def upload(c: Client, path: Path, name: str) -> tuple[int, dict]:
    return c.json("POST", f"upload?name={name}", path.read_bytes())


def analysed(c: Client, video: Path, name: str = "game.mp4") -> str:
    status, doc = upload(c, video, name)
    assert status == 200, doc
    vid = doc["id"]
    status, job = c.json("POST", f"analyze?v={vid}", {})
    assert status == 200, job
    job = c.wait_job(vid)
    assert job["state"] == "done", job
    return vid


# --------------------------------------------------------------------------- #


def test_health_fake_is_explicit(client: Client) -> None:
    status, h = client.json("GET", "health")
    assert status == 200
    assert h["service"] == "llm-video"
    assert h["mode"] == "multi"
    assert h["ready"] is True
    assert h["fake"] is True
    assert any("Fake pipeline" in p for p in h["problems"])
    assert isinstance(h["version"], str)
    assert h["defaults"]["mode"] == "sheet"


def test_fake_is_not_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CSD_FAKE_PIPELINE", raising=False)
    monkeypatch.setattr("api.config.load_env_file", lambda _p: {})
    assert Settings.from_env().fake is False


def test_health_names_a_missing_interpreter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, video_file: Path
) -> None:
    for c in _start(
        monkeypatch,
        tmp_path,
        fake=False,
        env={
            "CSD_PIPELINE_PYTHON": str(tmp_path / "no-python"),
            "CSD_LLM_ENDPOINT": "http://127.0.0.1:9/v1",
        },
    ):
        _s, h = c.json("GET", "health")
        assert h["ready"] is False
        text = " ".join(h["problems"])
        assert "Python was not found" in text
        assert "No vision model answers" in text
        assert not any("Fake" in p for p in h["problems"])
        _s, doc = upload(c, video_file, "game.mp4")
        status, err = c.json("POST", f"analyze?v={doc['id']}", {})
        assert status == 409
        assert "not found" in err["error"]


def test_upload_ids_and_duplicates(client: Client, video_file: Path) -> None:
    size = video_file.stat().st_size
    assert upload(client, video_file, "My%20Game!.mp4") == (
        200,
        {"id": "My_Game", "name": "My Game!.mp4", "size": size},
    )
    _s, second = upload(client, video_file, "My%20Game!.mp4")
    assert second["id"] == "My_Game_2"
    _s, third = upload(client, video_file, "MY_GAME.MP4")
    assert third["id"] == "MY_GAME_3"  # taken ignoring case
    _s, odd = upload(client, video_file, "---.mov")
    assert odd["id"] == "video"
    long_name = "a" * 80 + ".mkv"
    _s, longer = upload(client, video_file, long_name)
    assert longer["id"] == "a" * 60


def test_upload_refusals(client: Client, tmp_path: Path) -> None:
    status, err = client.json("POST", "upload?name=notes.txt", b"hello")
    assert status == 415
    assert "error" in err
    status, err = client.json("POST", "upload?name=empty.mp4", b"")
    assert status == 400
    if shutil.which("ffprobe"):
        status, err = client.json("POST", "upload?name=junk.mp4", b"x" * 99)
        assert status == 415
        assert "not a readable video" in err["error"]
    _s, videos = client.json("GET", "videos")
    assert videos["videos"] == []


def test_post_without_x_csd_is_refused(
    client: Client, video_file: Path
) -> None:
    _s, doc = upload(client, video_file, "game.mp4")
    vid = doc["id"]
    for path, body in (
        ("upload?name=x.mp4", b"abc"),
        (f"analyze?v={vid}", b"{}"),
        (f"cancel?v={vid}", b""),
        (f"label?v={vid}", b"{}"),
    ):
        status, _h, payload = client.req("POST", path, body, csd=False)
        assert status == 403, path
        assert "X-CSD" in json.loads(payload)["error"]
    status, _h, _p = client.req(
        "POST",
        f"analyze?v={vid}",
        b"{}",
        {"Sec-Fetch-Site": "cross-site"},
    )
    assert status == 403


def test_videos_before_and_after_analysis(
    client: Client, video_file: Path
) -> None:
    _s, doc = upload(client, video_file, "game.mp4")
    _s, listing = client.json("GET", "videos")
    (v,) = listing["videos"]
    assert v["id"] == doc["id"]
    assert v["name"] == "game.mp4"
    assert v["size"] == video_file.stat().st_size
    assert v["duration_s"] == pytest.approx(50, abs=0.5)
    assert v["status"] == "uploaded"
    assert v["count"] is None
    assert v["job"] is None
    status, _r = client.json("GET", f"results?v={doc['id']}")
    assert status == 404
    _s, job = client.json("GET", f"job?v={doc['id']}")
    assert job == {"state": "none"}
    status, _r = client.json("GET", "results?v=nope")
    assert status == 404


def test_analyze_job_results(
    client: Client, video_file: Path, tmp_path: Path
) -> None:
    vid = analysed(client, video_file)
    _s, job = client.json("GET", f"job?v={vid}")
    assert [s["state"] for s in job["steps"]] == ["done"] * 8
    assert all(s["progress"] == 1.0 for s in job["steps"])
    assert job["result"]["count"] >= 1
    assert job["error"] is None
    assert isinstance(job["log"], list)

    status, res = client.json("GET", f"results?v={vid}")
    assert status == 200
    assert res["id"] == vid
    assert res["mode"] == "multi"
    assert res["duration_s"] == pytest.approx(50, abs=0.5)
    events = res["events"]
    assert [e["idx"] for e in events] == list(range(len(events)))
    assert [e["time_s"] for e in events] == sorted(e["time_s"] for e in events)
    kinds = {e["kind"] for e in events}
    assert kinds <= {"throw", "clip"}
    assert "throw" in kinds

    # times are the clip set's source_frames on the SOURCE timeline
    run_dir = tmp_path / "runs" / res["summary"]["run_dir"]
    manifest = json.loads(
        (run_dir / "cut_clips_final" / "manifest.json").read_text()
    )
    fps = manifest["config"]["fps"]
    by_clip = {w["clip"]: w for w in manifest["windows"]}
    for e in events:
        w = by_clip[e["detail"]["clip"]]
        assert e["time_s"] == pytest.approx((w["source_frames"][0] - 1) / fps)
        assert e["end_s"] == pytest.approx(w["source_frames"][-1] / fps)
        assert e["detail"]["sheet"] == (
            f"sheet?v={vid}&clip={e['detail']['clip']}"
        )
        assert e["detail"]["reason"]
        assert "cut_time_s" in e["detail"]["cut"]
        if e["kind"] == "throw":
            assert 0 <= e["confidence"] <= 1
    summ = res["summary"]
    assert summ["n_throws"] == sum(1 for e in events if e["kind"] == "throw")
    assert summ["n_clips"] == len(events)
    assert summ["fake"] is True
    assert summ["model"]
    assert res["links"][0]["href"] == f"raw?v={vid}"

    _s, listing = client.json("GET", "videos")
    (v,) = listing["videos"]
    assert v["status"] == "analysed"
    assert v["count"] == summ["n_throws"]
    assert v["job"]["state"] == "done"

    status, raw = client.json("GET", f"raw?v={vid}")
    assert status == 200
    assert raw["results"]


def test_sheet_images(client: Client, video_file: Path) -> None:
    vid = analysed(client, video_file)
    _s, res = client.json("GET", f"results?v={vid}")
    clip = res["events"][0]["detail"]["clip"]
    status, h, body = client.req("GET", f"sheet?v={vid}&clip={clip}")
    assert status == 200
    assert h["content-type"] == "image/jpeg"
    assert body[:2] == b"\xff\xd8"
    for bad in ("c_999", "..%2F..%2Frun_info", "a/b"):
        status, _h, _b = client.req("GET", f"sheet?v={vid}&clip={bad}")
        assert status == 404, bad


def test_video_range_and_head(client: Client, video_file: Path) -> None:
    _s, doc = upload(client, video_file, "game.mp4")
    vid = doc["id"]
    size = video_file.stat().st_size
    data = video_file.read_bytes()

    status, h, body = client.req("HEAD", f"video?v={vid}")
    assert status == 200
    assert int(h["content-length"]) == size
    assert h["accept-ranges"] == "bytes"
    assert h["content-type"] == "video/mp4"
    assert body == b""

    status, h, body = client.req(
        "GET", f"video?v={vid}", headers={"Range": "bytes=10-19"}
    )
    assert status == 206
    assert h["content-range"] == f"bytes 10-19/{size}"
    assert body == data[10:20]

    status, h, body = client.req(
        "GET", f"video?v={vid}", headers={"Range": "bytes=-5"}
    )
    assert status == 206
    assert body == data[-5:]

    status, h, body = client.req(
        "GET", f"video?v={vid}", headers={"Range": f"bytes={size - 3}-"}
    )
    assert status == 206
    assert body == data[-3:]

    status, h, _b = client.req(
        "GET", f"video?v={vid}", headers={"Range": f"bytes={size}-"}
    )
    assert status == 416
    assert h["content-range"] == f"bytes */{size}"

    status, _h, body = client.req("GET", f"video?v={vid}")
    assert status == 200
    assert body == data

    status, _h, _b = client.req("HEAD", "video?v=missing")
    assert status == 404


def test_cancel(slow_client: Client, video_file: Path) -> None:
    c = slow_client
    _s, doc = upload(c, video_file, "game.mp4")
    vid = doc["id"]
    status, job = c.json("POST", f"analyze?v={vid}", {})
    assert status == 200
    assert job["state"] in ("queued", "running")
    status, again = c.json("POST", f"analyze?v={vid}", {})
    assert status == 409
    assert "already" in again["error"]
    time.sleep(0.6)
    status, job = c.json("POST", f"cancel?v={vid}")
    assert status == 200
    assert job["cancel_requested"] is True
    job = c.wait_job(vid, timeout=20)
    assert job["state"] == "cancelled"
    assert not any(s["state"] == "running" for s in job["steps"])
    _s, listing = c.json("GET", "videos")
    assert listing["videos"][0]["status"] != "analysing"
    # nothing to cancel: answers the (finished) job
    status, job = c.json("POST", f"cancel?v={vid}")
    assert status == 200
    assert job["state"] == "cancelled"


def test_delete(slow_client: Client, video_file: Path) -> None:
    c = slow_client
    _s, doc = upload(c, video_file, "game.mp4")
    vid = doc["id"]
    status, _job = c.json("POST", f"analyze?v={vid}", {})
    assert status == 200
    status, err = c.json("POST", f"delete?v={vid}")
    assert status == 409
    assert "being analysed" in err["error"]
    time.sleep(0.6)
    c.json("POST", f"cancel?v={vid}")
    assert c.wait_job(vid, timeout=20)["state"] == "cancelled"
    status, out = c.json("POST", f"delete?v={vid}")
    assert status == 200, out
    assert out["id"] == vid
    assert out["trash"].startswith(f".trash/{vid}-")
    assert f"media/{vid}.mp4" in out["moved"]
    assert any(m.startswith("runs/") for m in out["moved"])
    _s, listing = c.json("GET", "videos")
    assert listing["videos"] == []
    status, _err = c.json("GET", f"job?v={vid}")
    assert status == 404
    status, _err = c.json("POST", f"delete?v={vid}")
    assert status == 404


def test_bad_options(client: Client, video_file: Path) -> None:
    _s, doc = upload(client, video_file, "game.mp4")
    vid = doc["id"]
    for body in (
        {"mode": "video"},
        {"mode": "nope"},
        {"backend": "other"},
        {"concurrency": 0},
        {"fps": "x"},
        {"endpoint": "ftp://x"},
        {"thinking": "maybe"},
    ):
        status, err = client.json("POST", f"analyze?v={vid}", body)
        assert status == 400, body
        assert err["error"]
    status, _e = client.json("POST", "analyze?v=missing", {})
    assert status == 404
    status, _e = client.json("POST", f"analyze?v={vid}", b"[1, 2]")
    assert status == 400


def test_label_override_and_restore(
    client: Client, video_file: Path
) -> None:
    vid = analysed(client, video_file)
    _s, res = client.json("GET", f"results?v={vid}")
    first = res["events"][0]
    clip = first["detail"]["clip"]
    flipped = first["kind"] != "throw"
    status, res2 = client.json(
        "POST", f"label?v={vid}", {"clip": clip, "verdict": flipped}
    )
    assert status == 200
    ev = next(e for e in res2["events"] if e["detail"]["clip"] == clip)
    assert ev["kind"] == ("throw" if flipped else "clip")
    assert ev["detail"]["overridden"] is True
    assert ev["confidence"] is None
    assert res2["summary"]["n_overridden"] == 1
    status, res3 = client.json(
        "POST", f"label?v={vid}", {"clip": clip, "verdict": None}
    )
    ev = next(e for e in res3["events"] if e["detail"]["clip"] == clip)
    assert ev["kind"] == first["kind"]
    assert ev["detail"]["overridden"] is False
    status, _e = client.json(
        "POST", f"label?v={vid}", {"clip": "c_999", "verdict": True}
    )
    assert status == 404
    status, _e = client.json(
        "POST", f"label?v={vid}", {"clip": clip, "verdict": "yes"}
    )
    assert status == 400


def test_reanalysis_reuses_the_clip_set(
    client: Client, video_file: Path, tmp_path: Path
) -> None:
    vid = analysed(client, video_file)
    status, _j = client.json(
        "POST", f"analyze?v={vid}", {"model": "second-model"}
    )
    assert status == 200
    job = client.wait_job(vid)
    assert job["state"] == "done"
    assert all(s.get("note") == "reused" for s in job["steps"][:-1])
    _s, res = client.json("GET", f"results?v={vid}")
    assert res["summary"]["model"] == "second-model"
    assert len(list((tmp_path / "runs").iterdir())) == 1
    # reuse: false cuts the video again into a new run
    client.json("POST", f"analyze?v={vid}", {"reuse": False})
    assert client.wait_job(vid)["state"] == "done"
    assert len(list((tmp_path / "runs").iterdir())) == 2


def test_typed_api_key_is_never_stored(
    client: Client, video_file: Path, tmp_path: Path
) -> None:
    _s, doc = upload(client, video_file, "game.mp4")
    vid = doc["id"]
    status, job = client.json(
        "POST", f"analyze?v={vid}", {"api_key": SECRET}
    )
    assert status == 200
    assert job["options"]["api_key_given"] is True
    job = client.wait_job(vid)
    assert SECRET not in json.dumps(job)
    for p in tmp_path.rglob("*"):
        if p.is_file() and p.suffix == ".json":
            assert SECRET not in p.read_text(), p
    _s, raw = client.json("GET", f"raw?v={vid}")
    assert SECRET not in json.dumps(raw)


# --------------------------------------------------------------------------- #
# The real classifier against a stub OpenAI-compatible server
# --------------------------------------------------------------------------- #


class _StubLLM(BaseHTTPRequestHandler):
    auth: ClassVar[list[str]] = []
    posts: ClassVar[int] = 0

    def do_GET(self) -> None:
        self._send({"data": [{"id": "stub-vlm"}]})

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        type(self).posts += 1
        type(self).auth.append(self.headers.get("Authorization", ""))
        throw = b"image_url" in body and type(self).posts % 2 == 1
        answer = {
            "is_curling_throw": throw,
            "confidence": 0.9,
            "reason": "stub reason",
            "description": "stub description",
        }
        self._send(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(answer)},
                    }
                ]
            }
        )

    def _send(self, doc: dict) -> None:
        data = json.dumps(doc).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Quiet."""


def _prepared_run(runs: Path, media_video: Path) -> Path:
    """A run dir whose clip set is already built (frames + sheets)."""
    run = runs / f"{media_video.stem}_20260101_000000"
    clip_set = run / "cut_clips_final"
    windows = []
    for i, start in enumerate((3, 21, 37), 1):
        d = clip_set / f"c_{i:03d}"
        d.mkdir(parents=True)
        for j in range(1, 4):
            (d / f"frame_{j:04d}.jpg").write_bytes(TINY_JPEG)
        (d / "sheet.jpg").write_bytes(TINY_JPEG)
        windows.append(
            {
                "clip": d.name,
                "cut_time_s": start + 0.5,
                "source": "cut",
                "source_frames": list(range(start * 2 + 1, start * 2 + 21)),
            }
        )
    (clip_set / "manifest.json").write_text(
        json.dumps({"config": {"fps": 2}, "windows": windows})
    )
    (run / "run_info.json").write_text(
        json.dumps(
            {
                "source_video": str(media_video),
                "clip_length": 10,
                "n_clips": 5,
                "created_at": "2026-01-01T00:00:00+00:00",
            }
        )
    )
    return run


@pytest.mark.skipif(
    not HAS_CLASSIFIER_DEPS, reason="requests/pydantic not installed"
)
def test_real_classifier_on_a_prepared_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, video_file: Path
) -> None:
    _StubLLM.auth = []
    _StubLLM.posts = 0
    stub = ThreadingHTTPServer(("127.0.0.1", 0), _StubLLM)
    threading.Thread(target=stub.serve_forever, daemon=True).start()
    endpoint = f"http://127.0.0.1:{stub.server_address[1]}/v1"
    try:
        for c in _start(
            monkeypatch,
            tmp_path,
            fake=False,
            env={
                "CSD_PIPELINE_PYTHON": sys.executable,
                "CSD_LLM_ENDPOINT": endpoint,
                "CSD_LLM_MODE": "frames",
            },
        ):
            _s, h = c.json("GET", "health")
            assert h["backends"]["openai"]["reachable"] is True
            assert h["backends"]["openai"]["models"] == ["stub-vlm"]
            _s, doc = upload(c, video_file, "game.mp4")
            vid = doc["id"]
            _prepared_run(tmp_path / "runs", tmp_path / "media" / "game.mp4")
            status, job = c.json(
                "POST",
                f"analyze?v={vid}",
                {"model": "stub-vlm", "concurrency": 2, "api_key": SECRET},
            )
            assert status == 200, job
            job = c.wait_job(vid)
            assert job["state"] == "done", job
            assert job["steps"][0]["note"] == "reused"
            assert _StubLLM.posts == 3
            assert _StubLLM.auth == [f"Bearer {SECRET}"] * 3
            assert SECRET not in json.dumps(job)

            _s, res = c.json("GET", f"results?v={vid}")
            assert res["summary"]["model"] == "stub-vlm"
            assert res["summary"]["backend"] == "openai"
            assert res["summary"]["fake"] is False
            assert [e["time_s"] for e in res["events"]] == [3.0, 21.0, 37.0]
            assert [e["end_s"] for e in res["events"]] == [13.0, 31.0, 47.0]
            assert all(
                e["detail"]["reason"] == "stub reason" for e in res["events"]
            )
            assert res["summary"]["n_throws"] == 2
            results = list((tmp_path / "runs").rglob("results_*.json"))
            assert len(results) == 1
            for p in (tmp_path / "runs").rglob("*.json"):
                assert SECRET not in p.read_text()
    finally:
        stub.shutdown()
        stub.server_close()
