"""The single camera service's endpoints (apps/gui/MODES_API.md and services/gamestate/API.md)."""
import json
import time

import pytest

from api.bench import module_available
from api.ids import base_id, unique_id
from api.tests.conftest import needs_ffmpeg

LEFT = {"camera_x_m": 0, "distance_m": 15, "height_m": 5, "focal_px": 2000, "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0}
RIGHT = {**LEFT, "distance_m": 60, "height_m": 7, "focal_px": 5000}


def upload(client, data, name="Game 1.mp4"):
    from urllib.parse import quote
    return client.post("/upload?name=" + quote(name), body=data, headers={"Content-Type": "application/octet-stream"})


def calibrate(client, v, interval=(0, 8)):
    status, frame = client.post(f"/calib/frame?v={v}", {"time_s": 2.0})
    assert status == 201, frame
    panels = {"left": {"frame_id": frame["id"], "template_parameters": LEFT},
              "right": {"frame_id": frame["id"], "template_parameters": RIGHT}}
    status, preview = client.post(f"/calib/preview?v={v}", {"valid_interval_s": list(interval), "panels": panels})
    assert status == 200, preview
    assert preview["status"] == "checks_passed"
    status, record = client.post(f"/calib/confirm?v={v}",
                                 {"preview_id": preview["id"], "confirmed": True, "reviewer": "Test operator"})
    assert status == 201, record
    return frame, record


def wait_job(client, v, until=("done", "error", "cancelled"), timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status, job = client.get(f"/job?v={v}")
        assert status == 200
        if job["state"] in until:
            return job
        time.sleep(0.1)
    raise AssertionError(f"job did not reach {until}: {job}")


# ---------- ids ----------

def test_id_rule():
    assert base_id("Game 1.mp4") == "Game_1"
    assert base_id("  --weird!!name--.final.MOV") == "weird_name--_final"
    assert base_id("....mp4") == "video"
    assert base_id("a" * 80 + ".mp4") == "a" * 60
    assert base_id("dir/sub\\clip.mkv") == "clip"
    assert unique_id("Game 1.mp4", ["game_1"]) == "Game_1_2"
    assert unique_id("Game 1.mp4", ["game_1", "GAME_1_2"]) == "Game_1_3"


# ---------- health ----------

def test_health_fake(fake_server):
    client, _ = fake_server
    status, h = client.get("/health")
    assert status == 200
    assert h["service"] == "gamestate" and h["mode"] == "single" and h["version"]
    assert h["fake"] is True
    assert any("Fake pipeline" in p for p in h["problems"])


def test_health_real_reports_missing_assets(real_server):
    client, _ = real_server
    status, h = client.get("/health")
    assert status == 200
    assert h["ready"] is False
    text = " ".join(h["problems"])
    assert "inference_python" in text and "detector_checkpoint" in text
    # the prefix the gateway normally strips is accepted too
    assert client.get("/api/single/health")[1]["mode"] == "single"


def test_unknown_endpoint_and_post_without_header(fake_server):
    client, _ = fake_server
    assert client.get("/nothing")[0] == 404
    status, body = client.post("/analyze?v=x", {}, csd=False)
    assert status == 403 and "X-CSD" in body["error"]
    status, body = client.post("/upload?name=a.mp4", b"x" * 10, csd=False)
    assert status == 403


# ---------- upload and videos ----------

@needs_ffmpeg
def test_upload_ids_and_listing(fake_server, video):
    client, _ = fake_server
    status, a = upload(client, video, "Game 1.mp4")
    assert status == 200, a
    assert a["id"] == "Game_1" and a["name"] == "Game 1.mp4" and a["size"] == len(video)
    status, b = upload(client, video, "game_1.mp4")  # same id ignoring case: _2
    assert status == 200 and b["id"] == "game_1_2"
    status, listing = client.get("/videos")
    assert status == 200
    rows = {v["id"]: v for v in listing["videos"]}
    assert set(rows) == {"Game_1", "game_1_2"}
    v = rows["Game_1"]
    for key in ("id", "name", "size", "duration_s", "status", "count", "job"):
        assert key in v
    assert v["status"] == "uploaded" and v["count"] is None and v["job"] is None
    assert v["duration_s"] == pytest.approx(8.0, abs=0.2)


def test_upload_errors(fake_server):
    client, service = fake_server
    assert upload(client, b"not a video at all", "clip.mp4")[0] == 415
    assert upload(client, b"<html></html>", "page.html")[0] == 415
    assert upload(client, b"", "empty.mp4")[0] == 400
    assert client.get("/videos")[1]["videos"] == []
    assert not [p for p in (service.app.data / "uploads").iterdir()]  # nothing left behind


@needs_ffmpeg
def test_video_range_and_head(fake_server, video):
    client, _ = fake_server
    upload(client, video)
    r, body = client.request("GET", "/video?v=Game_1", headers={"Range": "bytes=10-109"}, raw=True)
    assert r.status == 206 and len(body) == 100 and body == video[10:110]
    assert r.getheader("Content-Range") == f"bytes 10-109/{len(video)}"
    r, body = client.request("GET", "/video?v=Game_1", headers={"Range": "bytes=-50"}, raw=True)
    assert r.status == 206 and body == video[-50:]
    r, body = client.request("HEAD", "/video?v=Game_1", raw=True)
    assert r.status == 200 and body == b"" and int(r.getheader("Content-Length")) == len(video)
    assert r.getheader("Accept-Ranges") == "bytes"
    r, _ = client.request("GET", "/video?v=Game_1", headers={"Range": f"bytes={len(video) + 5}-"}, raw=True)
    assert r.status == 416
    assert client.get("/video?v=nope")[0] == 404


# ---------- calibration, analysis, results ----------

@needs_ffmpeg
def test_analyze_needs_calibration(fake_server, video):
    client, _ = fake_server
    upload(client, video)
    status, body = client.post("/analyze?v=Game_1", {})
    assert status == 409 and "calibration" in body["error"]
    assert client.get("/job?v=Game_1") == (200, {"state": "none"})
    assert client.get("/results?v=Game_1")[0] == 404
    assert client.post("/analyze?v=missing", {})[0] == 404


@needs_ffmpeg
def test_calibration_endpoints(fake_server, video):
    client, _ = fake_server
    upload(client, video)
    status, info = client.get("/calib?v=Game_1")
    assert status == 200 and info["calibrations"] == [] and info["usable"] == [] and info["can_check"] is True
    frame, record = calibrate(client, "Game_1")
    assert frame["image_url"] == f"calib/frame-image?v=Game_1&id={frame['id']}" and "image_path" not in frame
    r, png = client.request("GET", "/" + frame["image_url"], raw=True)
    assert r.status == 200 and r.getheader("Content-Type") == "image/png" and png[:8] == b"\x89PNG\r\n\x1a\n"
    assert record["status"] == "confirmed" and record["reviewer"] == "Test operator"
    status, info = client.get("/calib?v=Game_1")
    assert info["usable"] == [record["id"]]
    assert info["calibrations"][0]["panels"]["left"]["frame"]["image_url"].startswith("calib/frame-image?")
    # refusals
    assert client.post("/calib/confirm?v=Game_1", {"preview_id": "0" * 12, "confirmed": True, "reviewer": "x"})[0] in (400, 404)
    status, body = client.post("/calib/preview?v=Game_1", {"panels": {"left": {"frame_id": frame["id"]}}})
    assert status == 400
    status, body = client.post(f"/calib/frame?v=Game_1", {"time_s": 999})
    assert status == 400
    r, js = client.request("GET", "/calib/template.js", raw=True)
    assert r.status == 200 and b"CalibrationTemplate" in js
    assert client.get("/videos")[1]["videos"][0]["status"] == "calibrated"


@needs_ffmpeg
def test_analyze_job_results(fake_server, video):
    client, _ = fake_server
    upload(client, video)
    calibrate(client, "Game_1")
    status, job = client.post("/analyze?v=Game_1", {"teams": ["NOR", "CZE"]})
    assert status == 202, job
    assert job["state"] in ("queued", "running")
    assert [s["name"] for s in job["steps"]] == ["observations", "stone_colours", "trajectories", "boards", "report"]
    for s in job["steps"]:
        assert set(s) >= {"name", "label", "state", "progress"}
    for key in ("queue_position", "result", "error", "log"):
        assert key in job
    # a second analyze while it runs answers the same job
    assert client.post("/analyze?v=Game_1", {})[1]["job_id"] == job["job_id"]
    job = wait_job(client, "Game_1")
    assert job["state"] == "done", job
    assert all(s["state"] == "done" and s["progress"] == 1.0 for s in job["steps"])
    assert job["result"]["count"] == 6

    status, res = client.get("/results?v=Game_1")
    assert status == 200
    assert res["id"] == "Game_1" and res["mode"] == "single"
    assert res["duration_s"] == pytest.approx(8.0, abs=0.2)
    events = res["events"]
    assert [e["idx"] for e in events] == list(range(6))
    assert all(set(e) >= {"idx", "time_s", "end_s", "label", "confidence", "kind", "detail"} for e in events)
    assert [e["time_s"] for e in events] == sorted(e["time_s"] for e in events)
    assert events[0]["kind"] == "throw" and events[0]["confidence"] is None
    assert events[0]["label"].startswith("Throw 1 · red (NOR)")
    d = events[0]["detail"]
    assert d["status"] == "review_proposal" and d["paths"] and d["after"] and d["points_lying"] is not None
    assert set(d["points_lying"]) == {"NOR", "CZE"}
    assert events[1]["detail"]["status"] == "unresolved" and "unresolved" in events[1]["label"]
    assert res["summary"]["fake"] is True and res["summary"]["teams"] == ["NOR", "CZE"]
    assert len(res["summary"]["ends"]) == 2 and res["summary"]["final_total"]
    hrefs = [link["href"] for link in res["links"]]
    assert "result-files/Game_1/index.html" in hrefs
    r, page = client.request("GET", "/result-files/Game_1/index.html", raw=True)
    assert r.status == 200 and b"fake" in page.lower()
    assert client.get("/result-files/Game_1/../job.json")[0] == 404

    status, listing = client.get("/videos")
    row = listing["videos"][0]
    assert row["status"] == "analysed" and row["count"] == 6 and row["job"]["state"] == "done"
    # cancel after the end answers the finished job
    status, job = client.post("/cancel?v=Game_1")
    assert status == 200 and job["state"] == "done"


@needs_ffmpeg
def test_cancel(fake_server, video):
    client, service = fake_server
    service.app.fake_stage_s = 3.0
    upload(client, video)
    calibrate(client, "Game_1")
    assert client.post("/analyze?v=Game_1", {})[0] == 202
    wait_job(client, "Game_1", until=("running",))
    status, job = client.post("/cancel?v=Game_1")
    assert status == 200
    job = wait_job(client, "Game_1", until=("cancelled",))
    assert job["state"] == "cancelled" and job["error"]
    assert client.get("/results?v=Game_1")[0] == 404
    assert client.get("/videos")[1]["videos"][0]["status"] != "analysed"


@needs_ffmpeg
def test_delete(fake_server, video):
    client, service = fake_server
    service.app.fake_stage_s = 3.0
    upload(client, video)
    calibrate(client, "Game_1")
    assert client.post("/analyze?v=Game_1", {})[0] == 202
    wait_job(client, "Game_1", until=("running",))
    status, err = client.post("/delete?v=Game_1")
    assert status == 409 and "being analysed" in err["error"]
    client.post("/cancel?v=Game_1")
    wait_job(client, "Game_1", until=("cancelled",))
    assert client.post("/delete?v=Game_1", csd=False)[0] == 403
    status, out = client.post("/delete?v=Game_1")
    assert status == 200, out
    assert out["id"] == "Game_1" and out["trash"].startswith("trash/Game_1-")
    assert any(m.startswith("uploads/") for m in out["moved"]) and any(m.startswith("jobs/") for m in out["moved"])
    trash = service.app.data / out["trash"]
    assert all((trash / m).exists() for m in out["moved"])
    assert client.get("/videos")[1]["videos"] == []
    assert client.get("/job?v=Game_1")[0] == 404
    assert client.post("/delete?v=Game_1")[0] == 404
    # the same recording uploaded again gets the id back and finds its calibration
    upload(client, video)
    assert client.get("/videos")[1]["videos"][0]["calibrated"] is True


@needs_ffmpeg
def test_analyze_interval_outside_calibration(fake_server, video):
    client, _ = fake_server
    upload(client, video)
    calibrate(client, "Game_1", interval=(0, 4))
    status, body = client.post("/analyze?v=Game_1", {"start_s": 2, "end_s": 7})
    assert status == 409
    status, job = client.post("/analyze?v=Game_1", {"start_s": 1, "end_s": 3})
    assert status == 202 and job["interval_s"] == [1.0, 3.0]
    wait_job(client, "Game_1")


@needs_ffmpeg
@pytest.mark.skipif(module_available("cv2") and module_available("scipy"), reason="the real fitter is installed")
def test_real_mode_without_fitter(real_server, video):
    client, _ = real_server
    assert upload(client, video)[0] == 200
    status, info = client.get("/calib?v=Game_1")
    assert info["can_check"] is False and info["problems"]
    status, frame = client.post("/calib/frame?v=Game_1", {"time_s": 1})
    assert status == 201  # frames come from ffmpeg
    panels = {"left": {"frame_id": frame["id"], "template_parameters": LEFT},
              "right": {"frame_id": frame["id"], "template_parameters": RIGHT}}
    status, body = client.post("/calib/preview?v=Game_1", {"panels": panels})
    assert status == 503 and "OpenCV" in body["error"]
    assert client.post("/calib/hog-edit", {"parameters": LEFT, "panel": "left", "target_native_px": [1, 2]})[0] == 503
    assert client.post("/analyze?v=Game_1", {})[0] == 409


def test_bad_json(fake_server):
    client, _ = fake_server
    status, body = client.request("POST", "/analyze?v=x", body=b"{not json", headers={"X-CSD": "1"})
    assert status == 400
    status, body = client.request("POST", "/analyze?v=x", body=json.dumps([1]).encode(), headers={"X-CSD": "1"})
    assert status == 400
