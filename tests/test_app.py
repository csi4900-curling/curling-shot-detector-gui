"""Tests for scripts/app.py (stdlib unittest; needs ffmpeg).

  python -m unittest discover -s tests -v

Uploads, proxies, calibrations and caches go to a temporary directory; the
repository's calib/ files are only read.  Detection itself is exercised by
tests/e2e_app.cjs, which runs the real pipeline through the browser.
"""
import http.client
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import app  # noqa: E402
from csd.calib import load_calib  # noqa: E402

GATE = {"id": "S1", "sheet": "S1", "hog": [[40, 220], [300, 224]], "toward": [168, 252],
        "back_px": 8, "fwd_px": 25, "squash": 0.55}


def make_video(path: Path, seconds=12):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc=duration={seconds}:size=854x480:rate=15", "-pix_fmt", "yuv420p", str(path)],
                   check=True)


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="csd-app-test-"))
        for name, sub in (("VIDEOS", "videos"), ("PROXIES", "proxies"), ("CALIB", "calib"),
                          ("SHOTS", "shots"), ("CACHE", "cache")):
            (cls.tmp / sub).mkdir()
            setattr(app, name, cls.tmp / sub)
        app.UPLOADS = app.VIDEOS / "uploads"
        cls.clip = cls.tmp / "Test clip (1).mp4"
        make_video(cls.clip)
        cls.srv = app.make_server("127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        h = {"X-CSD": "1", **(headers or {})}
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
            h.setdefault("Content-Type", "application/json")
        c.request(method, path, body=body, headers=h)
        r = c.getresponse()
        data = r.read()
        c.close()
        ctype = r.getheader("Content-Type", "")
        return r.status, (json.loads(data) if "json" in ctype else data), r

    def upload(self, path: Path, name=None):
        return self.req("POST", f"/api/upload?name={name or path.name}".replace(" ", "%20"),
                        body=path.read_bytes())

    def wait_job(self, vid, timeout=120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            st, j, _ = self.req("GET", f"/api/job?v={vid}")
            if j["state"] in ("done", "error"):
                return j
            time.sleep(0.3)
        self.fail("job did not finish")

    # ------------------------------------------------------------ calibration files

    def test_existing_calibrations_round_trip_byte_identical(self):
        files = sorted((ROOT / "calib").glob("*.json"))
        self.assertTrue(files)
        for f in files:
            with self.subTest(calib=f.name):
                shutil.copy(f, app.CALIB / f.name)
                d = json.loads(f.read_text())
                v = {"source": None, "proxy": None}
                r = app.save_calib(f.stem, v, {"gates": d["segments"][0]["gates"], "notes": d["notes"]})
                self.assertFalse(r["changed"])
                self.assertEqual((app.CALIB / f.name).read_text(), f.read_text())

    def test_validation_messages(self):
        bad = [
            ({**GATE, "toward": [250, 223]}, "along the hog line"),
            ({**GATE, "hog": [[40, 220], [43, 221]]}, "shorter than 8 px"),
            ({**GATE, "sheet": "a/b"}, "name must be"),
            ({**GATE, "sheet": "x" * 17}, "name must be"),
            ({**GATE, "squash": 3}, "between"),
            ({**GATE, "stone_px": 0.5}, "between"),
            ({**GATE, "hog": [[40, 220], [9000, 224]]}, "outside the frame"),
            ({**GATE, "hog": [[40, 220]]}, "two end points"),
            ({**GATE, "toward": ["x", 1]}, "two numbers"),
        ]
        for gate, text in bad:
            with self.subTest(text=text):
                with self.assertRaises(app.ApiError) as cm:
                    app.clean_gates([gate])
                self.assertEqual(cm.exception.status, 400)
                self.assertIn(text, cm.exception.message)
        with self.assertRaises(app.ApiError):
            app.clean_gates([GATE, dict(GATE)])          # duplicate ids
        with self.assertRaises(app.ApiError):
            app.clean_gates([])
        spaced = app.clean_gates([{**GATE, "id": None, "sheet": "Sheet 7"}])[0]
        self.assertEqual((spaced["sheet"], spaced["id"]), ("Sheet 7", "Sheet_7"))
        ok = app.clean_gates([{**GATE, "hog": [[40.04, 220.0], [300.0, 224.26]], "stone_px": ""}])
        self.assertEqual(ok[0]["hog"], [[40, 220], [300, 224.3]])
        self.assertNotIn("stone_px", ok[0])

    # ------------------------------------------------------------ the whole new-video flow

    def test_upload_proxy_frames_calibrate(self):
        st, d, _ = self.upload(self.clip)
        self.assertEqual(st, 200, d)
        vid = d["id"]
        self.assertRegex(vid, r"^[A-Za-z0-9_-]+$")
        self.assertTrue((ROOT / d["source"]).exists() or (app.UPLOADS / Path(d["source"]).name).exists())
        j = self.wait_job(vid)
        self.assertEqual(j["state"], "done", j)
        self.assertFalse(j["full"])
        proxy = app.PROXIES / f"{vid}.mp4"
        cap = cv2.VideoCapture(str(proxy))
        self.assertEqual((cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), (640, 360))
        self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 10, places=3)
        cap.release()

        for mode in ("frame", "median", "trail"):
            with self.subTest(mode=mode):
                st, img, r = self.req("GET", f"/api/frame?v={vid}&mode={mode}&t=3")
                self.assertEqual(st, 200)
                self.assertEqual(r.getheader("Content-Type"), "image/jpeg")
                im = cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(im.shape, (720, 1280, 3))

        st, info, _ = self.req("GET", f"/api/calib?v={vid}")
        self.assertEqual(st, 200)
        self.assertIsNone(info["calib"])
        self.assertAlmostEqual(info["duration_s"], 12, delta=0.2)

        st, r, _ = self.req("POST", f"/api/calib?v={vid}", {"gates": [GATE], "notes": "test"})
        self.assertEqual(st, 200, r)
        self.assertTrue(r["changed"])
        cal = load_calib(app.CALIB / f"{vid}.json")      # the detector can read it
        self.assertEqual(len(cal.segments), 1)
        seg = cal.segments[0]
        self.assertEqual(seg.start_s, 0)
        self.assertGreaterEqual(seg.end_s, 12)
        self.assertEqual(seg.gates[0].id, "S1")
        self.assertEqual(len(r["gates"][0]["poly"]), 4)
        st, r, _ = self.req("POST", f"/api/calib?v={vid}", {"gates": [GATE], "notes": "test"})
        self.assertFalse(r["changed"])

        st, d, _ = self.req("GET", "/api/videos")
        row = next(x for x in d["videos"] if x["id"] == vid)
        self.assertTrue(row["proxy"])
        self.assertEqual(row["gates"], 1)
        self.assertIsNone(row["shots"])

        # same file name again: a new id, the first upload is kept
        st, d2, _ = self.upload(self.clip)
        self.assertEqual(st, 200)
        self.assertNotEqual(d2["id"], vid)
        self.wait_job(d2["id"])

    def test_upload_rejections(self):
        st, d, _ = self.req("POST", "/api/upload?name=notes.txt", body=b"hello")
        self.assertEqual(st, 415)
        st, d, _ = self.req("POST", "/api/upload?name=fake.mp4", body=b"\0" * 5000)
        self.assertEqual(st, 415)
        self.assertFalse(list(app.UPLOADS.glob("fake*")) if app.UPLOADS.exists() else [])
        self.assertFalse(list(app.UPLOADS.glob(".*.part")) if app.UPLOADS.exists() else [])
        st, d, _ = self.req("POST", "/api/upload?name=x.mp4", body=self.clip.read_bytes(), headers={"X-CSD": "0"})
        self.assertEqual(st, 403)

    def test_request_guards(self):
        st, d, _ = self.req("GET", "/api/videos", headers={"Host": "attacker.example:8000"})
        self.assertEqual(st, 403)
        for path in ("/calib/proxy_01.json", "/app/index.html", "/"):   # files too (DNS rebinding)
            with self.subTest(path=path):
                st, _, _ = self.req("GET", path, headers={"Host": "attacker.example"})
                self.assertEqual(st, 403)
        st, _, _ = self.req("GET", "/api/videos", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(st, 403)
        st, _, _ = self.req("GET", "/api/videos", headers={"Sec-Fetch-Site": "same-origin"})
        self.assertEqual(st, 200)
        for host in ("localhost:8000", "127.0.0.1:8000", "[::1]:8000", "192.168.1.20"):
            with self.subTest(host=host):
                st, d, _ = self.req("GET", "/api/videos", headers={"Host": host})
                self.assertEqual(st, 200)
        for vid in ("nope", "../calib/proxy_01", "%2e%2e%2fetc"):
            with self.subTest(vid=vid):
                st, d, _ = self.req("GET", f"/api/calib?v={vid}")
                self.assertEqual(st, 404)
        st, d, _ = self.req("POST", "/api/process?v=nope")
        self.assertEqual(st, 404)
        st, d, _ = self.req("GET", "/api/frame?v=nope&mode=frame")
        self.assertEqual(st, 404)

    def test_save_keeps_other_segments_and_covers_the_video(self):
        f = ROOT / "calib" / "proxy_01.json"
        d = json.loads(f.read_text())
        seg0 = d["segments"][0]
        two = {**d, "segments": [{**seg0, "end_s": 3000}, {**seg0, "start_s": 3000, "end_s": 5000, "note": "moved"}]}
        (app.CALIB / "two.json").write_text(json.dumps(two, indent=1))
        v = {"source": None, "proxy": None}
        orig_duration = app.video_duration
        app.video_duration = lambda _v: 7622.3
        try:
            gates = [{**g, "hog": [[g["hog"][0][0], g["hog"][0][1] + 1], g["hog"][1]]} for g in seg0["gates"]]
            app.save_calib("two", v, {"gates": gates})
        finally:
            app.video_duration = orig_duration
        out = json.loads((app.CALIB / "two.json").read_text())
        self.assertEqual(len(out["segments"]), 2)
        self.assertEqual(out["segments"][0]["gates"][0]["hog"][0][1], seg0["gates"][0]["hog"][0][1] + 1)
        self.assertEqual(out["segments"][1]["note"], "moved")
        self.assertEqual(out["segments"][1]["gates"], seg0["gates"])
        self.assertGreaterEqual(out["segments"][1]["end_s"], 7622.3)    # was 5000: shorter than the video
        self.assertEqual(out["video"], "two")

    def test_gate_fields_kept(self):
        g = app.clean_gates([{k: x for k, x in GATE.items() if k != "back_px"} | {"end": "B"}])[0]
        self.assertEqual(g["back_px"], 10)      # csd.calib.Gate's default, what the detector used
        self.assertEqual(g["end"], "B")
        with self.assertRaises(app.ApiError):
            app.clean_gates([{**GATE, "end": "C"}])

    def test_video_without_duration(self):
        webm = self.tmp / "nodur.webm"
        with open(webm, "wb") as f:   # streamed WebM: no duration in the header
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=10",
                            "-c:v", "libvpx", "-f", "webm", "pipe:1"], stdout=f, check=True)
        d = app.duration_s(webm)
        self.assertTrue(d is None or d > 0, d)

    def test_upload_ids_ignore_case(self):
        (app.VIDEOS / "Game1.mp4").write_bytes(b"x")
        try:
            self.assertEqual(app.upload_id("game1.mov"), "game1_2")
        finally:
            (app.VIDEOS / "Game1.mp4").unlink()

    def test_save_without_known_length(self):
        r = app.save_calib("nolen", {"source": None, "proxy": None}, {"gates": [GATE]})
        self.assertTrue(r["changed"])
        self.assertGreater(r["calib"]["segments"][0]["end_s"], 3600)

    def test_rerun_when_calibration_saved_during_a_run(self):
        jobs = app.Jobs()
        started, release, runs = threading.Event(), threading.Event(), []

        def fake_detect(j):
            runs.append(j)
            started.set()
            release.wait(10)
        jobs._proxy = lambda j: None
        jobs._detect = fake_detect
        jobs._pages = lambda j: None
        jobs.start()
        jobs.submit("v", full=True)
        self.assertTrue(started.wait(10))
        r = jobs.submit("v", full=True)          # saved again while detection runs
        self.assertTrue(r["rerun"])
        started.clear()
        release.set()
        self.assertTrue(started.wait(10))       # a second run started by itself
        release.set()
        for _ in range(100):
            if jobs.state("v")["state"] == "done":
                break
            time.sleep(0.05)
        self.assertEqual(len(runs), 2)
        self.assertIsNot(runs[0], runs[1])

    def test_pipeline_survives_a_video_with_no_deliveries(self):
        """detect.py, analyze.py and make_player.py on a video where nothing moves (used to crash)."""
        root = self.tmp / "repo"
        for d in ("csd", "scripts", "tools"):
            shutil.copytree(ROOT / d, root / d, ignore=shutil.ignore_patterns("__pycache__"))
        # a 20 s clip: shorter than make_review's old 60 s margins at both ends
        for d in ("calib", "shots", "data/proxies"):
            (root / d).mkdir(parents=True)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:size=640x360:rate=10:duration=20",
                        "-pix_fmt", "yuv420p", str(root / "data/proxies/still.mp4")], check=True)
        (root / "calib/still.json").write_text(json.dumps(
            {"video": "still", "segments": [{"start_s": 0, "end_s": 21, "gates": [{**GATE, "end": "A"}]}]}))
        for script in ("detect.py", "analyze.py", "make_player.py", "make_review.py"):
            with self.subTest(script=script):
                r = subprocess.run([sys.executable, f"scripts/{script}"] + (["still"] if script == "detect.py" else []),
                                   cwd=root, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((root / "shots/still.csv").read_text().strip(), "shot_idx,time_s,confidence")
        self.assertIn('"still":[]', (root / "player.html").read_text())

    def test_review_moments_survive_a_rebuild(self):
        import make_review
        prev = make_review.previous_random(20)
        self.assertEqual(sorted(prev), ["proxy_01", "proxy_02", "proxy_03", "proxy_04", "proxy_05"])
        self.assertTrue(all(len(t) == 20 for t in prev.values()))
        self.assertEqual(make_review.random_moments(20.0, np.array([]), 20, np.random.default_rng(1)), [10.1])
        self.assertEqual(make_review.random_moments(2.0, np.array([]), 20, np.random.default_rng(1)), [1.0])

    def test_static_pages_and_range(self):
        st, _, r = self.req("GET", "/")
        self.assertEqual((st, r.getheader("Location")), (302, "/app/index.html"))
        for page in ("/app/index.html", "/app/calibrate.html", "/player.html"):
            st, _, r = self.req("GET", page)
            self.assertEqual(st, 200, page)
            self.assertEqual(r.getheader("Cache-Control"), "no-cache", page)   # player.html changes after a run
        st, body, r = self.req("GET", "/app/app.css", headers={"Range": "bytes=0-9"})
        self.assertEqual(st, 206)
        self.assertEqual(len(body), 10)


if __name__ == "__main__":
    unittest.main()
