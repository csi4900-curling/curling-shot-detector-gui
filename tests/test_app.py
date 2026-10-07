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
            ({**GATE, "sheet": "a b"}, "label"),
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

    def test_static_pages_and_range(self):
        st, _, r = self.req("GET", "/")
        self.assertEqual((st, r.getheader("Location")), (302, "/app/index.html"))
        for page in ("/app/index.html", "/app/calibrate.html", "/player.html"):
            st, _, _ = self.req("GET", page)
            self.assertEqual(st, 200, page)
        st, body, r = self.req("GET", "/app/app.css", headers={"Range": "bytes=0-9"})
        self.assertEqual(st, 206)
        self.assertEqual(len(body), 10)


if __name__ == "__main__":
    unittest.main()
