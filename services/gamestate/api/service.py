"""The single-camera mode's API, on top of the workbench (no HTTP here; see server.py).

The GUI names videos by an id made from the file name (apps/gui/MODES_API.md); the workbench
by a random 12-hex id. `gui/videos/<v>.json` in the data directory links the two. Jobs,
calibrations, uploads and results stay in the workbench's own layout, so the workbench's UI
can open the same data directory (not at the same time: one server owns a store).
"""
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
import time

from api import __version__, results
from api.bench import ServiceWorkbench, Unavailable, calibration_packages_missing
from api.ids import unique_id
from prototype.workbench import MEDIA_SUFFIXES, UNSAFE_UPLOAD_SUFFIXES, _sanitize_upload_name, write

STEPS = [
    ("observations", "Detect and track stones"),
    ("stone_colours", "Classify stone colours"),
    ("trajectories", "Build trajectories"),
    ("boards", "Boards before and after each throw"),
    ("report", "Ends, scores and report"),
]
JOB_STATE = {"queued": "queued", "running": "running", "done": "done", "failed": "error",
             "interrupted": "error", "cancelled": "cancelled"}
STEP_STATE = {"running": "running", "done": "done", "failed": "error"}
FAKE_PROBLEM = ("Fake pipeline mode: analyses write a built-in example, not results computed from the "
                "video (started with --fake or CSD_FAKE_PIPELINE=1).")


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class GameStateService:
    def __init__(self, data=None, profile=None, fake=False, fake_stage_s=0.4, root=None):
        self.app = ServiceWorkbench(root=root or Path(__file__).resolve().parents[1], data=data,
                                    profile=profile, fake=fake, fake_stage_s=fake_stage_s)
        self.fake = bool(fake)
        self.gui = self.app.data / "gui" / "videos"
        self.gui.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.started_at = time.time()
        self._count_cache = {}
        self._adopt_existing_videos()

    # ---------- registry ----------

    def _adopt_existing_videos(self):
        """Videos the workbench registered on its own get a GUI id too (once)."""
        known = {r.get("wb_id") for r in self._rows()}
        for p in sorted((self.app.data / "videos").glob("*.json"), key=lambda x: x.stat().st_mtime):
            try:
                wb = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if wb.get("id") in known or not Path(wb.get("path", "")).is_file():
                continue
            name = wb.get("name") or Path(wb["path"]).name
            name = re.sub(r"^[0-9a-f]{32}-", "", name)  # the workbench's upload prefix
            self._add_row(name, wb["id"], Path(wb["path"]).stat().st_size)

    def _rows(self):
        rows = []
        for p in self.gui.glob("*.json"):
            try:
                rows.append(json.loads(p.read_text()))
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(rows, key=lambda r: r.get("created_at", 0))

    def _add_row(self, name, wb_id, size):
        with self.lock:
            v = unique_id(name, [r["id"] for r in self._rows()])
            row = {"id": v, "name": name, "size": size, "wb_id": wb_id, "created_at": time.time()}
            write(self.gui / (v + ".json"), row)
            return row

    def row(self, v):
        if not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", v):
            raise ApiError(400, "Give a video id as v")
        path = self.gui / (v + ".json")
        if not path.is_file():
            raise ApiError(404, f"No video {v!r} in the static camera service")
        return json.loads(path.read_text())

    def wb_video(self, row):
        try:
            return self.app.video(row["wb_id"])
        except (OSError, ValueError):
            raise ApiError(404, f"The recording of {row['id']} is no longer registered") from None

    # ---------- health ----------

    def health(self):
        problems, blocking = [], []
        if self.fake:
            problems.append(FAKE_PROBLEM)
        for tool in ("ffmpeg", "ffprobe"):
            if not shutil.which(tool):
                blocking.append(f"{tool} is not installed on the service: it reads uploaded videos and "
                                "calibration frames.")
        if not self.fake:
            blocking += self._pipeline_problems()
        problems += blocking
        return {"service": "gamestate", "mode": "single", "ready": not blocking, "problems": problems,
                "version": __version__, "fake": self.fake,
                "calibration": "full" if self.app.full_calibration else ("fake" if self.fake else "unavailable"),
                "profile": str(self.app.profile_path)}

    def _pipeline_problems(self):
        p, root, out = self.app.profile, self.app.root, []

        def where(value):
            path = Path(os.path.expanduser(str(value)))
            return path if path.is_absolute() else root / path

        missing = calibration_packages_missing()
        if missing:
            out.append("The service's Python lacks " + ", ".join(missing) + ", which the calibration fitter needs "
                       "(pip install -r requirements.txt in services/gamestate).")
        checks = [("inference_python", "The pipeline's Python environment is missing",
                   "create it with the detector, tracking and colour packages (requirements-*.txt)")]
        checks.append(("detector_checkpoint", "The stone detector weights are missing", "copy stones_v4.pt there"))
        if p.get("detector_backend") == "openvino_gpu":
            checks.append(("detector_export", "The detector's OpenVINO export is missing", "copy the export there"))
        checks += [("colour_dependencies", "The colour classifier's packages are missing", "install OpenCLIP there"),
                   ("colour_cache", "The colour model cache is missing", "copy the OpenCLIP ViT-B-32 weights there")]
        for key, what, fix in checks:
            if not p.get(key):
                out.append(f"{what}: the profile ({self.app.profile_path.name}) has no {key}.")
            elif not where(p[key]).exists():
                out.append(f"{what}: {where(p[key])} (profile key {key}); {fix}, or point the profile elsewhere.")
        for key, value in (p.get("runtime_environment") or {}).items():
            for part in str(value).split(os.pathsep):
                if part and not Path(part).exists():
                    out.append(f"The GPU runtime path {part} ({key} in the profile) does not exist; "
                               "provide the OpenCL runtime or use a pytorch (CPU) profile.")
        try:
            match_path = self.app.path(p["match_config"])
            match = json.loads(match_path.read_text())
            for key, what in [("ocr_model_dir", "The scoreboard OCR models are missing"),
                              ("camera_foreground_checkpoint", "The person segmenter weights are missing")]:
                if match.get(key) and not (match_path.parent / match[key]).resolve().exists():
                    out.append(f"{what}: {(match_path.parent / match[key]).resolve()} ({key} in {match_path.name}).")
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            out.append(f"The pipeline configuration cannot be read: {exc}")
        return out

    # ---------- videos ----------

    def _jobs_for(self, wb_id):
        rows = []
        for p in (self.app.data / "jobs").glob("*/job.json"):
            try:
                row = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if row.get("video_id") == wb_id:
                rows.append(row)
        return sorted(rows, key=lambda r: r.get("created_at", 0))

    def _latest_done(self, jobs):
        for row in reversed(jobs):
            if row.get("state") == "done" and results.has_results(self.app.data / "jobs" / row["id"]):
                return row
        return None

    def _calibrations(self, wb_id):
        try:
            rows = self.app.calibrations.list(wb_id)
        except (OSError, ValueError, KeyError):
            return []
        return [r for r in rows if r.get("status") == "confirmed"
                and r.get("evidence_integrity") in ("verified", "fake")]

    def _count(self, v, wb, job_row):
        key = (job_row["id"], (self.app.data / "jobs" / job_row["id"] / "job.json").stat().st_mtime_ns)
        if self._count_cache.get(v, (None,))[0] != key:
            res = results.build(v, wb.get("duration_s"), job_row, self.app.data / "jobs" / job_row["id"], "")
            self._count_cache[v] = (key, len(res["events"]) if res else None)
        return self._count_cache[v][1]

    def video_info(self, row):
        try:
            wb = self.app.video(row["wb_id"])
        except (OSError, ValueError):
            wb = None
        jobs = self._jobs_for(row["wb_id"]) if wb else []
        latest = jobs[-1] if jobs else None
        done = self._latest_done(jobs)
        count = self._count(row["id"], wb, done) if done else None
        calibrated = bool(wb and self._calibrations(row["wb_id"]))
        job = self.job_view(latest, row["id"]) if latest else None
        if not wb:
            status = "recording missing"
        elif job and job["state"] in ("queued", "running"):
            status = "analysing"
        elif job and job["state"] == "error":
            status = "failed"
        elif done:
            status = "analysed"
        elif calibrated:
            status = "calibrated"
        else:
            status = "uploaded"
        return {"id": row["id"], "name": row.get("name"), "size": row.get("size"),
                "duration_s": wb and wb.get("duration_s"), "status": status, "count": count, "job": job,
                "calibrated": calibrated, "fps": wb and wb.get("fps"), "size_px": wb and wb.get("size_px")}

    def videos(self):
        return {"videos": [self.video_info(r) for r in self._rows()]}

    def check_upload_name(self, name):
        suffix = Path(str(name or "")).suffix.lower()
        if suffix in UNSAFE_UPLOAD_SUFFIXES or suffix not in MEDIA_SUFFIXES:
            raise ApiError(415, f"{name or 'This file'} is not a video type this service reads "
                                f"({', '.join(sorted(MEDIA_SUFFIXES))})")

    def max_upload_bytes(self):
        return int(self.app.profile.get("max_upload_bytes") or 8 * 1024 ** 3)

    def upload_target(self, name):
        import uuid
        return self.app.data / "uploads" / (uuid.uuid4().hex + "-" + _sanitize_upload_name(name))

    def ingest(self, name, path, size):
        """Register a fully received upload; removes the file when it is not a readable video."""
        try:
            wb = self.app.register_video(path)
        except Unavailable:
            Path(path).unlink(missing_ok=True)
            raise
        except ValueError as exc:
            Path(path).unlink(missing_ok=True)
            raise ApiError(415, f"{name} cannot be read as a video ({exc}).") from None
        row = self._add_row(str(name), wb["id"], size)
        return {"id": row["id"], "name": row["name"], "size": size, "duration_s": wb.get("duration_s")}

    def delete(self, v):
        """Moves a video out of the list, into <data>/trash/<v>-<time>/, keeping the paths it had under the
        data directory: its GUI row, the workbench's record, the uploaded recording and its playback copy (when
        they are in the data directory and no other video uses them) and its analyses. Nothing is erased:
        putting the files back restores the video. Confirmed calibrations stay: they belong to the
        recording's content, so the same recording uploaded again finds them. 409 while an analysis of it
        is queued or running."""
        with self.lock:
            row = self.row(v)
            jobs = self._jobs_for(row["wb_id"])
            if jobs and jobs[-1].get("state") in ("queued", "running"):
                raise ApiError(409, f"{v} is being analysed: cancel the analysis or wait for it to finish, "
                                    "then delete it")
            data = self.app.data.resolve()
            try:
                wb = self.app.video(row["wb_id"])
            except (OSError, ValueError):
                wb = None
            items = [self.gui / (v + ".json")]
            if wb:
                items.append(self.app.data / "videos" / (row["wb_id"] + ".json"))
                others = []
                for p in (self.app.data / "videos").glob("*.json"):
                    if p.stem == row["wb_id"]:
                        continue
                    try:
                        others.append(json.loads(p.read_text()))
                    except (OSError, json.JSONDecodeError):
                        continue
                source = Path(wb.get("path", ""))
                if not any(Path(o.get("path", "")) == source for o in others):
                    items.append(source)
                sha = wb.get("source_sha256")
                if (isinstance(sha, str) and re.fullmatch(r"[a-f0-9]{12,64}", sha)
                        and not any(o.get("source_sha256") == sha for o in others)):
                    items.append(self.app.data / "playback" / (sha + "-faststart.mp4"))
            items += [self.app.data / "jobs" / j["id"] for j in jobs]
            trash = self.app.data / "trash" / f"{v}-{time.strftime('%Y%m%d-%H%M%S')}"
            moved = []
            for p in items:
                try:
                    rel = p.resolve().relative_to(data)
                except ValueError:
                    continue  # registered from outside the data directory: left where it is
                if not p.exists():
                    continue
                dst = trash / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(dst))
                moved.append(str(rel))
            self._count_cache.pop(v, None)
            return {"id": v, "trash": str(trash.relative_to(self.app.data)), "moved": moved}

    def video_file(self, v):
        wb = self.wb_video(self.row(v))
        path = Path(self.app.playback_path(wb))
        if not path.is_file():
            raise ApiError(404, f"The recording of {v} is not on the service any more")
        return path

    # ---------- jobs ----------

    def job_view(self, row, v):
        if row is None:
            return {"state": "none"}
        job_dir = self.app.data / "jobs" / row["id"]
        stages = None
        try:
            stages = json.loads((job_dir / "stages.json").read_text())
        except (OSError, json.JSONDecodeError):
            stages = row.get("stages") or []
        by_name = {s.get("stage"): s for s in stages}
        state = JOB_STATE.get(row.get("state"), "error")
        skipped = set()
        if row.get("reused_observations_from"):
            skipped.add("observations")
        steps = []
        for name, label in STEPS:
            s = by_name.get(name)
            step = {"name": name, "label": label, "state": "pending", "progress": 0.0}
            if s:
                step["state"] = STEP_STATE.get(s.get("state"), "error")
                if step["state"] == "running" and state not in ("queued", "running"):
                    step["state"] = "error"
                if step["state"] == "done":
                    step["progress"] = 1.0
                    if s.get("wall_s") is not None:
                        w = float(s["wall_s"])
                        step["note"] = f"{w:.1f} s" if w < 10 else f"{w / 60:.1f} min" if w >= 120 else f"{w:.0f} s"
                elif step["state"] == "running":
                    step["progress"] = self._stage_progress(name, job_dir, row)
                    step["note"] = row.get("message")
                elif step["state"] == "error" and state == "cancelled":
                    step["note"] = "cancelled"
            elif name in skipped:
                step.update(state="done", progress=1.0, note="reused from an earlier run")
            steps.append(step)
        queue_position = None
        if state == "queued":
            queued = sorted((r for r in self._all_jobs() if r.get("state") == "queued"),
                            key=lambda r: r.get("created_at", 0))
            ids = [r["id"] for r in queued]
            queue_position = ids.index(row["id"]) + 1 if row["id"] in ids else None
        result = None
        if state == "done":
            res = results.build(v, None, row, job_dir, "")
            result = {"count": len(res["events"]) if res else 0}
        log = []
        current = row.get("stage") or (stages[-1]["stage"] if stages else None)
        if current:
            try:
                log = (job_dir / (current + ".log")).read_text(errors="replace").splitlines()[-30:]
            except OSError:
                log = []
        return {"state": state, "steps": steps, "queue_position": queue_position, "result": result,
                "error": row.get("message") if state in ("error", "cancelled") else None, "log": log,
                "message": row.get("message"), "job_id": row["id"], "created_at": row.get("created_at"),
                "interval_s": [row.get("start_s"), row.get("end_s")], "fake": bool(row.get("fake")) or self.fake}

    def _all_jobs(self):
        out = []
        for p in (self.app.data / "jobs").glob("*/job.json"):
            try:
                out.append(json.loads(p.read_text()))
            except (OSError, json.JSONDecodeError):
                continue
        return out

    @staticmethod
    def _stage_progress(name, job_dir, row):
        try:  # the fake pipeline reports every stage
            fake = json.loads((job_dir / "fake-progress.json").read_text())
            if fake.get("stage") == name:
                return round(float(fake["fraction"]), 3)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass
        if name != "observations":
            return 0.0
        start, end = row.get("start_s") or 0.0, row.get("end_s") or 0.0
        try:
            geo = json.loads((job_dir / "observations/geometry_progress.json").read_text())
            if geo.get("total_samples"):
                return round(0.8 + 0.2 * min(1.0, geo["samples"] / geo["total_samples"]), 3)
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            pass
        try:
            prog = json.loads((job_dir / "observations/progress.json").read_text())
            if end > start:
                frac = (float(prog["source_time_s"]) - start) / (end - start)
                return round(max(0.0, min(1.0, frac)) * (0.8 if not prog.get("fake") else 1.0), 3)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass
        return 0.0

    def job(self, v):
        row = self.row(v)
        jobs = self._jobs_for(row["wb_id"])
        return self.job_view(jobs[-1] if jobs else None, v)

    def analyze(self, v, options):
        row = self.row(v)
        wb = self.wb_video(row)
        if not isinstance(options, dict):
            raise ApiError(400, "The analysis options must be a JSON object")
        jobs = self._jobs_for(row["wb_id"])
        if jobs and jobs[-1].get("state") in ("queued", "running"):
            return self.job_view(jobs[-1], v)
        duration = float(wb["duration_s"])
        confirmed = self._calibrations(row["wb_id"])
        if not confirmed:
            raise ApiError(409, f"{v} has no confirmed calibration: align the rink on both cameras, check it "
                                "and save it before analysing.")
        latest = confirmed[0]
        start = options.get("start_s", max(0.0, float(latest["valid_interval_s"][0])))
        end = options.get("end_s", min(duration, float(latest["valid_interval_s"][1])))
        try:
            start, end = float(start), min(duration, float(end))
        except (TypeError, ValueError):
            raise ApiError(400, "start_s and end_s must be numbers of seconds") from None
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ApiError(400, "Choose an analysis interval inside the video (start_s < end_s)")
        if options.get("calibration_ids"):
            ids = [str(i) for i in options["calibration_ids"]]
        else:
            covering = [r for r in confirmed if float(r["valid_interval_s"][0]) <= start + 1e-6
                        and float(r["valid_interval_s"][1]) >= min(end, duration) - 1e-6]
            if not covering:
                raise ApiError(409, f"No confirmed calibration of {v} covers {start:.1f}–{end:.1f} s: calibrate "
                                    "that interval, or analyse the interval a calibration covers.")
            ids = [covering[0]["id"]]
        health = self.health()
        if not health["ready"]:
            raise ApiError(503, "The analysis cannot run here: " + " ".join(health["problems"]))
        request = {"video_id": row["wb_id"], "start_s": start, "end_s": end, "calibration_ids": ids,
                   "name": row["id"]}
        teams = options.get("teams")
        if teams is not None:
            if not (isinstance(teams, list) and len(teams) == 2 and all(isinstance(t, str) for t in teams)):
                raise ApiError(400, "teams must be two names: red, then yellow")
            request["teams"] = [t.strip() for t in teams]
        try:
            created = self.app.submit(request)
        except Unavailable as exc:
            raise ApiError(503, str(exc)) from None
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise ApiError(400, str(exc)) from None
        return self.job_view(json.loads((self.app.data / "jobs" / created["id"] / "job.json").read_text()), v)

    def cancel(self, v):
        row = self.row(v)
        jobs = self._jobs_for(row["wb_id"])
        if not jobs:
            raise ApiError(404, f"{v} has no analysis to cancel")
        latest = jobs[-1]
        if latest.get("state") in ("queued", "running"):
            try:
                self.app.cancel(latest["id"])
            except ValueError as exc:
                raise ApiError(409, str(exc)) from None
            latest = json.loads((self.app.data / "jobs" / latest["id"] / "job.json").read_text())
        return self.job_view(latest, v)

    def results(self, v):
        row = self.row(v)
        wb = self.wb_video(row)
        done = self._latest_done(self._jobs_for(row["wb_id"]))
        if not done:
            raise ApiError(404, f"{v} has no results yet")
        res = results.build(v, wb.get("duration_s"), done, self.app.data / "jobs" / done["id"],
                            f"result-files/{v}/")
        if res is None:
            raise ApiError(404, f"{v} has no results yet")
        return res

    def result_file(self, v, rel):
        row = self.row(v)
        done = self._latest_done(self._jobs_for(row["wb_id"]))
        if not done:
            raise ApiError(404, f"{v} has no results yet")
        base = (self.app.data / "jobs" / done["id"] / "result").resolve()
        target = (base / rel).resolve()
        if not target.is_relative_to(base) or any(part.startswith(".") for part in target.relative_to(base).parts):
            raise ApiError(404, "No such result file")
        if not target.is_file():
            raise ApiError(404, "No such result file")
        return target, row

    # ---------- calibration ----------

    def _calib_record(self, v, record):
        """A workbench calibration record for the page: frame image URLs through this API."""
        out = json.loads(json.dumps(record))
        for panel in (out.get("panels") or {}).values():
            if isinstance(panel.get("frame"), dict):
                panel["frame"] = self._frame_view(v, panel["frame"])
        return out

    @staticmethod
    def _frame_view(v, frame):
        frame = dict(frame)
        if frame.get("id"):
            frame["image_url"] = f"calib/frame-image?v={v}&id={frame['id']}"
        frame.pop("image_path", None)
        return frame

    def calib_info(self, v):
        row = self.row(v)
        wb = self.wb_video(row)
        try:
            saved = self.app.calibrations.list(row["wb_id"])
        except (OSError, ValueError, KeyError):
            saved = []
        problems = []
        if not self.app.full_calibration and not self.fake:
            problems.append("Checking a calibration needs " + ", ".join(calibration_packages_missing())
                            + " in the service's Python; frames can be loaded and aligned, but not checked or saved.")
        return {"id": v, "duration_s": wb.get("duration_s"), "fps": wb.get("fps"), "size_px": wb.get("size_px"),
                "layout": "left_right_split_screen", "panels": ["left", "right"],
                "can_check": self.app.full_calibration or self.fake,
                "method": "workbench" if self.app.full_calibration else ("fake" if self.fake else "unavailable"),
                "problems": problems,
                "calibrations": [self._calib_record(v, r) for r in saved],
                "usable": [r["id"] for r in self._calibrations(row["wb_id"])]}

    def calib_frame(self, v, body):
        row = self.row(v)
        try:
            record = self.app.calibrations.frame({"video_id": row["wb_id"], "time_s": body.get("time_s", 0)})
        except Unavailable as exc:
            raise ApiError(503, str(exc)) from None
        except (ValueError, TypeError, KeyError) as exc:
            raise ApiError(400, str(exc)) from None
        return self._frame_view(v, record)

    def frame_image(self, v, frame_id):
        row = self.row(v)
        wb = self.wb_video(row)
        if not isinstance(frame_id, str) or not re.fullmatch(r"[a-f0-9]{12}", frame_id):
            raise ApiError(400, "Give a frame id")
        folder = self.app.data / "calibrations" / "frames"
        try:
            record = json.loads((folder / (frame_id + ".json")).read_text())
        except (OSError, json.JSONDecodeError):
            raise ApiError(404, "No such calibration frame") from None
        if record.get("source_sha256") != wb["source_sha256"]:
            raise ApiError(404, "No such calibration frame")
        path = folder / (frame_id + ".png")
        if not path.is_file():
            raise ApiError(404, "No such calibration frame")
        return path

    def calib_preview(self, v, body):
        row = self.row(v)
        wb = self.wb_video(row)
        panels = body.get("panels")
        if not isinstance(panels, dict):
            raise ApiError(400, "Send panels: {left: {frame_id, template_parameters}, right: {...}}")
        interval = body.get("valid_interval_s") or [0.0, wb["duration_s"]]
        request = {"video_id": row["wb_id"], "valid_interval_s": interval, "panels": panels,
                   "prediction_visible_during_annotation": True}
        try:
            return self._calib_record(v, self.app.calibrations.preview(request))
        except Unavailable as exc:
            raise ApiError(503, str(exc)) from None
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            raise ApiError(400, str(exc)) from None

    def calib_confirm(self, v, body):
        self.row(v)
        request = {"preview_id": body.get("preview_id"), "confirmed": body.get("confirmed") is True,
                   "reviewer": body.get("reviewer", ""), "operator_kind": body.get("operator_kind", "human")}
        try:
            return self._calib_record(v, self.app.calibrations.confirm(request))
        except Unavailable as exc:
            raise ApiError(503, str(exc)) from None
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            raise ApiError(400, str(exc)) from None

    def hog_edit(self, body):
        try:
            from prototype.rink_template import edit_hog_handle
        except ImportError:
            raise ApiError(503, "Moving the hog line needs " + ", ".join(calibration_packages_missing() or ["SciPy"])
                                + " in the service's Python; align with the other handles.") from None
        try:
            return edit_hog_handle(body["parameters"], body["panel"], body["target_native_px"],
                                   body.get("maximum_house_drift_px", 12), body.get("house_parameters"))
        except (ValueError, TypeError, KeyError) as exc:
            raise ApiError(400, str(exc)) from None

    def template_script(self):
        return self.app.root / "prototype" / "calibration_template.js"
