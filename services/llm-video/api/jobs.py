"""Analysis jobs: a queue run one at a time, each a pipeline subprocess.

A job starts ``pipeline_runner.py`` with the pipeline's interpreter and
turns its ``@@csd`` event lines into the contract's Job (steps with
progress, log, error). One job runs at a time (the YOLO stages and a local
model share the GPU); the others wait in the queue. Cancelling a running
job stops the subprocess and its children; the batch keeps every clip
classified so far, and the next analysis resumes it.
"""

from __future__ import annotations

import collections
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .config import RUNNER, SRC_DIR
from .pipeline_runner import PREFIX, STEPS
from .store import BATCHES_DIRNAME, atomic_write, now_iso, read_json


if TYPE_CHECKING:
    from .config import Settings


LOG_LINES = 300
KILL_GRACE_S = 5.0


class Job:
    """One analysis of one video."""

    def __init__(
        self,
        vid: str,
        video: Path,
        options: dict,
        secrets: dict,
        reuse_run: Path | None = None,
    ) -> None:
        """A queued job; secrets go to the subprocess env, never to JSON."""
        self.vid = vid
        self.video = video
        self.reuse_run = reuse_run
        self.run_path: str | None = None
        self.options = options
        self._secrets = secrets
        self.state = "queued"
        self.steps = [
            {"name": n, "label": label, "state": "pending", "progress": 0.0}
            for n, label in STEPS
        ]
        self.log: collections.deque[str] = collections.deque(maxlen=LOG_LINES)
        self.error: str | None = None
        self.result: dict | None = None
        self.run_dir: str | None = None
        self.batch: str | None = None
        self.created_at = now_iso()
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.cancel_requested = False

    @property
    def active(self) -> bool:
        """True while queued or running."""
        return self.state in ("queued", "running")

    def scrub(self, text: str) -> str:
        """Hide a typed API key should any output ever echo it."""
        for value in self._secrets.values():
            if value and len(value) >= 6:
                text = text.replace(value, "***")
        return text

    def secret_env(self) -> dict[str, str]:
        """API keys typed for this run, as env vars for the subprocess."""
        return {k: v for k, v in self._secrets.items() if v}

    def step(self, name: str) -> dict | None:
        """The step dict of that name."""
        return next((s for s in self.steps if s["name"] == name), None)

    def to_dict(self, queue_position: int | None) -> dict:
        """The contract's Job."""
        return {
            "state": self.state,
            "steps": [dict(s) for s in self.steps],
            "queue_position": queue_position,
            "result": self.result,
            "error": self.error,
            "log": list(self.log),
            "options": self.options,
            "run_dir": self.run_dir,
            "batch": self.batch,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "cancel_requested": self.cancel_requested,
        }


class JobManager:
    """The queue of jobs and the worker thread that runs them."""

    def __init__(self, settings: Settings) -> None:
        """Start the worker thread."""
        self.settings = settings
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._queue: collections.deque[Job] = collections.deque()
        self._latest: dict[str, Job] = {}
        self._stopping = False
        self._thread = threading.Thread(
            target=self._work, name="csd-jobs", daemon=True
        )
        self._thread.start()

    # -- queries -----------------------------------------------------------

    def latest(self, vid: str) -> Job | None:
        """The latest job of a video since the service started."""
        with self._lock:
            return self._latest.get(vid)

    def job_dict(self, vid: str) -> dict | None:
        """The latest job of a video as the contract's Job."""
        with self._lock:
            job = self._latest.get(vid)
            if job is None:
                return None
            pos = None
            if job.state == "queued":
                pos = next(
                    (i for i, j in enumerate(self._queue, 1) if j is job),
                    None,
                )
            return job.to_dict(pos)

    def forget(self, vid: str) -> bool:
        """Drop a video's latest job (its video is being deleted).

        False, and nothing dropped, while that job is queued or running.
        """
        with self._lock:
            job = self._latest.get(vid)
            if job is not None and job.active:
                return False
            self._latest.pop(vid, None)
            return True

    # -- control -----------------------------------------------------------

    def submit(
        self,
        vid: str,
        video: Path,
        options: dict,
        secrets: dict,
        reuse_run: Path | None,
    ) -> Job | None:
        """Queue a job; None when the video already has an active one."""
        with self._cv:
            cur = self._latest.get(vid)
            if cur is not None and cur.active:
                return None
            job = Job(vid, video, options, secrets, reuse_run)
            if reuse_run is not None:
                job.run_dir = reuse_run.name
            self._latest[vid] = job
            self._queue.append(job)
            self._cv.notify_all()
            return job

    def cancel(self, vid: str) -> Job | None:
        """Cancel a video's queued or running job."""
        with self._cv:
            job = self._latest.get(vid)
            if job is None or not job.active:
                return job
            job.cancel_requested = True
            if job.state == "queued":
                with contextlib.suppress(ValueError):
                    self._queue.remove(job)
                job.state = "cancelled"
                job.finished_at = now_iso()
                job.log.append("cancelled before it started")
                return job
            proc = job.proc
        if proc is not None:
            _terminate(proc)
        return job

    def shutdown(self) -> None:
        """Stop the worker and any running pipeline."""
        with self._cv:
            self._stopping = True
            running = [
                j for j in self._latest.values() if j.state == "running"
            ]
            self._cv.notify_all()
        for job in running:
            job.cancel_requested = True
            if job.proc is not None:
                _terminate(job.proc)

    # -- worker ------------------------------------------------------------

    def _work(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._stopping:
                    self._cv.wait()
                if self._stopping:
                    return
                job = self._queue.popleft()
                job.state = "running"
                job.started_at = now_iso()
            try:
                self._run(job)
            except Exception as e:  # noqa: BLE001
                # Thread boundary: a failure must end the job, not the queue.
                with self._lock:
                    job.state = "error"
                    job.error = f"{type(e).__name__}: {e}"
                    job.finished_at = now_iso()

    def _command(self, job: Job) -> list[str]:
        s = self.settings
        video = job.video
        reuse = job.reuse_run
        spec = dict(job.options)
        spec["extract_fps"] = s.extract_fps
        spec["device"] = s.device
        if s.weights.is_file():
            spec["weights"] = str(s.weights)
        # The fake runner needs nothing but the standard library.
        python = sys.executable if s.fake else s.python
        cmd = [
            python,
            str(RUNNER),
            "--video",
            str(video),
            "--runs-dir",
            str(s.runs_dir),
            "--spec",
            json.dumps(spec),
        ]
        if reuse is not None:
            cmd += ["--run-dir", str(reuse)]
        if s.fake:
            cmd += ["--fake", "--fake-delay", f"{s.fake_delay:g}"]
        return cmd

    def _env(self, job: Job) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(SRC_DIR)
        env.update(job.secret_env())
        return env

    def _run(self, job: Job) -> None:
        cmd = self._command(job)
        job.log.append(
            "pipeline: "
            + ("FAKE " if self.settings.fake else "")
            + f"{RUNNER.name}"
        )
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=self._env(job),
                cwd=str(SRC_DIR.parent),
                start_new_session=True,
            )
        except OSError as e:
            with self._lock:
                job.state = "error"
                job.error = (
                    f"cannot start the pipeline's Python "
                    f"({self.settings.python}): {e}"
                )
                job.finished_at = now_iso()
            return
        with self._lock:
            job.proc = proc
            cancelled = job.cancel_requested
        if cancelled:
            _terminate(proc)
        stdout = proc.stdout
        if stdout is not None:
            for raw in stdout:
                self._line(job, raw.rstrip("\n"))
        code = proc.wait()
        with self._lock:
            job.proc = None
            job.finished_at = now_iso()
            if job.cancel_requested:
                job.state = "cancelled"
                for st in job.steps:
                    if st["state"] == "running":
                        st["state"] = "error"
                        st["note"] = "cancelled"
                job.log.append("cancelled")
            elif job.error is not None or code != 0:
                job.state = "error"
                if job.error is None:
                    job.error = f"the pipeline stopped (exit code {code})"
                for st in job.steps:
                    if st["state"] == "running":
                        st["state"] = "error"
            else:
                job.state = "done"
                for st in job.steps:
                    if st["state"] == "running":
                        st["state"] = "done"
                        st["progress"] = 1.0
        if job.state == "cancelled":
            self._mark_paused(job)

    def _line(self, job: Job, line: str) -> None:
        line = job.scrub(line)
        if not line.startswith(PREFIX):
            if line.strip():
                with self._lock:
                    job.log.append(line)
            return
        try:
            ev = json.loads(line[len(PREFIX) :])
        except ValueError:
            with self._lock:
                job.log.append(line)
            return
        if not isinstance(ev, dict):
            return
        with self._lock:
            self._apply(job, ev)

    @staticmethod
    def _apply(job: Job, ev: dict) -> None:
        kind = ev.get("ev")
        st = job.step(str(ev.get("name", "")))
        if kind == "step" and st is not None:
            state = ev.get("state")
            if state == "running":
                for other in job.steps:
                    if other is st:
                        break
                    if other["state"] == "running":
                        other["state"] = "done"
                        other["progress"] = 1.0
                st["state"] = "running"
            elif state in ("done", "error"):
                st["state"] = state
                if state == "done":
                    st["progress"] = 1.0
            if ev.get("note"):
                st["note"] = str(ev["note"])
        elif kind == "progress" and st is not None:
            try:
                done, total = int(ev["done"]), int(ev["total"])
            except (KeyError, TypeError, ValueError):
                return
            if st["state"] == "pending":
                st["state"] = "running"
            st["progress"] = round(min(1.0, done / total), 4) if total else 0
            if st["name"] == "classify" or "note" not in st:
                st["detail"] = f"{done}/{total}"
        elif kind == "note" and st is not None:
            st["note"] = str(ev.get("note", ""))
        elif kind == "log":
            job.log.append(str(ev.get("line", "")))
        elif kind == "run_dir":
            path = str(ev.get("path", ""))
            job.run_dir = Path(path).name or path
            job.run_path = path
        elif kind == "batch":
            job.batch = str(ev.get("id", ""))
        elif kind == "result":
            job.result = {
                "count": ev.get("n_yes"),
                "clips": ev.get("total"),
                "errors": ev.get("n_errors"),
                "pending": ev.get("n_pending"),
                "status": ev.get("status"),
            }
            total = ev.get("total") or 0
            if total and ev.get("n_errors") == total:
                job.error = (
                    "the model answered no clip: "
                    + str(ev.get("first_error") or "unknown error")
                )
            elif ev.get("n_pending"):
                job.log.append(
                    f"{ev['n_pending']} clips errored; analyse again to "
                    "retry them (the others are kept)"
                )
        elif kind == "error":
            job.error = str(ev.get("message") or "the pipeline failed")

    def _mark_paused(self, job: Job) -> None:
        """A cancelled batch reads as paused (resumable) in its file."""
        path = job.run_path
        if not path or not job.batch:
            return
        f = Path(path) / BATCHES_DIRNAME / f"{job.batch}.json"
        doc = read_json(f)
        if isinstance(doc, dict) and doc.get("status") == "running":
            doc["status"] = "paused"
            doc["updated_at"] = now_iso()
            with contextlib.suppress(OSError):
                atomic_write(f, json.dumps(doc, indent=2))


def _terminate(proc: subprocess.Popen[str]) -> None:
    """Stop a pipeline subprocess and its children (its process group)."""
    if proc.poll() is not None:
        return

    def kill() -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGTERM)
        deadline = time.monotonic() + KILL_GRACE_S
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)

    threading.Thread(target=kill, daemon=True).start()
