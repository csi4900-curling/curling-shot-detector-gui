#!/usr/bin/env python3
"""Run the pipeline for one video and report progress as JSON lines.

The web service starts this script as a subprocess with the pipeline's
interpreter (the project's .venv, or CSD_PIPELINE_PYTHON). It runs the same
stages as the desktop GUI, through the same functions:

  split + frames   preprocess_video.split_video, vp_common.extract_frames
                   (the Preprocess tab's PreprocessWorker)
  cut pipeline     stone_motion, cut_stone_probe, cut_conf_test, cut_clips
                   main(argv) with the CutClipsWorker's arguments
  contact sheets   clip_sheet.make_sheet for every clip of cut_clips_final
  classification   classify_curling.classify_one(_gemini) per clip, saved
                   after every clip in <run>/gui_batches/<id>.json (the
                   Analyze tab's batch format, so the desktop GUI can open,
                   resume and override a batch started from the web) and,
                   once complete, the CLI-format results_*.json

The GUI's sixth cut stage (preview clips) is skipped: the web page plays
the source video itself.

Every line meant for the service starts with ``@@csd `` followed by one
JSON object: {"ev": "step"|"progress"|"note"|"log"|"run_dir"|"batch"|
"result"|"error", ...}. Anything else on stdout/stderr is shown as log.

``--fake`` writes a plausible run (clip manifest, contact sheets made with
ffmpeg when it is there, batch state, results) without YOLO or a model; it
needs nothing but the standard library. It is for tests and for trying the
page, never the default.

API keys are never passed on the command line: the classifier reads
OPENAI_API_KEY / GEMINI_API_KEY from the environment or .env.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import contextlib
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
CLIP_SET = "cut_clips_final"
CLIP_LENGTH = 10.0  # cut_clips.py assumes 10 s source clips
BATCHES_DIRNAME = "gui_batches"
RUN_INFO_FILENAME = "run_info.json"
PREFIX = "@@csd "

# (name, label) of every step, in order; the service shows them as the
# Job's checklist.
STEPS = (
    ("split", "Split into 10 s clips"),
    ("frames", "Extract frames"),
    ("stones", "Find stones (YOLO)"),
    ("cuts", "Detect camera cuts"),
    ("cutconf", "Score cut frames (YOLO)"),
    ("clips", "Build the clip set"),
    ("sheets", "Contact sheets"),
    ("classify", "Ask the vision model"),
)
PREPROCESS_STEPS = tuple(name for name, _label in STEPS[:-1])

# Same patterns as app/batch.py's _EmitWriter: "[3/836] ..." per-item lines
# and tqdm bars carry progress; scenedetect's bar carries the cut count.
PROGRESS_LINE_RE = re.compile(r"^\[(\d+)/(\d+)\]")
TQDM_LINE_RE = re.compile(r"\|\s*(\d+)/(\d+)")
DETECTED_RE = re.compile(r"Detected:\s*(\d+)")
SM_RULES_RE = re.compile(r"^R[123]_")

_OUT = sys.stdout


class StageError(RuntimeError):
    """A stage failed; the message is shown to the user."""


def emit(ev: str, **fields: object) -> None:
    """Send one event line to the service."""
    _OUT.write(PREFIX + json.dumps({"ev": ev, **fields}) + "\n")
    _OUT.flush()


def now_iso() -> str:
    """The current UTC time, ISO-8601 to the second (as app/batch.py)."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def atomic_write(path: Path, text: str) -> None:
    """Write a file through a temp file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def unique_run_dir(runs_dir: Path, stem: str) -> Path:
    """A fresh run dir name, as preprocess_video.unique_run_dir makes."""
    base = f"{stem}_{datetime.now(UTC):%Y%m%d_%H%M%S}"
    run_dir = runs_dir / base
    i = 1
    while run_dir.exists():
        run_dir = runs_dir / f"{base}_{i}"
        i += 1
    return run_dir


def write_run_info(
    run_dir: Path, video: Path, clip_length: float, n_clips: int
) -> None:
    """run_info.json, as app/batch.write_run_info writes it."""
    atomic_write(
        run_dir / RUN_INFO_FILENAME,
        json.dumps(
            {
                "source_video": str(video),
                "clip_length": clip_length,
                "n_clips": n_clips,
                "created_at": now_iso(),
            },
            indent=2,
        ),
    )


class _EventWriter:
    """Route a stage's printed output to progress, note and log events."""

    def __init__(
        self, step: str, transform: Callable[[str], str] | None = None
    ) -> None:
        self._step = step
        self._transform = transform
        self._buf = ""
        self._last: str | None = None

    def write(self, s: str) -> int:
        self._buf += s.replace("\r", "\n")
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if not line.strip() or line == self._last:
                continue
            self._last = line
            if self._transform is not None:
                line = self._transform(line)
            m = PROGRESS_LINE_RE.match(line) or TQDM_LINE_RE.search(line)
            if m is not None:
                emit(
                    "progress",
                    name=self._step,
                    done=int(m.group(1)),
                    total=int(m.group(2)),
                )
                dm = DETECTED_RE.search(line)
                if dm is not None:
                    emit(
                        "note",
                        name=self._step,
                        note=f"{dm.group(1)} cuts detected",
                    )
            elif not SM_RULES_RE.search(line):
                emit("log", line=line)
        return len(s)

    def flush(self) -> None:
        """Nothing to flush; a partial line waits in the buffer."""

    encoding = "utf-8"

    @staticmethod
    def isatty() -> bool:
        """Not a terminal: progress bars print plain updates."""
        return False


def _trim_motion_settings(line: str) -> str:
    """Drop stone_motion's motion-tuning flags (as app/batch.py does)."""
    return re.sub(r" min_conf=.*$", "", line)


def run_stage(
    step: str,
    fn: Callable[[list[str]], None],
    argv: list[str],
    transform: Callable[[str], str] | None = None,
) -> None:
    """Run one CLI main(argv) with its output turned into events."""
    emit("step", name=step, state="running")
    writer = _EventWriter(step, transform)
    try:
        with (
            contextlib.redirect_stdout(writer),
            contextlib.redirect_stderr(writer),
        ):
            fn(argv)
    except SystemExit as e:
        if e.code not in (None, 0):
            msg = f"{step}: {e.code}"
            raise StageError(msg) from None
    writer.write("\n")
    emit("step", name=step, state="done")


def release_gpu() -> None:
    """Return CUDA memory held by a finished YOLO stage."""
    gc.collect()
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Preprocessing (real)
# --------------------------------------------------------------------------- #


def preprocess(video: Path, runs_dir: Path, spec: dict) -> Path:
    """Split, extract frames, run the cut pipeline and build sheets."""
    import preprocess_video as pv  # noqa: PLC0415
    import vp_common as vpc  # noqa: PLC0415

    emit("step", name="split", state="running")

    def split_progress(i: int, n: int) -> None:
        emit("progress", name="split", done=i - 1, total=n)

    try:
        run_dir, clips = pv.split_video(
            video, CLIP_LENGTH, runs_dir, progress=split_progress
        )
    except SystemExit as e:
        raise StageError(str(e.code)) from None
    except subprocess.CalledProcessError as e:
        msg = f"ffmpeg could not cut the video (exit code {e.returncode})"
        raise StageError(msg) from None
    emit("run_dir", path=str(run_dir))
    write_run_info(run_dir, video, CLIP_LENGTH, len(clips))
    emit("step", name="split", state="done", note=f"{len(clips)} clips")

    fps = float(spec.get("extract_fps") or 1.0)
    emit("step", name="frames", state="running")
    errors: list[str] = []
    for i, c in enumerate(clips, 1):
        try:
            vpc.extract_frames(c, fps, 4)
        except (OSError, RuntimeError) as e:
            errors.append(f"{c.parent.name}: {e}")
            emit("log", line=f"{c.parent.name}: FAILED: {e}")
        emit("progress", name="frames", done=i, total=len(clips))
    if errors and len(errors) == len(clips):
        msg = "frame extraction failed for every clip"
        raise StageError(msg)
    note = f"{len(errors)} clips failed" if errors else f"{fps:g} fps"
    emit("step", name="frames", state="done", note=note)

    cut_pipeline(run_dir, video, spec)
    return run_dir


def cut_pipeline(run_dir: Path, video: Path, spec: dict) -> None:
    """The CutClipsWorker's stages 1-5 with the same arguments."""
    import clip_sheet as cs  # noqa: PLC0415
    import cut_clips as cutclips  # noqa: PLC0415
    import cut_conf_test as cct  # noqa: PLC0415
    import cut_stone_probe as csp  # noqa: PLC0415
    import stone_motion as sm  # noqa: PLC0415
    import vp_common as vpc  # noqa: PLC0415

    device = str(spec.get("device") or "auto")
    weights = (
        ["--weights", str(spec["weights"])] if spec.get("weights") else []
    )
    # OpenCV cannot decode AV1 (same choice as the Preprocess tab).
    codec = vpc.probe_codec(video)
    if codec in ("av1", "av01") or (
        codec is None and video.suffix.lower() == ".webm"
    ):
        backend = "pyav"
    else:
        backend = "opencv"
    emit("log", line=f"decode backend: {backend} (codec: {codec or '?'})")

    out_dir = run_dir / CLIP_SET
    run_stage(
        "stones",
        sm.main,
        [str(run_dir), "--save-boxes", "--device", device, *weights],
        _trim_motion_settings,
    )
    release_gpu()
    run_stage(
        "cuts",
        csp.main,
        [str(run_dir), "--video", str(video), "--backend", backend],
    )
    run_stage(
        "cutconf", cct.main, [str(run_dir), "--device", device, *weights]
    )
    release_gpu()
    run_stage(
        "clips",
        cutclips.main,
        [
            str(run_dir),
            "--probe",
            str(run_dir / "cut_probe.json"),
            "--high-conf",
            "0.85",
            "--single-box",
            "0.70",
            "--max-stones",
            "2",
            "--drop-overlap-earlier",
            "--output-dir",
            str(out_dir),
        ],
    )

    emit("step", name="sheets", state="running")
    clip_dirs = sorted(
        d for d in out_dir.iterdir() if d.is_dir() and vpc.find_frames(d)
    )
    writer = _EventWriter("sheets")
    for n, d in enumerate(clip_dirs, 1):
        with contextlib.redirect_stdout(writer):
            outs = cs.make_sheet(d)
        if not outs:
            msg = f"sheet build failed for {d.name}"
            raise StageError(msg)
        emit("progress", name="sheets", done=n, total=len(clip_dirs))
    emit("step", name="sheets", state="done", note=f"{len(clip_dirs)}")


# --------------------------------------------------------------------------- #
# Classification batches (the Analyze tab's format)
# --------------------------------------------------------------------------- #


def clip_dirs_of(run_dir: Path) -> list[Path]:
    """The clips of the run's clip set, in manifest order."""
    set_dir = run_dir / CLIP_SET
    if not set_dir.is_dir():
        return []
    return sorted(
        d
        for d in set_dir.iterdir()
        if d.is_dir()
        and (
            any(d.glob("frame_*.jp*g"))
            or (d / "sheet.jpg").is_file()
        )
    )


def batch_path(run_dir: Path, batch_id: str) -> Path:
    """The state file of a batch."""
    return run_dir / BATCHES_DIRNAME / f"{batch_id}.json"


def save_batch(doc: dict) -> None:
    """Persist a batch state (updated_at refreshed)."""
    doc["updated_at"] = now_iso()
    atomic_write(
        batch_path(Path(doc["run_dir"]), doc["id"]),
        json.dumps(doc, indent=2),
    )


def find_resumable(run_dir: Path, settings: dict) -> dict | None:
    """The newest unfinished batch with the same backend and input mode."""
    bdir = run_dir / BATCHES_DIRNAME
    if not bdir.is_dir():
        return None
    docs: list[tuple[str, int, dict]] = []
    for p in bdir.glob("*.json"):
        if p.name.endswith(".overrides.json"):
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            mtime = p.stat().st_mtime_ns
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(doc, dict) and isinstance(doc.get("results"), dict):
            docs.append((doc.get("updated_at") or "", mtime, doc))
    docs.sort(key=lambda t: (t[0], t[1]), reverse=True)
    for _u, _m, doc in docs[:1]:
        s = doc.get("settings") or {}
        same = (
            doc.get("status") != "done"
            and (s.get("backend") or "openai") == settings["backend"]
            and s.get("mode") == settings["mode"]
            and (not settings["model"] or s.get("model") == settings["model"])
        )
        if same:
            return doc
    return None


def new_batch(run_dir: Path, settings: dict, clips: list[Path]) -> dict:
    """A new batch state (BatchState.to_dict's shape), saved."""
    slug = (settings["model"] or "auto").replace("/", "_")
    base = f"{slug}_{settings['thinking']}_{datetime.now(UTC):%Y%m%d_%H%M%S}"
    batch_id = base
    i = 1
    while batch_path(run_dir, batch_id).exists():
        batch_id = f"{base}_{i}"
        i += 1
    created = now_iso()
    doc = {
        "id": batch_id,
        "run_dir": str(run_dir.resolve()),
        "created_at": created,
        "updated_at": created,
        "status": "running",
        "elapsed_s": 0.0,
        "settings": dict(settings),
        "clips": [str(c) for c in clips],
        "results": {},
    }
    save_batch(doc)
    return doc


def pending_clips(doc: dict) -> list[Path]:
    """Clips without a completed (non-error) record."""
    res = doc["results"]
    return [
        Path(c)
        for c in doc["clips"]
        if not (Path(c).name in res and not res[Path(c).name].get("error"))
    ]


def write_final_results(doc: dict) -> Path:
    """The CLI-format results JSON (as BatchWorker._write_final_results)."""
    s = doc["settings"]
    run_dir = Path(doc["run_dir"])
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    name = f"results_{s['model'].replace('/', '_')}_{s['thinking']}_{ts}.json"
    results = [doc["results"][Path(c).name] for c in doc["clips"]]
    out = run_dir / name
    atomic_write(
        out,
        json.dumps(
            {
                "run": {
                    "timestamp_utc": now_iso(),
                    "backend": s.get("backend") or "openai",
                    "endpoint": s["endpoint"],
                    "model": s["model"],
                    "model_source": s.get("model_source", "flag"),
                    "mode": s["mode"],
                    "fps": s["fps"],
                    "temperature": s.get("temperature"),
                    "max_tokens": s.get("max_tokens") or None,
                    "thinking": {"level": s["thinking"]},
                    "concurrency": s["concurrency"],
                    "system_prompt_file": str(s["system_prompt"]),
                    "n_clips": len(results),
                    "n_yes": sum(
                        1 for r in results if r["is_curling_throw"] is True
                    ),
                    "n_no": sum(
                        1 for r in results if r["is_curling_throw"] is False
                    ),
                    "n_errors": sum(1 for r in results if r.get("error")),
                    "elapsed_s": round(doc["elapsed_s"], 1),
                },
                "results": results,
            },
            indent=2,
        ),
    )
    return out


def batch_settings(spec: dict, prompt: str) -> dict:
    """The Analyze tab's settings dict (no API key: it stays in the env)."""
    return {
        "backend": spec["backend"],
        "endpoint": spec["endpoint"],
        "model": spec.get("model") or None,
        "api_key": None,
        "mode": spec["mode"],
        "fps": float(spec["fps"]),
        "jpeg_q": 4,
        "temperature": None,
        "max_tokens": 0,
        "thinking": spec["thinking"],
        "extra_body": None,
        "concurrency": int(spec["concurrency"]),
        "timeout": float(spec["timeout"]),
        "retries": int(spec["retries"]),
        "system_prompt": prompt,
        "source": "web",
    }


def run_batch(
    doc: dict, classify: Callable[[Path], dict], concurrency: int
) -> None:
    """Classify the pending clips, saving after each, reporting progress."""
    total = len(doc["clips"])
    done = total - len(pending_clips(doc))
    emit("progress", name="classify", done=done, total=total)
    t0 = time.monotonic()
    words = {True: "YES", False: "no ", None: "?  "}
    with cf.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = {ex.submit(classify, c): c for c in pending_clips(doc)}
        for f in cf.as_completed(futs):
            c = futs[f]
            rec = f.result()
            doc["results"][c.name] = rec
            save_batch(doc)
            done += 1
            conf = rec.get("confidence")
            err = rec.get("error")
            emit(
                "log",
                line=(
                    f"[{done}/{total}] {c.name} -> "
                    f"{words[rec.get('is_curling_throw')]}"
                    + (f" conf={conf}" if conf is not None else "")
                    + (f"  ERROR: {err}" if err else "")
                ),
            )
            emit("progress", name="classify", done=done, total=total)
    doc["elapsed_s"] = float(doc.get("elapsed_s") or 0.0) + (
        time.monotonic() - t0
    )


def finish_batch(doc: dict) -> None:
    """Close a batch: status, final results file, result event."""
    still = pending_clips(doc)
    doc["status"] = "paused" if still else "done"
    save_batch(doc)
    out = write_final_results(doc) if not still else None
    recs = list(doc["results"].values())
    n_yes = sum(1 for r in recs if r.get("is_curling_throw") is True)
    n_err = sum(1 for r in recs if r.get("error"))
    first_error = next((r["error"] for r in recs if r.get("error")), None)
    emit(
        "result",
        batch=doc["id"],
        status=doc["status"],
        total=len(doc["clips"]),
        n_yes=n_yes,
        n_errors=n_err,
        n_pending=len(still),
        first_error=first_error,
        results_file=str(out) if out else None,
    )
    note = f"{n_yes} throws of {len(doc['clips'])} clips"
    if still:
        note += f", {len(still)} errored"
    emit("step", name="classify", state="done", note=note)


def classify_real(run_dir: Path, spec: dict) -> None:
    """Classify the clip set like the Analyze tab's BatchWorker."""
    import classify_curling as cc  # noqa: PLC0415
    import requests  # noqa: PLC0415
    import vp_common as vpc  # noqa: PLC0415

    emit("step", name="classify", state="running")
    clips = clip_dirs_of(run_dir)
    settings = batch_settings(spec, str(cc.DEFAULT_PROMPT_FILE))
    backend = settings["backend"]
    headers = {"Content-Type": "application/json"}
    gemini_key = None
    if backend == "gemini":
        gemini_key = cc.resolve_gemini_key(None)
        if not gemini_key:
            msg = (
                "no Gemini API key: set GEMINI_API_KEY in the service's "
                "environment or .env, or type one for this run"
            )
            raise StageError(msg)
    else:
        key = os.environ.get("OPENAI_API_KEY") or vpc.load_env_file(
            cc.ENV_FILE
        ).get("OPENAI_API_KEY")
        if key and key != "your-api-key-here":
            headers["Authorization"] = f"Bearer {key}"

    doc = find_resumable(run_dir, settings) if spec.get("resume") else None
    if doc is not None and [Path(c).name for c in doc["clips"]] != [
        c.name for c in clips
    ]:
        doc = None  # the clip set changed since: start afresh
    if doc is None:
        if not settings["model"]:
            if backend == "gemini":
                settings["model"] = cc.GEMINI_DEFAULT_MODEL
                settings["model_source"] = "default"
            else:
                loaded = cc.detect_loaded_model(settings["endpoint"], headers)
                settings["model"] = loaded[0] if loaded else cc.DEFAULT_MODEL
                settings["model_source"] = (
                    "loaded from server" if loaded else "default (fallback)"
                )
        doc = new_batch(run_dir, settings, clips)
    else:
        emit(
            "log",
            line=f"resuming batch {doc['id']}: "
            f"{len(pending_clips(doc))} clips left",
        )
    doc["status"] = "running"
    save_batch(doc)
    s = doc["settings"]
    emit("batch", id=doc["id"], model=s["model"], backend=backend)
    emit("note", name="classify", note=f"{backend} · {s['model']}")
    emit(
        "log",
        line=f"{len(clips)} clips | backend={backend} "
        f"endpoint={s['endpoint']} model={s['model']} mode={s['mode']}",
    )

    ns = argparse.Namespace(
        model=s["model"],
        endpoint=s["endpoint"],
        mode=s["mode"],
        fps=s["fps"],
        jpeg_q=s["jpeg_q"],
        temperature=None,
        max_tokens=0,
        thinking=s["thinking"],
        extra_body=None,
        retries=s["retries"],
        timeout=s["timeout"],
    )
    prompt = vpc.load_system_prompt(s["system_prompt"])
    url = s["endpoint"].rstrip("/") + "/chat/completions"
    session = requests.Session()

    def classify(c: Path) -> dict:
        if backend == "gemini":
            return cc.classify_one_gemini(session, gemini_key, ns, prompt, c)
        return cc.classify_one(session, url, headers, ns, prompt, c)

    try:
        run_batch(doc, classify, s["concurrency"])
    finally:
        session.close()
    finish_batch(doc)


# --------------------------------------------------------------------------- #
# Fake pipeline (tests and demos)
# --------------------------------------------------------------------------- #

# A 1x1 grey JPEG, for a fake sheet when ffmpeg cannot draw one.
TINY_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAgAAAQABAAD//gAQTGF2YzYwLjMxLjEwMgD/2wBDAAgUFBcUFxsbGxsb"
    "GyAeICEhISAgICAhISEkJCQqKiokJCQhISQkKCgqKi4vLisrKisvLzIyMjw8OTlGRkhWVmf/"
    "xABKAAEAAAAAAAAAAAAAAAAAAAAAAQEAAAAAAAAAAAAAAAAAAAAAEAEAAAAAAAAAAAAAAAAA"
    "AAAAEQEAAAAAAAAAAAAAAAAAAAAA/8AAEQgACAAIAwEiAAIRAAMRAP/aAAwDAQACEQMRAD8A"
    "AA//2Q=="
)


def _probe_duration(video: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(video),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        with contextlib.suppress(ValueError):
            return float(r.stdout.strip())
    return 120.0


def _fake_sheet(video: Path, start: float, out: Path) -> None:
    """A 5x2 contact sheet of the window, or a tiny grey image."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        r = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start:g}",
                "-t",
                f"{CLIP_LENGTH:g}",
                "-i",
                str(video),
                "-vf",
                "fps=1,scale=192:-2,tile=5x2",
                "-frames:v",
                "1",
                "-q:v",
                "5",
                str(out),
            ],
            capture_output=True,
            check=False,
        )
        if r.returncode == 0 and out.is_file() and out.stat().st_size:
            return
    out.write_bytes(TINY_JPEG)


def _fake_steps(names: tuple[str, ...], n: int, delay: float) -> None:
    for name in names:
        emit("step", name=name, state="running")
        for i in range(1, n + 1):
            time.sleep(delay)
            emit("progress", name=name, done=i, total=n)
        emit("step", name=name, state="done", note="fake")


def fake_preprocess(video: Path, runs_dir: Path, delay: float) -> Path:
    """A run dir with a plausible manifest and sheets, without YOLO."""
    duration = _probe_duration(video)
    n_src = max(1, int(-(-duration // CLIP_LENGTH)))
    run_dir = unique_run_dir(runs_dir, video.stem)
    run_dir.mkdir(parents=True)
    emit("run_dir", path=str(run_dir))
    write_run_info(run_dir, video, CLIP_LENGTH, n_src)
    emit("log", line=f"FAKE pipeline: {duration:.1f} s, {n_src} clips")
    _fake_steps(("split", "frames"), n_src, delay)
    _fake_steps(("stones", "cuts", "cutconf"), n_src, delay)

    emit("step", name="clips", state="running")
    fps = 1
    starts = []
    t = 4.0
    while t + CLIP_LENGTH <= duration:
        starts.append(t)
        t += 22.0
    if not starts:
        starts = [0.0]
    out_dir = run_dir / CLIP_SET
    out_dir.mkdir()
    windows = []
    for i, start in enumerate(starts, 1):
        first = int(start * fps) + 1
        n_frames = max(1, int(min(CLIP_LENGTH, duration - start) * fps))
        windows.append(
            {
                "clip": f"c_{i:03d}",
                "from_clip": f"clip_{int(start // CLIP_LENGTH):03d}",
                "cut_time_s": round(start + 0.4, 3),
                "anchor_global_frame": first,
                "source": "cut",
                "source_frames": list(range(first, first + n_frames)),
                "labeled_clips_covered": [],
            }
        )
        (out_dir / f"c_{i:03d}").mkdir()
    atomic_write(
        out_dir / "manifest.json",
        json.dumps(
            {
                "config": {"fps": fps, "fake": True},
                "n_clips": len(windows),
                "windows": windows,
            },
            indent=2,
        ),
    )
    emit("step", name="clips", state="done", note=f"{len(windows)} clips")

    emit("step", name="sheets", state="running")
    for i, (w, start) in enumerate(zip(windows, starts, strict=True), 1):
        _fake_sheet(video, start, out_dir / w["clip"] / "sheet.jpg")
        emit("progress", name="sheets", done=i, total=len(windows))
    emit("step", name="sheets", state="done", note="fake")
    return run_dir


def classify_fake(run_dir: Path, spec: dict, delay: float) -> None:
    """Deterministic fake verdicts in the real batch format."""
    emit("step", name="classify", state="running")
    clips = clip_dirs_of(run_dir)
    settings = batch_settings(spec, "fake prompt")
    settings["model"] = settings["model"] or "fake-model"
    settings["model_source"] = "fake"
    doc = find_resumable(run_dir, settings) if spec.get("resume") else None
    if doc is None:
        doc = new_batch(run_dir, settings, clips)
    emit("batch", id=doc["id"], model=settings["model"], backend="fake")
    emit("note", name="classify", note=f"fake · {settings['model']}")

    def classify(c: Path) -> dict:
        time.sleep(delay)
        i = int(re.sub(r"\D", "", c.name) or 0)
        throw = i % 3 != 0
        conf = round(0.55 + 0.04 * ((i * 7) % 10), 2)
        return {
            "clip": str(c),
            "is_curling_throw": throw,
            "confidence": conf,
            "reason": (
                "fake: a stone leaves the stick and slides down the sheet"
                if throw
                else "fake: players talking, no stone in motion"
            ),
            "description": f"fake description of {c.name}",
            "thinking_text": None,
            "raw_answer": None,
            "input_mode_used": f"{settings['mode']} (fake)",
            "n_input_items": 1,
            "latency_s": delay,
            "finish_reason": "stop",
            "tokens": None,
            "error": None,
        }

    run_batch(doc, classify, settings["concurrency"])
    finish_batch(doc)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments and run the requested stages."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="reuse this run's clip set: only classify",
    )
    ap.add_argument("--spec", default="{}", help="analysis options (JSON)")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-delay", type=float, default=0.05)
    args = ap.parse_args(argv)
    spec = json.loads(args.spec)

    try:
        if args.run_dir is not None:
            run_dir = args.run_dir
            emit("run_dir", path=str(run_dir))
            for name in PREPROCESS_STEPS:
                emit("step", name=name, state="done", note="reused")
        elif args.fake:
            run_dir = fake_preprocess(
                args.video, args.runs_dir, args.fake_delay
            )
        else:
            sys.path.insert(0, str(SRC_DIR))
            run_dir = preprocess(args.video, args.runs_dir, spec)
        if args.fake:
            classify_fake(run_dir, spec, args.fake_delay)
        else:
            if str(SRC_DIR) not in sys.path:
                sys.path.insert(0, str(SRC_DIR))
            classify_real(run_dir, spec)
    except StageError as e:
        emit("error", message=str(e))
        return 1
    except ImportError as e:
        emit(
            "error",
            message=f"the pipeline's Python lacks a module ({e}); run "
            "`uv sync` in services/llm-video",
        )
        return 1
    except Exception as e:  # noqa: BLE001
        # Process boundary: report any failure to the service in words.
        emit("error", message=f"{type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
