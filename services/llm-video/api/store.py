"""Videos, run dirs and results on disk, read without the pipeline's deps.

Layout (both roots overridable, see config.py):

  media/<id>.<ext>             uploaded (or copied-in) source videos
  media/.csd/<file>.json       what the service knows of a video
                               (original name, size, duration)
  runs/<id>_<timestamp>/       one run dir per preprocessing, as the CLI and
                               the desktop GUI make them; run_info.json
                               names the source video, cut_clips_final/ is
                               the clip set (manifest.json + c_NNN/), and
                               gui_batches/<batch>.json holds the model's
                               answers (the Analyze tab's format)

Results are read from the newest batch of the newest run of a video, with
the batch's overrides (gui_batches/<batch>.overrides.json, the Watch tab's
format) applied on top.
"""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
import threading
from datetime import UTC, datetime
from pathlib import Path

from .config import CLIP_SET, VIDEO_EXTENSIONS


ID_MAX = 60
CLIP_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
BATCHES_DIRNAME = "gui_batches"
META_DIRNAME = ".csd"
THINKING_MAX = 4000


def now_iso() -> str:
    """The current UTC time, ISO-8601 to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def atomic_write(path: Path, text: str) -> None:
    """Write a file through a temp file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> object:
    """Parse a JSON file; None when missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def base_id(name: str) -> str:
    """A video id from a file name (the GUI's rule, without dedup)."""
    stem = Path(name).name
    dot = stem.rfind(".")
    if dot > 0:
        stem = stem[:dot]
    vid = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")[:ID_MAX]
    vid = vid.strip("_-")
    return vid or "video"


def unique_id(name: str, taken: set[str]) -> str:
    """base_id plus _2, _3, ... when the id is taken (ignoring case)."""
    low = {t.lower() for t in taken}
    vid = base_id(name)
    if vid.lower() not in low:
        return vid
    n = 2
    while f"{vid}_{n}".lower() in low:
        n += 1
    return f"{vid}_{n}"


def probe_duration(ffprobe: str | None, path: Path) -> float | None:
    """A media file's duration in seconds (ffprobe), None if unreadable."""
    if not ffprobe:
        return None
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    try:
        value = float(r.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None
    return value if value > 0 else None


def probe_has_video(ffprobe: str | None, path: Path) -> bool | None:
    """True when ffprobe finds a video stream; None without ffprobe."""
    if not ffprobe:
        return None
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0 and "video" in r.stdout


class Store:
    """The service's view of media/ and runs/."""

    def __init__(
        self, media_dir: Path, runs_dir: Path, ffprobe: str | None
    ) -> None:
        """Create the directories when missing."""
        self.media_dir = media_dir
        self.runs_dir = runs_dir
        self.ffprobe = ffprobe
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._reserved: set[str] = set()  # ids of uploads in progress
        self._json_cache: dict[Path, tuple[tuple[int, int], object]] = {}

    # -- videos -------------------------------------------------------------

    def meta_path(self, path: Path) -> Path:
        """Where a video's sidecar metadata is kept."""
        return self.media_dir / META_DIRNAME / (path.name + ".json")

    def meta(self, path: Path) -> dict:
        """The sidecar metadata of a video (duration probed once)."""
        mp = self.meta_path(path)
        doc = read_json(mp)
        meta = doc if isinstance(doc, dict) else {}
        try:
            st = path.stat()
        except OSError:
            return meta
        if meta.get("size") != st.st_size or "duration_s" not in meta:
            meta["size"] = st.st_size
            meta.setdefault("name", path.name)
            meta["duration_s"] = probe_duration(self.ffprobe, path)
            with contextlib.suppress(OSError):
                atomic_write(mp, json.dumps(meta, indent=2))
        return meta

    def video_files(self) -> dict[str, Path]:
        """{id: path} for every video in media/ (stable ids)."""
        files = sorted(
            p
            for p in self.media_dir.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        out: dict[str, Path] = {}
        # Files already named by their id keep it; others get one after.
        for p in files:
            if base_id(p.name) == p.stem and p.stem.lower() not in {
                k.lower() for k in out
            }:
                out[p.stem] = p
        for p in files:
            if p in out.values():
                continue
            out[unique_id(p.name, set(out))] = p
        return out

    def video_path(self, vid: str) -> Path | None:
        """The file of a video id, None when unknown."""
        return self.video_files().get(vid)

    def reserve_id(self, name: str) -> str:
        """Pick and hold the id of a new upload."""
        with self._lock:
            taken = set(self.video_files()) | self._reserved
            vid = unique_id(name, taken)
            self._reserved.add(vid)
            return vid

    def release_id(self, vid: str) -> None:
        """Drop the hold on an upload's id."""
        with self._lock:
            self._reserved.discard(vid)

    def save_meta(self, path: Path, meta: dict) -> None:
        """Write a video's sidecar metadata."""
        atomic_write(self.meta_path(path), json.dumps(meta, indent=2))

    # -- runs -----------------------------------------------------------------

    def runs_of(self, vid: str) -> list[Path]:
        """Run dirs made from this video, newest first."""
        path = self.video_path(vid)
        if path is None or not self.runs_dir.is_dir():
            return []
        target = path.resolve()
        out: list[tuple[str, Path]] = []
        for d in self.runs_dir.iterdir():
            if not d.is_dir():
                continue
            info = read_json(d / "run_info.json")
            if not isinstance(info, dict):
                continue
            src = info.get("source_video")
            if not isinstance(src, str):
                continue
            src_path = Path(src)
            same = False
            with contextlib.suppress(OSError):
                same = src_path.resolve() == target
            if not same and src_path.name != path.name:
                continue
            out.append((str(info.get("created_at") or ""), d))
        out.sort(key=lambda t: (t[0], t[1].name), reverse=True)
        return [d for _c, d in out]

    def clip_set_ready(self, run_dir: Path) -> bool:
        """True when the run's clip set was built (manifest written)."""
        return (run_dir / CLIP_SET / "manifest.json").is_file()

    def reusable_run(self, vid: str) -> Path | None:
        """The newest run whose clip set and sheets are complete."""
        for d in self.runs_of(vid):
            man = read_json(d / CLIP_SET / "manifest.json")
            if not isinstance(man, dict):
                continue
            windows = man.get("windows")
            if not isinstance(windows, list):
                continue
            ok = all(
                isinstance(w, dict)
                and isinstance(w.get("clip"), str)
                and CLIP_RE.match(w["clip"])
                and (d / CLIP_SET / w["clip"] / "sheet.jpg").is_file()
                for w in windows
            )
            if ok:
                return d
        return None

    def _cached_json(self, path: Path) -> object:
        """read_json with a cache keyed by (mtime, size): batch files of a
        long match reach tens of MB and the page polls."""
        try:
            st = path.stat()
        except OSError:
            return None
        sig = (st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._json_cache.get(path)
        if hit is not None and hit[0] == sig:
            return hit[1]
        doc = read_json(path)
        with self._lock:
            if len(self._json_cache) > 64:
                self._json_cache.clear()
            self._json_cache[path] = (sig, doc)
        return doc

    def batches(self, run_dir: Path) -> list[dict]:
        """Batch state documents of a run, newest first (do not mutate)."""
        bdir = run_dir / BATCHES_DIRNAME
        if not bdir.is_dir():
            return []
        found: list[tuple[str, int, dict]] = []
        for p in bdir.glob("*.json"):
            if p.name.endswith(".overrides.json"):
                continue
            doc = self._cached_json(p)
            if isinstance(doc, dict) and isinstance(doc.get("results"), dict):
                try:
                    mtime = p.stat().st_mtime_ns
                except OSError:
                    continue
                found.append(
                    (
                        str(doc.get("updated_at") or ""),
                        mtime,
                        {**doc, "id": doc.get("id") or p.stem},
                    )
                )
        # updated_at has 1 s resolution: the file's mtime breaks ties
        found.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [doc for _u, _m, doc in found]

    def latest(self, vid: str) -> tuple[Path, dict] | None:
        """(run dir, newest batch) of the newest run that has one."""
        for d in self.runs_of(vid):
            docs = self.batches(d)
            if docs:
                return d, docs[0]
            final = self._cli_results(d)
            if final is not None:
                return d, final
        return None

    @staticmethod
    def _cli_results(run_dir: Path) -> dict | None:
        """A results_*.json (CLI format) as a pseudo batch, newest first."""
        files = sorted(
            run_dir.glob("results_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in files:
            doc = read_json(p)
            if not isinstance(doc, dict):
                continue
            recs = doc.get("results")
            if not isinstance(recs, list):
                continue
            run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
            return {
                "id": None,
                "status": "done",
                "settings": run,
                "created_at": run.get("timestamp_utc"),
                "updated_at": run.get("timestamp_utc"),
                "elapsed_s": run.get("elapsed_s"),
                "results": {
                    Path(r["clip"]).name: r
                    for r in recs
                    if isinstance(r, dict) and isinstance(r.get("clip"), str)
                },
            }
        return None

    # -- overrides ----------------------------------------------------------

    @staticmethod
    def overrides_path(run_dir: Path, batch_id: str | None) -> Path:
        """Per-batch overrides (the Watch tab's file), or the run-level one."""
        if batch_id:
            return run_dir / BATCHES_DIRNAME / f"{batch_id}.overrides.json"
        return run_dir / "overrides.json"

    def overrides(self, run_dir: Path, batch_id: str | None) -> dict:
        """{clip: {"verdict": bool, ...}} for a batch."""
        doc = read_json(self.overrides_path(run_dir, batch_id))
        if not isinstance(doc, dict):
            return {}
        return {
            k: v
            for k, v in doc.items()
            if isinstance(v, dict) and isinstance(v.get("verdict"), bool)
        }

    def set_override(
        self, vid: str, clip: str, verdict: bool | None
    ) -> bool:
        """Set (or clear, with None) a clip's verdict; False: no results."""
        found = self.latest(vid)
        if found is None:
            return False
        run_dir, batch = found
        with self._lock:
            ovr = self.overrides(run_dir, batch.get("id"))
            if verdict is None:
                ovr.pop(clip, None)
            else:
                ovr[clip] = {
                    "verdict": verdict,
                    "updated_at": now_iso(),
                    "source": "web",
                }
            atomic_write(
                self.overrides_path(run_dir, batch.get("id")),
                json.dumps(dict(sorted(ovr.items())), indent=2),
            )
        return True

    # -- results --------------------------------------------------------------

    @staticmethod
    def windows(run_dir: Path) -> tuple[int | None, list[dict]]:
        """(fps, windows) of the run's clip set manifest."""
        man = read_json(run_dir / CLIP_SET / "manifest.json")
        if not isinstance(man, dict):
            return None, []
        fps = (man.get("config") or {}).get("fps")
        windows = man.get("windows")
        if not isinstance(fps, int) or fps <= 0:
            fps = None
        if not isinstance(windows, list):
            windows = []
        return fps, [w for w in windows if isinstance(w, dict)]

    def results(self, vid: str, duration: float | None) -> dict | None:
        """The contract's Results for a video, None without any."""
        found = self.latest(vid)
        if found is None:
            return None
        run_dir, batch = found
        fps, windows = self.windows(run_dir)
        recs = batch.get("results") or {}
        ovr = self.overrides(run_dir, batch.get("id"))
        items = []
        for w in windows:
            key = w.get("clip")
            src = w.get("source_frames")
            if (
                not isinstance(key, str)
                or not CLIP_RE.match(key)
                or fps is None
                or not isinstance(src, list)
                or not src
                or not all(isinstance(f, int) for f in src)
            ):
                continue
            items.append(
                (
                    round((src[0] - 1) / fps, 3),
                    round(src[-1] / fps, 3),
                    key,
                    w,
                    recs.get(key),
                )
            )
        items.sort(key=lambda t: (t[0], t[2]))
        events = []
        n_throw = n_no = n_err = n_pending = 0
        for start, end, key, w, rec in items:
            model_v = None
            if isinstance(rec, dict) and rec.get("is_curling_throw") in (
                True,
                False,
            ):
                model_v = bool(rec["is_curling_throw"])
            eff = ovr[key]["verdict"] if key in ovr else model_v
            err = rec.get("error") if isinstance(rec, dict) else None
            if eff is True:
                n_throw += 1
                kind = "throw"
                label = f"Throw {n_throw}"
            else:
                kind = "clip"
                if rec is None:
                    n_pending += 1
                    label = f"{key} · not classified"
                elif eff is False:
                    n_no += 1
                    label = f"{key} · no throw"
                else:
                    n_err += 1
                    label = f"{key} · error"
            conf = rec.get("confidence") if isinstance(rec, dict) else None
            if key in ovr or not isinstance(conf, (int, float)):
                conf = None
            events.append(
                {
                    "idx": len(events),
                    "time_s": start,
                    "end_s": end,
                    "label": label,
                    "confidence": conf,
                    "kind": kind,
                    "detail": self._detail(vid, key, w, rec, model_v, ovr),
                }
            )
        settings = batch.get("settings") or {}
        summary = {
            "run_dir": run_dir.name,
            "batch": batch.get("id"),
            "batch_status": batch.get("status"),
            "backend": settings.get("backend") or "openai",
            "endpoint": settings.get("endpoint"),
            "model": settings.get("model"),
            "mode": settings.get("mode"),
            "fps": settings.get("fps"),
            "concurrency": settings.get("concurrency"),
            "fake": settings.get("model_source") == "fake",
            "created_at": batch.get("created_at"),
            "updated_at": batch.get("updated_at"),
            "elapsed_s": batch.get("elapsed_s"),
            "n_clips": len(items),
            "n_throws": n_throw,
            "n_no": n_no,
            "n_errors": n_err,
            "n_pending": n_pending,
            "n_overridden": sum(1 for k in ovr if k in recs),
        }
        if duration is None and items:
            duration = max(t[1] for t in items)
        return {
            "id": vid,
            "mode": "multi",
            "duration_s": duration,
            "events": events,
            "summary": summary,
            "links": [
                {
                    "label": "Model answers (JSON)",
                    "href": f"raw?v={vid}",
                }
            ],
        }

    @staticmethod
    def _detail(
        vid: str,
        key: str,
        w: dict,
        rec: object,
        model_v: bool | None,
        ovr: dict,
    ) -> dict:
        r = rec if isinstance(rec, dict) else {}
        thinking = r.get("thinking_text")
        if isinstance(thinking, str) and len(thinking) > THINKING_MAX:
            thinking = thinking[:THINKING_MAX] + " …"
        src = w.get("source_frames") or []
        return {
            "clip": key,
            "sheet": f"sheet?v={vid}&clip={key}",
            "model_verdict": model_v,
            "overridden": key in ovr,
            "override": ovr[key]["verdict"] if key in ovr else None,
            "confidence": r.get("confidence"),
            "reason": r.get("reason"),
            "description": r.get("description"),
            "error": r.get("error"),
            "thinking": thinking,
            "input_mode_used": r.get("input_mode_used"),
            "latency_s": r.get("latency_s"),
            "finish_reason": r.get("finish_reason"),
            "tokens": r.get("tokens"),
            "cut": {
                "cut_time_s": w.get("cut_time_s"),
                "source": w.get("source"),
                "from_clip": w.get("from_clip"),
                "anchor_frame": w.get("anchor_global_frame"),
                "n_frames": len(src) if isinstance(src, list) else None,
            },
        }

    def sheet_path(self, vid: str, clip: str) -> Path | None:
        """The contact sheet image of a clip of the video's latest run."""
        if not CLIP_RE.match(clip):
            return None
        found = self.latest(vid)
        runs = [found[0]] if found else []
        runs += [d for d in self.runs_of(vid) if d not in runs]
        for d in runs:
            base = d / CLIP_SET / clip
            for p in (base / "sheet.jpg", base / "1_sheet" / "sheet_1.jpg"):
                if p.is_file():
                    return p
        return None

    def raw_results(self, vid: str) -> dict | None:
        """The latest batch document as stored (model answers in full)."""
        found = self.latest(vid)
        if found is None:
            return None
        run_dir, batch = found
        doc = dict(batch)
        doc["overrides"] = self.overrides(run_dir, batch.get("id"))
        settings = dict(doc.get("settings") or {})
        settings.pop("api_key", None)
        doc["settings"] = settings
        return doc
