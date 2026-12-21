"""What the analysis needs, checked in words a person can act on."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

from . import VERSION
from .config import TRUE_WORDS, env, secret


if TYPE_CHECKING:
    from .config import Settings


PREPROCESS_MODULES = ("cv2", "numpy", "ultralytics", "scenedetect")
CLASSIFY_MODULES = ("requests", "pydantic")
MODULE_TTL_S = 300.0
ENDPOINT_TTL_S = 15.0
ENDPOINT_TIMEOUT_S = 2.0

_FIND_SPEC = (
    "import importlib.util, json, sys; print(json.dumps([m for m in "
    "sys.argv[1:] if importlib.util.find_spec(m) is None]))"
)


class Checks:
    """Cached checks of the pipeline's interpreter and the model endpoint."""

    def __init__(self, settings: Settings) -> None:
        """Nothing is checked until asked."""
        self.settings = settings
        self._lock = threading.Lock()
        self._modules: tuple[float, list[str] | None, str | None] | None = (
            None
        )
        self._endpoints: dict[str, tuple[float, dict]] = {}

    # -- pipeline interpreter ------------------------------------------------

    def python_found(self) -> bool:
        """True when the pipeline's interpreter exists."""
        py = self.settings.python
        return Path(py).is_file() or shutil.which(py) is not None

    def missing_modules(self) -> tuple[list[str] | None, str | None]:
        """(modules the pipeline's Python lacks, or None; error text)."""
        with self._lock:
            cached = self._modules
        if cached is not None and time.monotonic() - cached[0] < MODULE_TTL_S:
            return cached[1], cached[2]
        missing: list[str] | None = None
        err: str | None = None
        try:
            r = subprocess.run(
                [
                    self.settings.python,
                    "-c",
                    _FIND_SPEC,
                    *PREPROCESS_MODULES,
                    *CLASSIFY_MODULES,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            if r.returncode == 0:
                missing = json.loads(r.stdout.strip() or "[]")
            else:
                err = (r.stderr or r.stdout).strip()[-300:]
        except (OSError, subprocess.TimeoutExpired, ValueError) as e:
            err = str(e)
        with self._lock:
            self._modules = (time.monotonic(), missing, err)
        return missing, err

    def pipeline_problems(self, *, preprocess: bool) -> list[str]:
        """What stops the pipeline from running (empty: nothing)."""
        s = self.settings
        if s.fake:
            return []
        out: list[str] = []
        if not self.python_found():
            out.append(
                f"The pipeline's Python was not found at {s.python}. Run "
                "`uv sync` in services/llm-video, or set CSD_PIPELINE_PYTHON."
            )
            return out
        missing, err = self.missing_modules()
        if missing is None:
            out.append(
                f"The pipeline's Python ({s.python}) does not run: {err}"
            )
        else:
            need = set(CLASSIFY_MODULES)
            if preprocess:
                need |= set(PREPROCESS_MODULES)
            lacking = [m for m in missing if m in need]
            if lacking:
                out.append(
                    f"The pipeline's Python ({s.python}) lacks "
                    f"{', '.join(lacking)}. Run `uv sync` in "
                    "services/llm-video, or set CSD_PIPELINE_PYTHON to an "
                    "interpreter that has the project installed."
                )
        if preprocess and not (s.ffmpeg and s.ffprobe):
            out.append(
                "ffmpeg and ffprobe are not both installed (on the PATH); "
                "the pipeline needs them to cut the video into clips."
            )
        if preprocess and not s.weights.is_file():
            out.append(
                f"The YOLO stone detector's weights are missing (expected "
                f"at {s.weights}; set CSD_YOLO_WEIGHTS). Videos that were "
                "already cut into clips can still be classified again."
            )
        return out

    # -- model endpoints ------------------------------------------------------

    def openai_status(self, endpoint: str, key: str | None = None) -> dict:
        """{"reachable", "models", "error"} for an OpenAI-compatible URL."""
        key = key or secret("OPENAI_API_KEY")
        now = time.monotonic()
        with self._lock:
            hit = self._endpoints.get(endpoint)
        if hit is not None and now - hit[0] < ENDPOINT_TTL_S:
            return hit[1]
        status: dict = {"reachable": False, "models": [], "error": None}
        if not endpoint.startswith(("http://", "https://")):
            status["error"] = "not an http(s) URL"
            return status
        req = urllib.request.Request(  # noqa: S310 (http(s) checked above)
            endpoint.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {key}"} if key else {},
        )
        try:
            with urllib.request.urlopen(  # noqa: S310
                req, timeout=ENDPOINT_TIMEOUT_S
            ) as r:
                doc = json.loads(r.read(1_000_000) or b"{}")
            status["reachable"] = True
            data = doc.get("data") if isinstance(doc, dict) else None
            if isinstance(data, list):
                status["models"] = [
                    str(m["id"])
                    for m in data
                    if isinstance(m, dict) and m.get("id")
                ][:50]
        except urllib.error.HTTPError as e:
            # The server answers: a 401/404 on /models still means it runs.
            status["reachable"] = True
            status["error"] = f"HTTP {e.code} on /models"
        except (OSError, ValueError) as e:
            status["error"] = str(getattr(e, "reason", e))
        with self._lock:
            self._endpoints[endpoint] = (now, status)
        return status

    def llm_problem(
        self, backend: str, endpoint: str, typed_key: str | None = None
    ) -> str | None:
        """Why this backend cannot classify now, None when it can."""
        if self.settings.fake:
            return None
        if backend == "gemini":
            if typed_key or secret("GEMINI_API_KEY"):
                return None
            return (
                "Gemini has no API key: set GEMINI_API_KEY in the service's "
                "environment or services/llm-video/.env, or type one for "
                "this run."
            )
        st = self.openai_status(endpoint, typed_key)
        if st["reachable"]:
            return None
        return (
            f"No vision model answers at {endpoint} ({st['error']}). Start "
            "the local OpenAI-compatible server (llama.cpp / unsloth, or "
            "src/gpu_lb.py for several GPUs), set CSD_LLM_ENDPOINT, or "
            "choose Gemini."
        )

    # -- the health document -------------------------------------------------

    def health(self, endpoint: str | None = None) -> dict:
        """The contract's health answer, with the analysis defaults."""
        s = self.settings
        d = s.defaults
        openai_ep = endpoint or str(d["endpoint"])
        problems: list[str] = []
        if s.fake:
            problems.append(
                "Fake pipeline (CSD_FAKE_PIPELINE=1 / --fake): analyses "
                "write made-up clips and verdicts; nothing is detected "
                "for real."
            )
        pipeline = self.pipeline_problems(preprocess=True)
        problems += pipeline
        gemini_key = bool(secret("GEMINI_API_KEY"))
        oa = (
            {"reachable": True, "models": ["fake-model"], "error": None}
            if s.fake
            else self.openai_status(openai_ep)
        )
        backend = str(d["backend"])
        llm = self.llm_problem(
            backend,
            openai_ep if backend == "openai" else str(d["gemini_endpoint"]),
        )
        if llm:
            if backend == "openai" and gemini_key:
                llm += " A Gemini key is set, so Gemini can be used."
            problems.append(llm)
        usable = s.fake or oa["reachable"] or gemini_key
        classify_ok = not self.pipeline_problems(preprocess=False)
        return {
            "service": "llm-video",
            "mode": "multi",
            "ready": bool(classify_ok and not pipeline and usable),
            "problems": problems,
            "version": VERSION,
            "fake": s.fake,
            "defaults": {
                k: d[k]
                for k in (
                    "backend",
                    "endpoint",
                    "gemini_endpoint",
                    "model",
                    "gemini_model",
                    "mode",
                    "fps",
                    "concurrency",
                    "thinking",
                )
            },
            "backends": {
                "openai": {
                    "endpoint": openai_ep,
                    "reachable": oa["reachable"],
                    "models": oa["models"],
                    "error": oa["error"],
                    "key": bool(secret("OPENAI_API_KEY")),
                },
                "gemini": {
                    "endpoint": d["gemini_endpoint"],
                    "key": gemini_key,
                    "paid": env("GEMINI_PAID").lower() in TRUE_WORDS,
                    "model": d["gemini_model"],
                },
            },
            "pipeline": {
                "python": s.python if not s.fake else "(fake)",
                "weights": s.weights.is_file(),
                "ffmpeg": bool(s.ffmpeg and s.ffprobe),
            },
        }
