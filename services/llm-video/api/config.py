"""Paths, environment settings and analysis defaults for the service.

Everything comes from environment variables (or the project's ``.env``
file, which the pipeline scripts read too), so the service needs no config
file of its own. See SERVICE.md for the list.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
ENV_FILE = PROJECT_ROOT / ".env"
RUNNER = Path(__file__).resolve().parent / "pipeline_runner.py"
DEFAULT_WEIGHTS = (
    SRC_DIR / "yolo" / "Stone Detector" / "weights" / "stones_v4.pt"
)

VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm")
CLIP_SET = "cut_clips_final"

# Same defaults as classify_curling.py (DEFAULT_ENDPOINT, GEMINI_ENDPOINT,
# GEMINI_DEFAULT_MODEL); repeated here because importing that module needs
# requests and pydantic, which the service itself does without.
OPENAI_ENDPOINT = "http://127.0.0.1:8888/v1"
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_MODEL = "gemini-3.8-flash"

TRUE_WORDS = ("1", "true", "yes", "on")


def load_env_file(path: Path) -> dict[str, str]:
    """Parse a KEY=VALUE .env file like vp_common.load_env_file does."""
    values: dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return values
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key:
            values[key] = value.strip().strip("'\"")
    return values


def env(name: str, default: str = "") -> str:
    """A setting: the real environment wins over .env, then the default."""
    value = os.environ.get(name)
    if value is None:
        value = load_env_file(ENV_FILE).get(name)
    return value if value not in (None, "") else default


def secret(name: str) -> str | None:
    """An API key from the environment or .env, None when unset."""
    value = env(name)
    if not value or value == "your-api-key-here":
        return None
    return value


def _int(name: str, default: int) -> int:
    try:
        return int(env(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(env(name, str(default)))
    except ValueError:
        return default


def default_pipeline_python() -> str:
    """The pipeline's interpreter: CSD_PIPELINE_PYTHON, the venv, or ours."""
    value = env("CSD_PIPELINE_PYTHON")
    if value:
        return value
    for rel in (".venv/bin/python", ".venv/Scripts/python.exe"):
        p = PROJECT_ROOT / rel
        if p.is_file():
            return str(p)
    return sys.executable


@dataclass
class Settings:
    """The service's settings, read once at start-up."""

    media_dir: Path
    runs_dir: Path
    fake: bool
    python: str
    weights: Path
    device: str
    extract_fps: float
    max_upload: int
    fake_delay: float
    ffmpeg: str | None = field(default=None)
    ffprobe: str | None = field(default=None)
    defaults: dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_env(cls, *, fake: bool | None = None) -> Settings:
        """Build the settings from the environment (and .env)."""
        if fake is None:
            fake = env("CSD_FAKE_PIPELINE").lower() in TRUE_WORDS
        backend = env("CSD_LLM_BACKEND", "openai").lower()
        if backend not in ("openai", "gemini"):
            backend = "openai"
        mode = env("CSD_LLM_MODE", "sheet").lower()
        if mode not in ("sheet", "frames"):
            mode = "sheet"
        thinking = env("CSD_LLM_THINKING", "on").lower()
        if thinking not in ("on", "off"):
            thinking = "on"
        defaults: dict[str, object] = {
            "backend": backend,
            "endpoint": env("CSD_LLM_ENDPOINT", OPENAI_ENDPOINT),
            "gemini_endpoint": env("CSD_GEMINI_ENDPOINT", GEMINI_ENDPOINT),
            "model": env("CSD_LLM_MODEL"),
            "gemini_model": env("CSD_GEMINI_MODEL", GEMINI_MODEL),
            "mode": mode,
            "fps": _float("CSD_LLM_FPS", 1.0),
            "concurrency": max(1, _int("CSD_LLM_CONCURRENCY", 1)),
            "thinking": thinking,
            "timeout": _float("CSD_LLM_TIMEOUT", 300.0),
            "retries": max(1, _int("CSD_LLM_RETRIES", 3)),
        }
        return cls(
            media_dir=Path(
                env("CSD_MEDIA_DIR", str(PROJECT_ROOT / "media"))
            ).expanduser(),
            runs_dir=Path(
                env("CSD_RUNS_DIR", str(PROJECT_ROOT / "runs"))
            ).expanduser(),
            fake=fake,
            python=default_pipeline_python(),
            weights=Path(
                env("CSD_YOLO_WEIGHTS", str(DEFAULT_WEIGHTS))
            ).expanduser(),
            device=env("CSD_YOLO_DEVICE", "auto"),
            extract_fps=_float("CSD_EXTRACT_FPS", 1.0),
            max_upload=_int("CSD_MAX_UPLOAD_BYTES", 50 * 1024**3),
            fake_delay=_float("CSD_FAKE_DELAY", 0.05),
            ffmpeg=shutil.which("ffmpeg"),
            ffprobe=shutil.which("ffprobe"),
            defaults=defaults,
        )
