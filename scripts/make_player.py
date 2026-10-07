#!/usr/bin/env python3
"""Build player.html: video + shot list with prev/next, arrow keys and a 5 s lead-in.

  python scripts/make_player.py

The page plays data/proxies/<video>.mp4 (or the original, or any local file
picked in the page); the shot lists from shots/<video>_detail.csv are embedded.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}


def sources(videos) -> dict:
    """Original file of each video (same lookup as make_proxies.sh: file name without extension)."""
    found = {}
    for p in sorted((ROOT / "data" / "videos").rglob("*")):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."):
            found.setdefault(p.name[: -len(p.suffix)], p.relative_to(ROOT).as_posix())
    return {v: found[v] for v in videos if v in found}


def main():
    videos, durations = {}, {}
    rt = json.loads((ROOT / "shots" / "runtime.json").read_text())
    for p in sorted((ROOT / "calib").glob("*.json")):
        v = p.stem
        det = ROOT / "shots" / f"{v}_detail.csv"
        if not det.exists() or v not in rt:
            print(f"skip {v}: run scripts/detect.py {v} first")
            continue
        rows = list(csv.DictReader(open(det)))
        videos[v] = [{"shot_idx": int(r["shot_idx"]), "time_s": float(r["time_s"]),
                      "confidence": float(r["confidence"]), "sheet": r["sheet"],
                      "direction": r["direction"]} for r in rows]
        durations[v] = rt[v]["duration_s"]
    html = (ROOT / "scripts" / "player_template.html").read_text()
    html = html.replace("/*__DATA__*/null", json.dumps({"videos": videos, "durations": durations,
                                                        "sources": sources(videos)}, separators=(",", ":")))
    (ROOT / "player.html").write_text(html)
    print("wrote player.html:", {v: len(s) for v, s in videos.items()})


if __name__ == "__main__":
    main()
