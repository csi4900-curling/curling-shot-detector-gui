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
    html = html.replace("/*__DATA__*/null", json.dumps({"videos": videos, "durations": durations},
                                                       separators=(",", ":")))
    (ROOT / "player.html").write_text(html)
    print("wrote player.html:", {v: len(s) for v, s in videos.items()})


if __name__ == "__main__":
    main()
