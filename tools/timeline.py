"""Print detections per sheet as a compact timeline: minutes, '>' outward
(delivered from the watched end A), '<' inward (delivered from end B), '|' gap > 150 s.

  python tools/timeline.py proxy_01
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "shots" / f"{sys.argv[1]}_detail.csv")))
for sh in sorted({r["sheet"] for r in rows}):
    ev = [r for r in rows if r["sheet"] == sh]
    out, prev = [], None
    for r in ev:
        t = float(r["time_s"])
        if prev is not None and t - prev > 150:
            out.append("|")
        out.append(f"{t / 60:.1f}{'>' if r['direction'] == 'out' else '<'}")
        prev = t
    print(sh, len(ev))
    print("  " + " ".join(out))
