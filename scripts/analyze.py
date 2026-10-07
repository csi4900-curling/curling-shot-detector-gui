#!/usr/bin/env python3
"""Group detections into ends and compare per-end counts with 16.

Within an end every stone on a sheet is delivered from the same end, so the
detected direction (out = from end A, in = from end B) flips between ends.
Per sheet: smooth the direction sequence with a 7-event majority vote, then
start a new end whenever the smoothed direction flips or detections are more
than GAP_S apart.  Ends with fewer than MIN_END detections are kept but
flagged as fragments (usually a lone false positive with the wrong direction).

  python scripts/analyze.py      -> shots/ends.csv, report/ends_summary.json,
                                    report/timeline_<video>.png
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GAP_S = 360.0
MIN_END = 4
FULL_END = 16
C_OUT, C_IN = "#2a78d6", "#eb6834"   # categorical slots 1-2 (validated palette)


def smooth_dirs(dirs, k=3):
    out = []
    for i in range(len(dirs)):
        w = dirs[max(0, i - k):i + k + 1]
        n_out = sum(d == "out" for d in w)
        n_in = len(w) - n_out
        out.append(dirs[i] if n_out == n_in else ("out" if n_out > n_in else "in"))
    return out


def segment(events):
    ends = []
    if not events:
        return ends
    sd = smooth_dirs([e["direction"] for e in events])
    cur = {"dir": sd[0], "events": [events[0]]}
    for e, d in zip(events[1:], sd[1:]):
        if d != cur["dir"] or e["time_s"] - cur["events"][-1]["time_s"] > GAP_S:
            ends.append(cur)
            cur = {"dir": d, "events": [e]}
        else:
            cur["events"].append(e)
    ends.append(cur)
    return ends


def main():
    rep = ROOT / "report"
    rep.mkdir(exist_ok=True)
    rt = json.loads((ROOT / "shots" / "runtime.json").read_text())
    all_rows, summary = [], {}
    for p in sorted((ROOT / "calib").glob("*.json")):
        v = p.stem
        det = ROOT / "shots" / f"{v}_detail.csv"
        if not det.exists() or v not in rt:
            print(f"skip {v}: run scripts/detect.py {v} first")
            continue
        rows = [dict(r, time_s=float(r["time_s"]), confidence=float(r["confidence"]))
                for r in csv.DictReader(open(det))]
        sheets = sorted({r["sheet"] for r in rows})
        vs = {"detections": len(rows), "sheets": {}}
        if not rows:   # nothing detected (e.g. a short clip): no ends, no figure
            summary[v] = vs
            continue
        fig, axes = plt.subplots(len(sheets), 1, figsize=(13, 1.7 * len(sheets) + 0.6), squeeze=False)
        for ax, sh in zip(axes[:, 0], sheets):
            ev = sorted((r for r in rows if r["sheet"] == sh), key=lambda r: r["time_s"])
            ends = segment(ev)
            full = [e for e in ends if len(e["events"]) >= MIN_END]
            counts = [len(e["events"]) for e in full]
            vs["sheets"][sh] = {"detections": len(ev), "ends": len(full), "fragments": len(ends) - len(full),
                                "per_end": counts,
                                "mean_per_end": round(sum(counts) / len(counts), 1) if counts else None,
                                "mean_vs_16": round(sum(counts) / len(counts) / FULL_END, 2) if counts else None}
            n = 0
            for e in ends:
                frag = len(e["events"]) < MIN_END
                if not frag:
                    n += 1
                t0, t1 = e["events"][0]["time_s"], e["events"][-1]["time_s"]
                all_rows.append({"video": v, "sheet": sh, "end_no": "" if frag else n,
                                 "delivered_from": "A" if e["dir"] == "out" else "B",
                                 "start_s": round(t0, 1), "end_s": round(t1, 1),
                                 "detected": len(e["events"]), "vs_16": round(len(e["events"]) / FULL_END, 2),
                                 "fragment": frag})
                if not frag:
                    ax.axvspan(t0 / 60 - 0.3, t1 / 60 + 0.3, color="#888888", alpha=0.10, lw=0)
                    ax.text((t0 + t1) / 120, 1.32, f"{len(e['events'])}", ha="center", va="bottom",
                            fontsize=9, color="#333333")
            for d, c, m, lab in (("out", C_OUT, "o", "delivered from end A (crossing time)"),
                                 ("in", C_IN, "^", "arriving from end B (time = crossing − 13 s)")):
                xs = [r["time_s"] / 60 for r in ev if r["direction"] == d]
                ys = [0.6 + 0.6 * r["confidence"] for r in ev if r["direction"] == d]
                ax.scatter(xs, ys, s=22, c=c, marker=m, label=lab, edgecolors="white", linewidths=0.6, zorder=3)
            ax.set_ylim(0.4, 1.6)
            ax.set_yticks([])
            ax.set_ylabel(f"sheet {sh}", rotation=0, ha="right", va="center")
            ax.set_xlim(0, rt[v]["duration_s"] / 60)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.grid(axis="x", color="#dddddd", lw=0.6)
            ax.set_axisbelow(True)
        axes[-1, 0].set_xlabel("minutes into video   (grey bands = ends found; number = detections in that end; "
                               "marker height = confidence)")
        axes[0, 0].legend(loc="lower right", bbox_to_anchor=(1, 1.25), ncol=2, frameon=False, fontsize=9)
        fig.suptitle(f"{v}: {len(rows)} detections", x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        fig.savefig(rep / f"timeline_{v}.png", dpi=110)
        plt.close(fig)
        summary[v] = vs
    with open(ROOT / "shots" / "ends.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "sheet", "end_no", "delivered_from", "start_s", "end_s",
                                          "detected", "vs_16", "fragment"])
        w.writeheader()
        w.writerows(all_rows)
    (rep / "ends_summary.json").write_text(json.dumps(summary, indent=1))
    for v, s in summary.items():
        print(v, {sh: (x["ends"], x["per_end"], x["mean_vs_16"]) for sh, x in s["sheets"].items()})


if __name__ == "__main__":
    main()
