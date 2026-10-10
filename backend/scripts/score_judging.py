#!/usr/bin/env python3
"""Score the blind visual judging (tools/make_judging.py + judge agents).

Input: report/judging_results.json  [{video, detections:[{id,verdict}], windows:[{id,stones:[{gate,certainty}],occluded}]}]
       data/judging/<video>/key.json (tile -> detection / time window)

Precision: share of 24 random detections per video judged to be a stone
           crossing a gate (unsure tiles left out and counted separately).
Recall:    in one random 10-minute window per video, every stone streak the
           judge saw crossing a gate (adjacent tiles on the same gate merged,
           since one stone can straddle a tile boundary) is matched to a
           detection on that sheet with its hog-line crossing inside the
           tile(s) +-2 s.

  python scripts/score_judging.py  -> report/judging_scores.json (+ printed table)
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOL = 2.0


def main():
    res = json.loads((ROOT / "report" / "judging_results.json").read_text())
    out = {}
    tot = {"stone": 0, "not_stone": 0, "unsure": 0, "gt": 0, "gt_hit": 0, "gt_clear": 0, "gt_clear_hit": 0,
           "win_det": 0, "win_det_ok": 0}
    for r in res:
        v = r["video"]
        key = json.loads((ROOT / "data" / "judging" / v / "key.json").read_text())
        vd = {"stone": 0, "not_stone": 0, "unsure": 0}
        wrong = []
        for d in r["detections"]:
            vd[d["verdict"]] = vd.get(d["verdict"], 0) + 1
            if d["verdict"] == "not_stone" and d["id"] in key["detections"]:
                k = key["detections"][d["id"]]
                wrong.append({"tile": d["id"], "shot_idx": k["shot_idx"], "confidence": k["confidence"],
                              "note": d.get("note", "")})
        # ground-truth crossings from window tiles, merged across adjacent tiles per gate
        tiles = sorted(r["windows"], key=lambda w: w["id"])
        gt = []
        for w in tiles:
            t0, t1 = key["windows"][w["id"]]
            for s in w.get("stones", []):
                g = s["gate"].replace("L-", "").strip().upper()
                prev = next((x for x in gt if x["gate"] == g and abs(x["t1"] - t0) < 1e-6 and not x.get("_used")), None)
                if prev and prev["n_tiles"] < 2:
                    prev["t1"] = t1
                    prev["n_tiles"] += 1
                    prev["clear"] = prev["clear"] or s["certainty"] == "clear"
                else:
                    gt.append({"gate": g, "t0": t0, "t1": t1, "n_tiles": 1, "clear": s["certainty"] == "clear"})
        dets = [row for row in csv.DictReader(open(ROOT / "shots" / f"{v}_detail.csv"))]
        w_lo = min(x[0] for x in key["windows"].values())
        w_hi = max(x[1] for x in key["windows"].values())
        in_win = [dd for dd in dets if w_lo <= float(dd["t_cross"]) < w_hi]
        used = set()
        for g in gt:
            hit = [dd for dd in in_win if dd["sheet"].upper() == g["gate"]
                   and g["t0"] - TOL <= float(dd["t_cross"]) <= g["t1"] + TOL and dd["shot_idx"] not in used]
            g["hit"] = bool(hit)
            if hit:
                used.add(hit[0]["shot_idx"])
        win_ok = sum(dd["shot_idx"] in used for dd in in_win)
        occl = sum(bool(w.get("occluded")) for w in tiles)
        n_gt, n_hit = len(gt), sum(g["hit"] for g in gt)
        n_gc, n_gch = sum(g["clear"] for g in gt), sum(g["hit"] for g in gt if g["clear"])
        prec = vd["stone"] / max(1, vd["stone"] + vd["not_stone"])
        out[v] = {"sample_precision": round(prec, 2), **vd, "judged_not_stone": wrong,
                  "window_s": [w_lo, w_hi], "window_crossings_seen": n_gt, "window_crossings_detected": n_hit,
                  "window_recall": round(n_hit / n_gt, 2) if n_gt else None,
                  "window_recall_clear_only": round(n_gch / n_gc, 2) if n_gc else None,
                  "window_detections": len(in_win), "window_detections_matched": win_ok,
                  "occluded_tiles": occl,
                  "missed": [{"gate": g["gate"], "t0": g["t0"], "t1": g["t1"], "clear": g["clear"]} for g in gt if not g["hit"]],
                  "remarks": r.get("remarks", "")}
        for k2, val in (("stone", vd["stone"]), ("not_stone", vd["not_stone"]), ("unsure", vd["unsure"]),
                        ("gt", n_gt), ("gt_hit", n_hit), ("gt_clear", n_gc), ("gt_clear_hit", n_gch),
                        ("win_det", len(in_win)), ("win_det_ok", win_ok)):
            tot[k2] += val
    out["_overall"] = {
        "sample_precision": round(tot["stone"] / max(1, tot["stone"] + tot["not_stone"]), 2),
        "unsure": tot["unsure"],
        "window_recall": round(tot["gt_hit"] / max(1, tot["gt"]), 2),
        "window_recall_clear_only": round(tot["gt_clear_hit"] / max(1, tot["gt_clear"]), 2),
        "window_precision": round(tot["win_det_ok"] / max(1, tot["win_det"]), 2),
        "counts": tot,
    }
    (ROOT / "report" / "judging_scores.json").write_text(json.dumps(out, indent=1))
    print(f"{'video':10} {'prec(24)':>9} {'unsure':>6} {'seen':>5} {'found':>5} {'recall':>6} {'rec_clear':>9} {'win_prec':>8}")
    for v, s in out.items():
        if v.startswith("_"):
            continue
        wp = s["window_detections_matched"] / max(1, s["window_detections"])
        print(f"{v:10} {s['sample_precision']:>9} {s['unsure']:>6} {s['window_crossings_seen']:>5} "
              f"{s['window_crossings_detected']:>5} {str(s['window_recall']):>6} {str(s['window_recall_clear_only']):>9} {wp:>8.2f}")
    print("overall", json.dumps(out["_overall"]))


if __name__ == "__main__":
    main()
