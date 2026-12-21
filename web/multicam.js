// Multi-camera videos: broadcast or edited footage that cuts between several camera angles. Such a video
// cannot be calibrated (no fixed view of the sheets), so it skips calibration and detection and opens
// straight in the player with its shots preloaded from PRELOADED_SHOTS below.
//
// Whether a video is "multi-camera" is chosen when it is added (index.html) and kept in this browser
// (localStorage). The backend never sees it, and nothing the backend holds (calibrations, detected shots)
// is changed: switching a video back to "static camera" shows its detections again.
"use strict";

// ---------------------------------------------------------------- preloaded shots (edit here)
// Shot times in seconds from the start of the video, keyed by the video's id as the home page shows it.
// "*" applies to every multi-camera video not listed by id. A time can also be {time_s, end} to give
// the end it belongs to (byEnd below builds those from one list of times per end); plain numbers are
// split into ends of 16 stones when there are exactly 128.
// A video with no entry gets 128 placeholder shots (8 ends of 16 stones) spread over its length.

// [[times of end 1], [times of end 2], ...] -> [{time_s, end}]
const byEnd = (ends) => ends.flatMap((times, e) => times.map(time_s => ({ time_s, end: e + 1 })));

// China v Canada, Beijing 2022 Paralympics, wheelchair curling (youtube.com/watch?v=qn9tHfcimlQ,
// downloaded as China_Canada.mp4): the moment of each throw, from throw_timestamps_china_canada_beijing2022.csv.
// 125 throws: 16 per end for ends 1-7 (each end break is one of the long pauses in the list), 13 in end 8.
const CHINA_CANADA = byEnd([
  [322.533, 356.4, 403.933, 438.167, 477.867, 520.833, 570.067, 604.233, 662.2, 695.867, 757.333, 796.333, 852.467, 906.333, 955.533, 993.8],   // end 1
  [1096.733, 1154.867, 1200.367, 1247.733, 1284.567, 1331.433, 1369.233, 1408.233, 1449.467, 1503.8, 1545.533, 1602.633, 1651.433, 1703.6, 1746.167, 1802],   // end 2
  [1922.433, 1963.933, 2013.767, 2059.867, 2110.8, 2148.067, 2190.933, 2225.933, 2279.8, 2313.8, 2368.2, 2413.867, 2468.533, 2535.267, 2585.2, 2661.433],   // end 3
  [2795.867, 2844.667, 2885.533, 2960.2, 3008.2, 3066.533, 3114.133, 3167.767, 3216.767, 3277.133, 3337, 3390.567, 3454.867, 3512.333, 3593.033, 3655.8],   // end 4
  [4027.367, 4062.467, 4104.267, 4149.533, 4196.367, 4244.933, 4296.667, 4335.633, 4391.567, 4426.4, 4484.167, 4521.467, 4592.633, 4647.633, 4709.533, 4767.067],   // end 5
  [4894.933, 4944.767, 4990.967, 5038.767, 5098.667, 5155.767, 5208.633, 5244.167, 5296.567, 5332.2, 5384.267, 5435.2, 5544.167, 5609.433, 5664.4, 5731.733],   // end 6
  [5861.333, 5906.933, 5955.867, 6005.567, 6046.4, 6106.667, 6144.233, 6197.233, 6235.967, 6491.367, 6535.4, 6604.067, 6804.667, 6876.867, 7078, 7149.933],   // end 7
  [7289.767, 7337.367, 7370.467, 7396.067, 7453.033, 7505.867, 7569.033, 7643.267, 7722, 7763.467, 7829, 7884.933, 7945.067],   // end 8: 13 throws
]);

const PRELOADED_SHOTS = {
  "China_Canada": CHINA_CANADA,
  "*": CHINA_CANADA,   // the demo game: whatever name the video was uploaded under
};

const MultiCam = (() => {
  const KEY = "csd-camera", ENDS = 8, PER_END = 16;

  function all() {
    try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { return {}; }
  }
  const isMulti = (id) => !!id && all()[id] === "multi";
  function set(id, camera) {   // camera: "multi" or "static"
    const a = all();
    if (camera === "multi") a[id] = "multi"; else delete a[id];
    try { localStorage.setItem(KEY, JSON.stringify(a)); } catch (e) { /* not kept */ }
  }

  const preloaded = (id) => PRELOADED_SHOTS[id] || PRELOADED_SHOTS["*"] || null;
  const shotCount = (id) => (preloaded(id) || { length: ENDS * PER_END }).length;
  const isPlaceholder = (id) => !preloaded(id);

  // a small seeded generator, so a video's placeholder shots are the same on every visit
  function rng(text) {
    let h = 2166136261;
    for (const c of String(text)) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
    return () => {
      h = (h + 0x6D2B79F5) | 0;
      let t = Math.imul(h ^ (h >>> 15), 1 | h);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // [{shot_idx, time_s, end, stone}] in time order; end and stone are null when not known.
  // durationS: the video's length, needed only for placeholder shots.
  function shots(id, durationS) {
    const given = preloaded(id);
    if (given) {
      const list = given.map(x => typeof x === "number" ? { time_s: x, end: null } : { time_s: +x.time_s, end: x.end ?? null })
        .filter(s => Number.isFinite(s.time_s)).sort((a, b) => a.time_s - b.time_s);
      const split = list.length === ENDS * PER_END && list.every(s => s.end === null);
      const seen = {};
      return list.map((s, i) => {
        const end = split ? Math.floor(i / PER_END) + 1 : s.end;
        const stone = end === null ? null : (seen[end] = (seen[end] || 0) + 1);
        return { shot_idx: i + 1, time_s: s.time_s, end, stone };
      });
    }
    // placeholders: 8 ends across the game, a short break between ends, 16 stones per end at uneven spacing
    const d = Math.max(durationS || 0, ENDS * PER_END * 6), r = rng(id);
    const from = d * 0.03, endLen = (d * 0.94) / ENDS, slot = (endLen * 0.86) / PER_END;
    const out = [];
    for (let e = 0; e < ENDS; e++) {
      for (let k = 0; k < PER_END; k++) {
        const t = from + e * endLen + k * slot + slot * (0.15 + 0.7 * r());
        out.push({ shot_idx: out.length + 1, time_s: Math.round(t * 10) / 10, end: e + 1, stone: k + 1 });
      }
    }
    return out;
  }

  return { isMulti, set, shots, shotCount, isPlaceholder, PER_END };
})();
