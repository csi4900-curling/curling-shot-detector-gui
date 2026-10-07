# Wheelchair curling delivery detector: prototype report

Finds the timestamp of every stone delivery in the fixed-camera training videos and
lists them in `shots/<video>.csv` (`shot_idx,time_s,confidence`). `review.html` checks
detections by eye and `player.html` plays them back.

**Status: runs end to end on all 5 videos (the 6th was not in the Drive folder yet).**

| | |
|---|---|
| detections | **730** in 11.7 h of video (136 / 200 / 95 / 140 / 159) |
| precision (blind visual check, 117 random detections) | **86%** sampled, about **87%** overall; **99%** for confidence ≥ 0.8 |
| recall of visible hog-line crossings (5 × 10-min windows) | **94%** (48 / 51) |
| detections per end (16 is the ceiling in training games) | 15.7 on the zoomed single-sheet view; 10–12.5 on the two-sheet views |
| runtime, 2-h video on 4 CPU cores, no GPU | about **3–4.5 min** (proxy about 2–3.5 min + detection about 1 min) |

Outputs: `shots/<video>.csv` (`shot_idx,time_s,confidence`), `shots/<video>_detail.csv`,
`shots/ends.csv`, `review.html` (+ `review/thumbs/`), `player.html`, `report/`.

**To use it on a new video:** `docker compose up web`, open <http://localhost:8000/>, drop
the video, mark each sheet's hog line on a frame, press *Save & run detection*. The shot
player opens on the new video when processing is done (section 11).

## 1. Data

5 videos were in the Drive folder (the Drive folder is named `dev`; the 6th video was
not uploaded yet). All five are 854×480, 15 fps H.264, video only, 2 h 07 min – 2 h 36 min.

Each frame is **two phone cameras side by side**:

| panel | what it shows | used? |
|---|---|---|
| left (x < 427) | a fixed camera far down the sheet, looking at **house A** of 1–2 sheets | **yes, all detection** |
| right | a camera above **house B** looking down the sheet towards A; it is re-framed often (the house shifts between 5-min samples) and people stand around its hog line | no (shown in thumbnails only) |

| video | venue (from scoreboards) | sheets in the left view |
|---|---|---|
| proxy_01 | National Training Centre, U of Alberta | S1, S2 |
| proxy_02 | National Training Centre (zoomed in more) | S1, S2 |
| proxy_03 | National Training Centre (zoomed on one sheet) | S1 |
| proxy_04 | Manitoba club, sheets 7–8 | S7, S8 |
| proxy_05 | Manitoba club, sheets 7–8, same tripod spot as proxy_04 | S7, S8 |

The left camera never moves within a video. `tools/camera_moves.py` compares 60-s medians.
It flagged 8 moments, and checking each by eye showed groups of people at the house,
not camera moves. So each video has one calibration.

## 2. Method

1. **Proxies**: `scripts/make_proxies.sh` makes 640×360, 10 fps, H.264 proxies with a
   keyframe every 2 s so the player seeks quickly.
2. **Calibration** (`calib/<video>.json`): for every sheet, the hog line at end A (end
   points on the sheet edges), the direction of play (from the sheet's centre line and
   from real stone tracks), and the on-screen stone size. A **gate** is a band across
   the sheet from 8 px before to 25 px after the hog line. The five videos were
   calibrated by hand from contrast-enhanced median frames (`tools/grid.py`,
   `tools/overlay.py`, `tools/trail.py`); new videos are calibrated in the app's editor,
   which shows the same median frames and motion trails (section 11).
3. **Per-frame features** (`csd/features.py`): difference each frame with the frame
   0.2 s earlier, threshold it, and label blobs in a box around the gate. The box is
   wider than the gate so that a person standing across it is measured whole. Each blob
   that touches the gate is classified by its full area relative to one stone:
   *stone-like* if it is 0.15–3 stones in area, compact, and fills its bounding box;
   *big* (a person or wheelchair) if it is larger. For each frame the extractor stores
   the stone-like area, the big area, the stone blobs' position along the sheet, and
   the total motion around the gate.
4. **Events** (`csd/events.py`):
   * Candidates are peaks of the smoothed stone-like area of at least 0.8 stones.
   * Over ±1.5 s, a robust straight-line fit of position along the sheet against time
     gives the **direction** (slope sign), the **hog-line crossing time** (zero
     crossing), and how steady the motion was (R²).
   * `confidence = (0.35·strength + 0.65·R²·coverage) × speed factor × (1 − 0.8·people)
     × (1 − 0.2·crowd)`. Speed is measured in stone diameters per second, so slow
     drifting and very fast motion score low.
   * Cleanup rules:
     * keep candidates with confidence ≥ 0.45;
     * keep only the strongest event per sheet within 15 s;
     * multiply confidence by 0.7 when an event's direction disagrees with most
       neighbours on that sheet within ±4 min, because all stones of an end travel
       the same way.
5. **Delivery time**: a stone leaving house A (**out**) was delivered from end A, and its
   time is the moment it crosses the hog line. A stone arriving at A (**in**) was
   delivered from end B, which the left camera cannot see. Its time is the crossing at
   A minus **13 s**. That offset comes from checking a few right-panel clips where
   these stones leave house B 10–15 s before they cross at A. These times are
   estimates.
6. **Ends** (`scripts/analyze.py`): the stones of an end all travel one way, so each
   sheet's sequence of directions is smoothed with a 7-event majority vote and split
   where the direction flips or there is a gap of more than 6 min. The resulting per-end
   counts are compared with 16.

## 3. Runtime (CPU only, 4 vCPU VM, one video at a time)

| video | length | proxy encode | detection (features + events) | total |
|---|---|---|---|---|
| proxy_01 | 2 h 07 min | 123 s | 58 s | 3.0 min |
| proxy_02 | 2 h 22 min | 204 s* | 66 s | 4.5 min |
| proxy_03 | 2 h 36 min | 169 s | 70 s | 4.0 min |
| proxy_04 | 2 h 16 min | 187 s* | 72 s | 4.3 min |
| proxy_05 | 2 h 21 min | 186 s* | 73 s | 4.3 min |

\* encoded while other jobs were running on the same 4 vCPUs (upper bound).

* Proxy encode: measured alone on the longest video (proxy_03, 2 h 36 min) at 169 s.
  The other encodes ran alongside other jobs and took 123–204 s.
* A 2-h video takes about **3–4.5 minutes** end to end, well under the 15-min budget.
  Feature extraction runs at about 1,300 frames/s on a single core.
* `scripts/detect.py --jobs 4` processes videos in parallel.

## 4. Detections per video

| video | detections | from end A (crossing) | from end B (estimated) | conf ≥ 0.8 | per hour per sheet |
|---|---|---|---|---|---|
| proxy_01 | 136 | 64 | 72 | 92 | 32 |
| proxy_02 | 200 | 104 | 96 | 153 | 42 |
| proxy_03 | 95 | 51 | 44 | 80 | 36 |
| proxy_04 | 140 | 77 | 63 | 94 | 31 |
| proxy_05 | 159 | 80 | 79 | 105 | 34 |
| **total** | **730** | 376 | 354 | 524 | |

Each video's timeline is in `report/timeline_<video>.png`. It plots detections per
sheet, coloured by delivering end, with the ends that were found.

![proxy_02 timeline](report/timeline_proxy_02.png)

## 5. Per-end counts vs 16

16 stones per end only applies to complete ends. These are **training games**, where an
end can be cut short or stones skipped or replayed, so 16 is a ceiling, not ground
truth.

| video | sheet | ends found | detections per end | mean | mean / 16 |
|---|---|---|---|---|---|
| proxy_01 | S1 | 6 | 11, 8, 10, 11, 16, 9 | 10.8 | 0.68 |
| proxy_01 | S2 | 6 | 10, 12, 11, 13, 13, 12 | 11.8 | 0.74 |
| proxy_02 | S1 | 8 | 11, 13, 12, 14, 10, 11, 17, 12 | 12.5 | 0.78 |
| proxy_02 | S2 | 8 | 11, 12, 14, 11, 12, 13, 13, 13 | 12.4 | 0.77 |
| proxy_03 | S1 | 6 | 15, 15, 15, 18, 15, 16 | 15.7 | 0.98 |
| proxy_04 | S7 | 7 | 5, 11, 11, 11, 11, 12, 11 | 10.3 | 0.64 |
| proxy_04 | S8 | 7 | 4, 8, 13, 10, 12, 9, 12 | 9.7 | 0.61 |
| proxy_05 | S7 | 8 | 6, 6, 10, 10, 11, 11, 12, 12 | 9.8 | 0.61 |
| proxy_05 | S8 | 8 | 6, 5, 12, 11, 11, 13, 13, 10 | 10.1 | 0.63 |

What this shows:
* The ends are found cleanly: proxy_02 has 8 ends per sheet (an 8-end game), and the
  others have 6–8. Direction alternates between ends as expected.
* **proxy_03** (camera zoomed on one sheet) reaches 15–18 of 16 per end, so its recall
  is close to complete. The 18 probably includes a couple of false positives.
* On the two-sheet views, ends average 10–12.5 detections. If those ends were complete,
  recall there would be roughly 60–78%. Section 6 gives a check that does not assume
  16.
* The first "end" in proxy_04 and proxy_05 has only 4–6 detections. This looks like a
  partial or warm-up end at the start of the recording.

## 6. Accuracy: blind visual check

I don't have hand labels, so I ran an independent check: one agent per video, given
only the images, not the detector's output.
* **Precision:** 24 random detections per video were shown as contact sheets (frame at
  the claimed crossing plus a ±2.5 s motion trail). Each was judged as a stone crossing
  the gate or not.
* **Recall:** a random 10-minute window per video was cut into 60 consecutive 10-s
  motion-trail tiles. Every stone streak crossing a gate was listed, then matched to
  the detections (same sheet, crossing time inside the tile ±2 s).
* The images and keys are produced by `tools/make_judging.py`, and scoring is done by
  `scripts/score_judging.py`. The results are in `report/judging_results.json` and
  `report/judging_scores.json`.

| video | detections judged real (of 24) | unsure | crossings seen in 10-min window | of those detected | detections in window matched to a seen crossing | tiles with people over a gate |
|---|---|---|---|---|---|---|
| proxy_01 | 20 / 23 (87%) | 1 | 10 | 9 (90%) | 9 / 11 | 23 / 60 |
| proxy_02 | 18 / 22 (82%) | 2 | 11 | 11 (100%) | 11 / 15 | 9 / 60 |
| proxy_03 | 22 / 24 (92%) | 0 | 7 | 7 (100%) | 7 / 7 | 12 / 60 |
| proxy_04 | 20 / 24 (83%) | 0 | 11 | 10 (91%) | 10 / 10 | 17 / 60 |
| proxy_05 | 21 / 24 (88%) | 0 | 12 | 11 (92%) | 11 / 11 | 11 / 60 |
| **all** | **101 / 117 (86%)** | 3 | 51 | **48 (94%)** | 48 / 54 (89%) | |

**Precision by confidence** (all 117 judged samples): confidence ≥ 0.8 → **82 / 83 real (99%)**;
0.45–0.8 → **19 / 34 (56%)**. Of the 730 detections, 524 are ≥ 0.8 and 206 are 0.45–0.8, so the
estimated overall precision is about **87%**. The `min confidence` filter on both pages lets you trade
recall for precision (set it to 0.8 for an almost-clean list).

**What the recall number means.** 94% is the share of stone crossings *visible* in the 10-minute
windows that the detector found. The judges marked 9–23 of 60 tiles per window where people or
wheelchairs covered a gate, and a stone hidden there is invisible to both the judge and the detector. So
true recall is lower. The per-end counts give a second estimate:
* the zoomed single-sheet view (proxy_03) averages 15.7 of 16 per end;
* the two-sheet views average 10–12.5 of 16 per end (61–78%). This is only a rough indication:
  training-game ends do not always have 16 stones, and about 13% of detections are false positives.

The judges' comments are in `report/judging_results.json`:
* All 16 rejected detections were people, wheelchairs or a pole near the hog line.
* Of the 3 missed crossings:
  * 1 (proxy_01) was a "probable" stone in a tile full of people;
  * 2 (proxy_04, proxy_05) were clean, slow stones arriving at house A that the speed rule scored
    0.27 and 0.38.

**Speed-rule test.** I tried a softer speed rule (0.25–0.6 stone diameters/s instead of 0.4–0.8),
checked against these windows. It recovered 1 of the 3 misses, but window precision fell from 89% to
78% (+80 detections overall), so I kept the original.

These numbers come from judging images, not from people labelling the video. **Use
`review.html` to get real numbers**: its CSV export gives the true/false label for
every detection and the misses found among the random moments.

## 7. Known failure modes

* **People at the gate.** Players often park their wheelchairs on or just past the hog
  line, coaches stand there, and everyone crosses it between ends. When that happens:
  * stones passing behind them are missed (masked);
  * parts of people (wheels, feet, arms) can look like stone blobs moving steadily
    along the sheet. This is the main source of false positives: all 16 found in the blind
    check, 15 of them below confidence 0.8.
* **Thin moving things.** A rope hanging in front of the proxy_01/02 camera, and
  delivery sticks, can also produce false positives. The compactness test removes most
  of them.
* **Deliveries from end B** come from the far camera's view of the stone *arriving*:
  * the time is an estimate (roughly ±3 s, judging from the few clips I checked; longer for very slow
    draws);
  * a stone that stops short of hog line A is missed;
  * the `−2 s / 0 / +3 s` thumbnails for these events may sit slightly before or after
    the release.
* **Small stones.** In the two-sheet views a stone at the hog line is about 9–11 px
  wide at 360p. Low-contrast or partly hidden stones fall below the 0.8-stone peak
  threshold.
* **Sheet edges.** proxy_01 sheet S1 leaves the frame about 1 m past the hog line, so
  outgoing stones on it are seen for only a few frames.
* **Two stones within 15 s on one sheet** collapse to one detection. This is rare in
  play but possible in drills.
* **Calibration is manual** and assumes the left camera stays put. If the tripod is
  moved, `calib/<video>.json` needs a new segment. The calibration format already
  supports time segments, and `tools/camera_moves.py` flags candidate moves.
* **End grouping** relies on detected direction. A run of wrong-direction false
  positives can split an end, and two consecutive ends played in the same direction
  merge unless there is a gap of more than 6 min.

## 8. Choices I made without asking

* **Left panel only.** It is the stable camera, and one gate per sheet at hog line A
  sees every stone in both directions. The right panel moves too often for fixed gates.
* **"Delivery time" means:**
  * for end-A deliveries, the hog-line crossing at A (the moment the stone is in play);
  * for end-B deliveries, the crossing at A minus 13 s.
  `shots/<video>_detail.csv` keeps the raw crossing time (`t_cross`), the direction and
  the fit statistics, so a different convention is a one-line change.
* `shot_idx` is 0-based and in time order. `time_s` counts from the start of the video
  and is the same for the original and the proxy.
* **Thresholds:**
  * confidence ≥ 0.45, chosen by inspecting accepted and rejected candidates on proxy_01;
  * minimum gap 15 s per sheet;
  * travel offset 13 s.
  All are constants at the top of `csd/events.py` / `csd/features.py`.
* **Review page:**
  * 20 random non-detection moments **per video** (100 in total), each at least 20 s
    away from any detection;
  * thumbnails are full frames (both panels), so deliveries from either end are visible;
  * thumbnails are 448×252 WebP, 26 MB in total, committed so the page works without
    the videos.
* **Player:** plays `data/proxies/<video>.mp4` by default. It can switch to the
  originals in `data/videos/dev/` or play any local file. The ← / → keys jump to the
  previous or next shot with a 5-s lead-in (adjustable).
* Videos and proxies stay out of git (`data/` is ignored).

## 9. Next steps

1. **Use the review verdicts.** With a few hundred ✓/✗ from `review.html`, fit a
   logistic regression (or a small gradient-boosted model) on the per-event features
   already in `_detail.csv`. This replaces the hand-weighted confidence and sets the
   threshold for a chosen precision.
2. **Stone classifier on gate crops.** A small CNN on 64×64 crops around the blob
   would separate stones from wheels, feet and sticks. Those are the remaining false
   positives, and the reviewed thumbnails give the training data.
3. **Better times for end-B deliveries.** Register the moving right camera (ORB +
   homography against a reference frame per framing) and look for the stone leaving
   house B, giving true release times instead of crossing − 13 s.
4. **Track the stone across the whole visible lane** instead of only at the gate. This
   recovers stones that are hidden at the hog line but visible before or after it, and
   gives the speed for a better travel-time estimate.
5. **Automatic calibration**: detect the hog line (long near-horizontal dark line
   below the house, Hough transform) and the sheet centre lines. New camera placements
   would then need only a quick check.
6. **Game logic**: use 16 stones per end, alternating teams and the ≥ 30 s spacing as
   a prior. It can recover probable misses (gaps of about 2× the median spacing) and
   reject impossible extras.
7. Run on the originals (854×480, 15 fps) for the two-sheet views, where stones are
   only about 10 px wide at 360p.

## 10. Repository layout and how to run

```
scripts/make_proxies.sh      originals -> data/proxies/*.mp4 (640x360, 10 fps)
calib/<video>.json           hog-line gates per video (hand calibrated)
csd/calib.py                 gate geometry
csd/features.py              per-frame gate features
csd/events.py                peaks, direction fit, confidence, cleanup rules
scripts/detect.py            -> shots/<video>.csv, shots/<video>_detail.csv, shots/runtime.json
scripts/analyze.py           -> shots/ends.csv, report/ends_summary.json, report/timeline_*.png
scripts/make_review.py       -> review.html + review/thumbs/
scripts/make_player.py       -> player.html
tools/                       calibration and inspection helpers (grid, overlay, trail, timeline,
                             camera_moves, event_sheet, make_judging)
scripts/score_judging.py     scores the blind visual check
scripts/pipeline.sh          one entry point: fetch | proxies | detect | pages | all | serve
scripts/serve.py             page server with HTTP Range support (needed to seek in the videos)
scripts/app.py               the app (section 11): upload, frames, calibration API, job runner
app/                         the app's pages: index.html (drop a video), calibrate.html (editor)
tests/                       test_app.py (python -m unittest discover -s tests), e2e_app.cjs (browser)
Dockerfile, docker-compose.yml, .env.example   containerised environment (below)
```

### With Docker (any machine with Docker; nothing else to install)

```bash
docker compose build                          # Python 3.13, ffmpeg, pinned packages (requirements.lock)
docker compose up web                         # the app: http://localhost:8000/ (also /player.html, /review.html)
docker compose run --rm csd                   # command line: fetch videos if data/videos is empty -> proxies -> detect -> pages
docker compose run --rm csd detect proxy_03   # one step: fetch | proxies | detect [VIDEO..] | pages
```

The compose file mounts the repository at `/app`, so `data/`, `shots/`, `report/`,
`review/` and the two pages are written into the working copy. Settings are optional
environment variables (or a `.env` file, see `.env.example`):

| Variable | Default | Use |
|---|---|---|
| `CSD_DRIVE_URL` | the Drive folder in CLAUDE.md | where `fetch` downloads the videos from |
| `CSD_JOBS` | 1 | videos detected in parallel |
| `CSD_HOST` | 127.0.0.1 | host address the page server is published on (0.0.0.0 for other machines) |
| `CSD_PORT` | 8000 | host port of the page server |
| `CSD_ALLOWED_HOSTS` | empty | extra host names the app answers API calls for (localhost and IP addresses always work) |
| `CSD_UID`, `CSD_GID` | 1000 | Linux: user and group that own the files written into the repo (`id -u`, `id -g`) |

Checked in this VM: the container reproduces `shots/*.csv`, `shots/ends.csv`,
`review.html`, its thumbnails and `player.html` byte for byte from the same proxies
(the timeline PNGs differ only in font). A proxy of proxy_03 encoded by the container's
ffmpeg (7.1; the host has 6.1) gave the same `shots/proxy_03.csv` byte for byte; the other
four videos were not re-encoded in the container. Docker image: about 1.5 GB on disk.

### Without Docker

```bash
/opt/venv/bin/pip install -r requirements.txt          # numpy, scipy, opencv-python-headless, gdown (+ matplotlib for plots)
/opt/venv/bin/gdown --folder <Drive URL> -O data/videos/
scripts/make_proxies.sh data/videos data/proxies
/opt/venv/bin/python scripts/detect.py --jobs 4
/opt/venv/bin/python scripts/analyze.py
/opt/venv/bin/python scripts/make_review.py && /opt/venv/bin/python scripts/make_player.py
python3 scripts/app.py           # then open http://localhost:8000/ (the app), /review.html, /player.html
```

A new video needs a `calib/<video>.json`. The app's editor writes it (section 11) and can
start from another video's calibration (proxy_04 and proxy_05 share a camera position).
Editing the file by hand still works; `tools/grid.py` and `tools/overlay.py` help.

## 11. The app: drop a video, calibrate, run, watch

`docker compose up web` (or `python3 scripts/app.py` without Docker) serves a small local
web app at <http://localhost:8000/>. It uses only the Python standard library on top of the
existing code; nothing in the detector changed.

1. **Drop a video** on the home page (MP4, MOV, M4V, MKV, AVI or WebM). It is copied to
   `data/videos/uploads/<name>.<ext>` (the name is cleaned up to letters, digits, `_` and
   `-`). The 640×360 proxy starts encoding in the background right away. Very large files
   can instead be copied into `data/videos/`; they appear in the list. Dropping a file that
   is already there offers to open the existing copy.
2. **Calibrate** (`app/calibrate.html`, opens by itself after the upload). The picture is
   in the proxy's 640×360 coordinates, the space the detector works in, so what is drawn
   is exactly what `csd/calib.py` builds.
   * Backgrounds: *Clean* (median of 15 frames across the video, people disappear),
     *Frame* at any time, and *Motion trail* (what moved in 10 s, red → violet). On the
     motion trail a sliding stone draws its own path to align the arrow with.
   * *Add sheet*, then click the two ends of the hog line. An end near another sheet's
     end snaps to it.
   * Drag the green arrow tip down the sheet: the direction a stone delivered from the
     watched end travels.
   * Size the purple stone gauge on a real stone. It is *auto* by default:
     hog-line length × 0.29 / 4.75, right when the line spans the sheet.
   * Band size (8 px before, 25 px after the line) is under each sheet's *Band size*.
   * Zoom with the mouse wheel; arrow keys nudge the last handle by 0.5 px.
   * *Copy from…* loads another video's calibration as a starting point.
3. **Save & run detection** writes `calib/<video>.json` in the existing format (checked
   with the detector's own `Gate` class; a file saved without changes stays byte for
   byte the same). Then one background job runs the existing steps unchanged:
   `scripts/make_proxies.sh` (if the proxy is not ready yet) → `scripts/detect.py` →
   `scripts/analyze.py` and `scripts/make_player.py`. The page shows each step's
   progress.
4. **The shot player opens** on the new video (`player.html?v=<video>`) when the job is
   done. It now links back to the app (*＋ Add a video*, *Calibrate*).

Choices and limits:

* **One camera position per video.** The editor writes one segment for the whole video.
  Files with several camera segments still work, but must be edited by hand.
* **One job at a time.** The steps share `shots/runtime.json`, `player.html` and the CPU;
  other videos wait in a queue shown on the home page.
* **Review page not rebuilt.** The app does not rebuild `review.html`, because that
  rewrites thumbnails for every video (about a minute). Run
  `docker compose run --rm csd pages` when the review page should include the new video.
* **Gate ids.** Sheets drawn in the editor get the sheet label as gate id (`S1`). The
  hand calibrations used `L-S1`. The id only appears in `_detail.csv`.
* **Safety, for a tool on localhost.** API calls must carry an `X-CSD` header, so other
  web pages cannot trigger uploads or runs. They must also be addressed to `localhost`,
  an IP address or a name in `CSD_ALLOWED_HOSTS`, which protects against DNS
  rebinding. Video ids are looked up, never used as paths. Upload names are cleaned.

Tests (this VM, CPU only):

* `python -m unittest discover -s tests`: 6 tests, passing on the host and inside the
  Docker image. They cover upload, proxy job, the three backgrounds, calibration save
  and validation, request guards and static Range requests. Each existing calibration
  round-trips byte for byte.
* `tests/e2e_app.cjs`, a real browser (Playwright, Chromium) driving the pages with
  mouse clicks and drags:
  * **Unchanged saves:** opening each of the five videos' calibration and pressing
    *Save* leaves all five files unchanged (on the host and in Docker).
  * **Redraw from scratch:** all sheets were deleted and drawn again by clicking the
    hog-line ends and dragging the arrow at the hand-calibrated coordinates. The
    points came out exact (0 px error). *Save & run* opened the player by itself in
    82–91 s per video. All five `shots/<video>.csv` were byte-identical to the
    committed ones (136 / 200 / 95 / 140 / 159).
  * **Upload in Docker:** a 10-minute clip of proxy_03 named
    `Practice session 03 (10 min).mp4` was uploaded and opened in the editor. After
    *Copy from proxy_03* and *Save & run*, the container made the proxy, ran
    detection and opened the player in 35 s with 6 deliveries. The full proxy_03 run
    has the same 6 in its first 10 minutes.
* BLIND_RESULTS
