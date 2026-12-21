# Reconstructing Curling Stone Trajectories and Board States from Split-Screen Broadcast Video

**Kouakou Jedidiah Ange-Emmanuel (300314061)**  
CSI 4900: Honours Project · University of Ottawa · December 19, 2026  
**Typeset PDF + Vector Figures:** [`docs/report/report.pdf`](report/report.pdf) (built from [`docs/report/report.tex`](report/report.tex) and [`docs/report/generate_figures.py`](report/generate_figures.py))

---

## Abstract

One common format for televised curling uses a left/right split-screen frame to show both ends of a 34.747 m ice sheet at once, yet turning that video into metric stone trajectories and end-by-end board states is a non-trivial systems problem. Travel direction reverses every end, low camera angles induce 40 to 75 cm of height-dependent parallax, players occlude stones at release, constant-velocity trackers swap identities during head-on collisions, and over 80% of a two-hour broadcast is idle, making naive frame-by-frame processing brutally wasteful. We present a single, versioned five-stage pipeline built for this split-screen format. It pairs a YOLO stone detector (`stones_v4`) provided by our project supervisor and a collaborating student with pinned upstream vision models (ByteTrack, OpenCLIP `ViT-B-32`, `YOLOv8n-seg`, OpenCV SIFT/RANSAC, and RapidOCR) inside a deterministic geometry and state-reconstruction framework that abstains explicitly whenever visual support is insufficient. To keep the project scope focused, camera calibration noise was removed upfront through an explicit human-operator calibration step across three supported modes (point-and-line landmarks, a 7-DOF regulation rink template, and a direct outer-ring plus hog-line homography fit). Two-pass active-window scheduling confines expensive camera registration to active throws and 1 Hz background probes, a height-shifted pinhole projection removes stone-body parallax using fixed per-frame camera intrinsics, and a hard-sphere non-crossing inequality paired with pre/post-impact colour flips repairs 5 Hz collision identity swaps. After tracing a real head-on takeout throw visually from pixel box to final house score, we evaluate the frozen pipeline on an untouched 1080p broadcast match (`CHN-ITA`, $N=96$ human-labelled throws), achieving **100.0% precision, 100.0% recall, and 100.0% F1** (0 direction errors), 96/96 resolved boards, and 6/6 scoring teams (5/6 exact end scores, `11-2` vs. official `12-2`) purely from reconstructed stone positions and zero-shot handle colours (zero OCR input), alongside 11/12 (12/12 post-audit) exact independent OCR totals. Controlled post-freeze single-variable ablations on `CHN-ITA` confirm that removing calibrated hog promotion drops recall to 50.0% (`66.7%` F1), replacing 3D pinhole height projection with a flat homography shifts settled stones by 59.3 cm median and cuts exact end scores from 5/6 to 2/6, and settling on the latest rather than earliest quiet window drops exact end scores to 1/6. On a zero-shot out-of-distribution 480p dual-sheet club video (`proxy_01.mp4`, $N=58$ throws), event detection reaches **92.0% F1** with 0 cross-sheet spillover while flagging downstream board degradation explicitly (39/55 resolved, 16/55 unresolved). Independent centimetre-level metric position ground truth and physical identity-switch rates remain open.

---

## 1. Problem Formulation and Unified Notation

Aiming to be as approachable as possible, this report assumes no prior curling or computer-vision background. Every domain term is defined in plain geometric language when it first appears, and all symbols are collected in Table 1. A regulation curling sheet spans $L_{\text{tee}} = 34.747\text{ m}$ between two circular target zones (*houses*), each of outer radius $R_{\text{house}} = 1.829\text{ m}$ (12-foot ring) centred on a target point (*tee* or *button*). Two lines across the ice at distance $y_{\text{hog}} = 6.401\text{ m}$ in front of each tee (*hog lines*) bound valid play, and a delivered stone must cross the far hog line to stay in play. In a standard 1080p split-screen broadcast ($1920 \times 1080$), the left panel ($960 \times 1080$) views one house and the right panel ($960 \times 1080$) views the opposite house.

Given a raw recording and one operator-confirmed camera calibration per static camera pose, the system produces six structured outputs: (i) timestamped *throw events*, (ii) continuous metric trajectories $(x_t, y_t)$ in shared sheet coordinates with explicit gaps whenever alignment fails, (iii) cross-camera links associating departure and receiving views, (iv) settled before/after house configurations and radial *house scores*, (v) end-by-end score comparisons against independent scoreboard OCR, and (vi) receiving-zone speed and lateral curl kinematics (with handle spin treated strictly as a secondary, unvalidated estimate).

Five physical realities break naive tracking pipelines on this format:

1. **Direction flips every end.** Neither panel is permanently the sending or receiving camera. In odd ends stones leave the left panel and arrive in the right, and in even ends they reverse.
2. **Height parallax breaks flat homographies.** A granite curling stone has radius $R_{\text{stone}} = 0.139\text{ m}$ and body centre height $h_{\text{body}} = 0.068\text{ m}$ (cap at $0.136\text{ m}$). From a shallow broadcast camera angle, projecting a box centre onto the flat ice plane ($z = 0$) shifts its apparent position away from the camera by 40 to 75 cm (more than two stone diameters).
3. **Occlusions and 5 Hz collision identity swaps.** Players and wheelchairs routinely obscure stones at release. In the house, when a moving stone strikes a resting stone head-on, a constant-velocity tracker keeps the incoming track ID on the newly launched stone and swaps the two identities.
4. **Visually identical stones.** Up to 16 stones (eight red and eight yellow) occupy a house at once, and handle numbers are unreadable at split-screen scale. Tracker IDs therefore remain *provisional observations* and do not certify physical stone identity.
5. **Camera vibration and idle broadcast time.** Broadcast cameras experience minor pan/zoom drift while players corrupt naive keypoint matching. Meanwhile, an 8-end match lasts 2 to 3 hours, with stones in motion for only 20 to 30 s per throw.

**Design Rules and Provisional Targets.** To keep the project tractable within one semester and focus on delivering a pragmatic working solution, we imposed four rules on ourselves. First, reuse pinned upstream vision components alongside our project's stone detector. Second, run one versioned pipeline with zero per-video code branches and store calibration as an immutable record, preventing ad-hoc analysis scripts and toy solutions that have to be fiddled with for every recording. Third, fail explicitly when evidence is incomplete so missing alignment produces a geometry gap, competing tracks stay `unresolved`, and unreadable OCR stays `unknown`. Fourth, separate raw measurements from inferred quantities.

To set realistic accuracy thresholds before benchmarking, we surveyed existing curling vision systems, including overhead marked-stone laboratory tracking (Murata et al., *Scientific Reports* 2022), close-range single-camera stone-bottom tracking (`~2 cm` mean error under dedicated camera placement in Matsumiya et al., *SCITEPRESS* 2024), and broadcast multi-camera benchmarks (CurlObserver and CurlingHunter). That survey confirmed both that no public multi-view broadcast dataset with centimetre-level ice coordinates is openly downloadable and that shallow end-wall broadcast cameras magnify single-pixel jitter near the far hog line to several centimetres on the ice. Grounding our acceptance thresholds in sheet geometry, we adopted provisional targets of **10 cm median** position error (strictly inside one stone radius, $R_{\text{stone}} = 13.9\text{ cm}$) and **25 cm 95th-percentile** error (within one stone diameter, $27.8\text{ cm}$, and under half a $61.0\text{ cm}$ house ring band), which suffices to preserve tactical ring placement and radial house ordering on standard non-measure shots. *These are provisional acceptance targets, and actual metric position error has not yet been measured against independent ground truth.*

| Symbol | Meaning | Symbol | Meaning |
| :--- | :--- | :--- | :--- |
| $L_{\text{tee}}$ | Tee-to-tee length ($34.747\text{ m}$) | $\mathbf{P}, \mathbf{M_h}$ | Pinhole matrix and shifted plane at height $h$ |
| $R_{\text{house}}, R_{\text{stone}}$ | Outer ring radius ($1.829\text{ m}$), stone radius ($0.139\text{ m}$) | $\mathbf{A_t}$ | Frame-to-reference 4-DOF similarity |
| $y_{\text{hog}}$ | Tee-to-hog distance ($6.401\text{ m}$) | $L, M, D$ | Pixel-line, promoted rec./dep. events |
| $h_{\text{body}}, h_{\text{cap}}$ | Heights of stone body ($0.068\text{ m}$) and cap ($0.136\text{ m}$) | $d_{\text{unsw}}, d_{\text{sw}}$ | Unswapped vs. swapped step sum |
| $(u, v)$ | Image pixel coordinates ($1920 \times 1080$) | $f_s$ | Active sampling rate ($5\text{ Hz}$, $\Delta t = 0.2\text{ s}$) |
| $(x, y)$ | Local or shared rink coordinates (m) | TP, FP, FN | One-to-one matched throws ($\pm 20\text{ s}$) |

---

## 2. Pipeline Architecture, Calibration, and Complexity

Our pipeline executes five sequential stages, snapshotting all 45 executable source and config files with SHA-256 digests before each run:

```mermaid
flowchart TD
    V["Split-Screen Broadcast MP4 + Explicit Operator Calibration"] --> S1
    subgraph S1["Stage 1: Observations (two-pass active-window scheduling)"]
        P0["Pre-pass: Integrity<br/>10 s panel-change scan (diagnostic frozen-panel report)"]
        P1["Pass 1 (5 Hz, Intel iGPU / OpenVINO)<br/>stones_v4 YOLO + ByteTrack + dual-hog active schedule"]
        P2["Pass 2 (CPU)<br/>1 Hz Probe + 5 Hz Active SIFT/RANSAC + YOLOv8n-seg Mask<br/>+ Height-Shifted Projection M_h + 20 s RapidOCR Poll"]
        P0 --> P1
        P1 --> P2
    end
    S1 --> S2["Stage 2: Stone Colour<br/>OpenCLIP ViT-B-32 (zero-shot) + GOP-Aware Sequential Decode"]
    S2 --> S3["Stage 3: Cross-View Handoff & Shared Rink<br/>Metric Hog Crossings (L / M / D) + Temporal/Colour Pairing + 34.747 m Sheet"]
    S3 --> S4["Stage 4: Boards, Collision Repair & Score<br/>Earliest Quiet Settle + Hard-Sphere Swap Repair + Radial Scoring + Kinematics"]
    S4 --> S5["Stage 5: Synchronized Viewers & Provenance Bundle<br/>Throws · Trajectories · Stone Observations · Calibration Evidence · summary.json"]
```

| Stage | Component | Origin | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| Pre-pass | Panel-change scan | Project deterministic check | Diagnostic 1 Hz frozen-panel check (`10 s` frame difference) |
| Stage 1 (Pass 1) | `stones_v4` (`yolo26m.yaml`) | Supervisor & collaborating student | Single-class curling stone detection on OpenVINO iGPU (`5 Hz`, `conf >= 0.1`) |
| Stage 1 (Pass 1) | ByteTrack | Pinned upstream tracker | Per-panel frame-to-frame box tracking (`3.0 s` buffer, `match_thresh = 0.85`) |
| Stage 1 (Pass 2) | OpenCV SIFT + RANSAC, `YOLOv8n-seg` | Pinned upstream vision models | Scheduled frame-to-reference 4-DOF registration and person masking |
| Stage 1 (Pass 2) | RapidOCR | Pinned upstream OCR model | 20 s polling of the upper-right scoreboard crop |
| Stage 2 | OpenCLIP `ViT-B-32` | Pinned upstream VLM | Zero-shot red vs. yellow handle classification in 180-frame GOP batches |

### Explicit Camera Calibration (`prototype/rink_calibration.py`, `prototype/rink_template.py`)

To keep the project scope focused, camera calibration noise was removed upfront through an explicit human-operator calibration step. On one clear reference frame per panel, the operator defines the geometric mapping between image pixels and local rink metres using one of **three** supported calibration workflows (`points`, `template`, or `direct`). Every saved record is sealed with SHA-256 digests over both its parameters and the reference image, and it is never refitted to stone trajectories during inference.

**Why a 3D pinhole camera matters (instead of a flat 2D homography).** A flat 2D homography treats the entire scene like a flat sheet of paper lying on the ice ($z = 0$). That works for the painted house rings, which have zero thickness, and fails on a 3D granite stone whose detected bounding-box centre sits $6.8\text{ cm}$ *above* the ice. Viewed from a shallow broadcast camera angle, an object floating $6.8\text{ cm}$ above the ice lines up with an ice pixel $40\text{ to }75\text{ cm}$ farther back (much like a low sun casts a long shadow). Undoing that $40\text{ to }75\text{ cm}$ shift requires knowing *where the camera lens sits in 3D space above the sheet* so we can trace a straight ray of light from the camera through the pixel and stop that ray on the elevated plane $z = h_{\text{body}} = 0.068\text{ m}$ instead of continuing down to $z = 0$. That "single 3D viewpoint plus straight light rays onto a flat pixel grid" model is a **pinhole camera**. All three calibration modes recover a $3 \times 4$ pinhole matrix $\mathbf{P} = \mathbf{K}[\mathbf{R} \mid -\mathbf{R}\mathbf{C}] = [\mathbf{p_1}, \mathbf{p_2}, \mathbf{p_3}, \mathbf{p_4}]$ (3D camera position $\mathbf{C}$ above the ice, viewing orientation $\mathbf{R}$, and focal length $f$ in pixels around each panel's centre $(480, 540)$ or $(1440, 540)$). Keeping the vertical $z$-column $\mathbf{p_3}$ lets us intersect each pixel ray with any horizontal plane at height $h$ via the $3 \times 3$ shifted matrix $\mathbf{M_h} = [\mathbf{p_1}, \mathbf{p_2}, \mathbf{p_4} + h\mathbf{p_3}]$.

1. **Point-and-line landmark mode (`points`, `rink_calibration.py`):** The earliest workflow lets the operator click individual rink intersections or ring arcs (split into `>= 6` fit points and `>= 3` held-out check points within a `6 px` / `15 cm` residual gate) plus two lengthwise parallel rink lines to constrain perspective and fit a physical pinhole camera (`pinhole_calibration.py`).
2. **7-DOF regulation template and constrained hog-handle editing (`template_panel()` and `edit_hog_handle()`):** Clicking individual point intersections was tedious when rings were partially cropped, so for standard end-on broadcast cameras (`KOR-EST`, `CHN-ITA`) the operator instead drags a connected 3D regulation template showing the 12-foot, 8-foot, and 4-foot rings (radii `1.829 m`, `1.219 m`, `0.610 m`) and the hog line at `±6.401 m` from the tee. Seven bounded parameters control the virtual camera: lateral offset $x_{\text{cam}} \in [-30, 30]\text{ m}$, distance $d_{\text{cam}} \in [2, 150]\text{ m}$, height $h_{\text{cam}} \in [0.5, 30]\text{ m}$, focal length $f \in [200, 50000]\text{ px}$, and yaw, pitch, and roll. When operators dragged the distant hog-line handle by hand, changing focal length or pitch to move the hog line caused the already-aligned house rings to shift away from the painted ice rings. `edit_hog_handle()` decouples the two via constrained nonlinear optimization (`scipy.optimize` `SLSQP` warm-started from `least_squares`): it pulls the projected hog handle toward the cursor while pinning the house centre within `0.05 px` and keeping 181 sampled points per ring within a user-chosen radial tolerance (`0.1` to `12 px`), verified independently against exact OpenCV closest-ellipse distances (`cv2.fitEllipse`, `cv2.getClosestEllipsePoints`) over 721 points per ring.
3. **Direct 4-point outer-ring plus hog-line calibration (`direct_homography_panel()`, commit `3617536`):** The bounded 7-DOF template was designed for end-on broadcast cameras looking down the length of the sheet, and its fixed position and angle bounds could not represent oblique diagonal club cameras such as `proxy_01.mp4`. As we were wondering how to tackle that setback after fighting with the 7-DOF template sliders, the intuitiveness of simply dragging the four outer-ring edges to their visible positions on the ice led to the implementation of direct outer-ring plus hog-line calibration (`3617536`). The operator drags five landmarks directly onto the frame: the four cardinal edges of the 12-foot outer ring (`left`, `right`, `play`, `behind`) and the hog-line centre (`hog`). Those five pixel-to-rink pairs fit an ice-plane homography (`cv2.findHomography`) and optimize an unconstrained 3D pinhole camera across multiple focal-length initializations (`800`, `2000`, `5000 px`), gated on max handle reprojection error $\le 12.0\text{ px}$, camera height above the ice ($C_z > 0$), and $+Z$ pointing visually upward at the tee. Recovering $\mathbf{P}$ gives oblique club videos the exact same height-shifted projection $\mathbf{M_h}$ and SIFT drift transport as 1080p broadcasts.

### Core Algorithms (Summary)

- **Algorithm 1 (Stage 1: Two-Pass Active-Window Observation & Height Projection):** Runs a 1 Hz diagnostic frozen-panel pre-pass (`10 s` panel difference). In Pass 1, runs 5 Hz `stones_v4` (`conf >= 0.1`, explicit OpenVINO iGPU, no silent CPU fallback) and ByteTrack (`3.0 s` buffer, `match_thresh = 0.85`) to schedule `[-18 s, +35 s]` active windows around hog crossings. In Pass 2, runs CPU SIFT/RANSAC similarity registration only on scheduled frames plus 1 Hz probes (fast `0.5x` pass with full-res and `YOLOv8n-seg` person-mask fallback), requiring all five deterministic registration gates (including a 20% held-out correspondence check) to pass before transporting $\mathbf{P_t} = \mathbf{A_t} \mathbf{P_{\text{ref}}}$ and projecting via $\mathbf{M_h}^{-1}$ with positive-depth (cheirality) validation.
- **Algorithm 2 (Stages 2 to 4: Colour, Cross-View Handoff, Quiet Settle & Collision Repair):** Classifies timestamped track crops with OpenCLIP `ViT-B-32` in 180-frame GOP batches. Backfills *only* `geometry_skipped_inactive_interval` frames within 15 s (while leaving `alignment_unverified` frames unmapped). Detects calibrated metric hog crossings at $y = \pm 6.401\text{ m}$, deduplicates within 15 s, promotes unclaimed receiving (`M`) and departure (`D`) crossings, and pairs opposite-panel tracks within `[0, 35] s`. Repairs 5 Hz head-on collision ID swaps via the hard-sphere non-crossing inequality ($d_{\text{sw}} < 0.75\,d_{\text{unsw}}$ plus OpenCLIP colour flip, or stricter $0.50\,d_{\text{unsw}}$ kinematic tier). Finds the earliest 2.0 s quiet window ($\le 0.05\text{ m}$ movement) and scores the house by exact radial distance $\lVert (x, y) \rVert_2 \le R_{\text{house}} + R_{\text{stone}}$.

### Key Engineering Design Justifications

- **Height-Shifted Pinhole Projection ($\mathbf{M_h}$) vs. Flat Homographies and ByteTrack Velocity:** ByteTrack's internal Kalman velocity lives in raw uncalibrated image pixels per frame (`px/frame`), distorted by perspective foreshortening and camera vibration, and assumes constant pixel velocity solely as a box-association heuristic (causing the exact collision ID swaps repaired in Stage 4). Even in metric coordinates, flat ice projection ($z = 0$) ignores the stone's $h_{\text{body}} = 0.068\text{ m}$ height and shifts stones by 40 to 75 cm. Using $\mathbf{M_h} = [\mathbf{p_1}, \mathbf{p_2}, \mathbf{p_4} + h\mathbf{p_3}]$ removes parallax directly while transporting camera drift via $\mathbf{P_t} = \mathbf{A_t} \mathbf{P_{\text{ref}}}$.
- **Explicit Operator Calibration vs. Automatic Ring Fitting:** Players, glare, and cropped rings made automatic homographies brittle across venues. Exposing landmark, 7-DOF template, and direct outer-ring plus hog-line modes as immutable SHA-256-sealed records keeps geometry explicit and auditable.
- **5 Hz ByteTrack + Two-Pass Scheduling vs. Dense Point Tracking:** On local CPU hardware, upstream CoTracker3 took 1,938 s (32.3 min, 111x slower than real time) for one 14 s clip. Two-pass scheduling skips 20 to 49% of frames from SIFT registration (`6,613/32,221` on `CHN-ITA` and `18,633/38,112` on `proxy_01.mp4`), keeping full-match processing feasible on modest local hardware.

---

## 3. Concrete Worked Example: Tracing One Real Takeout Throw (`M00041`)

To show visually and numerically how each stage transforms raw video into settled house points, Figure 1 and the table below trace **End 5, Throw 10 (`M00041`)**, an Italian yellow head-on takeout on the untouched frozen `CHN-ITA` match (`9e2159a54f1c`):

![Figure 1: Visual trace of End 5, Throw 10 (M00041) on frozen unseen match CHN-ITA. Top (a-d): cropped broadcast frames with saved YOLO boxes showing left departure (ID 7160), right house approach (+59.7 cm flat-ice parallax), the 0.20 s ByteTrack collision ID swap at impact, and the repaired settled house (ITA +1). Bottom (e-f): full-sheet metric trajectory with 2.9 mm cross-view lateral agreement and regulation house collision ID-swap repair.](report/fig_m00041_worked_example.png)

| Time (s) | Event / Stage | Panel | Pixel $(u, v)$ | Flat Ice $(x, y)$ | Height-Adj. $(x, y)$ | Parallax / Note |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `4835.20` | Departure emerges | Left | `(150.1, 63.1)` | `(-0.16, -10.32)` | `(-0.16, -9.98)` | `+34.2 cm` shift |
| `4837.60` | Last left observation | Left | n/a | n/a | `(-0.29, 16.31)*` | Handoff start |
| `4838.60` | First right observation | Right | `(450.4, 341.6)` | `(-0.30, 13.31)` | `(-0.29, 13.72)` | `+41.6 cm`, $\Delta x = 3\text{ mm}$ |
| `4842.09` | Receiving hog crossing | Right | n/a | n/a | $y = +6.40\text{ m}$ | Promoted `M00041` |
| `4843.40` | House approach | Right | `(461.0, 201.8)` | `(-0.31, 2.96)` | `(-0.30, 3.56)` | `+59.7 cm` shift |
| `4844.80` | Pre-hit (`7168` / `6700`) | Right | n/a | n/a | `(-0.25, 0.76)` / `(-0.23, 0.21)` | Yel / Red before hit |
| `4845.00` | Swap step (`7168` / `6700`) | Right | n/a | n/a | `(-0.21, -0.16)` / `(-0.26, 0.77)` | `1.479 -> 0.386 m` |
| `4845.60` | Quiet settle (`+2 s`) | Right | n/a | n/a | `(-0.26, 0.70)` / exits back | House flips to `ITA +1` |

*\*Shared rink metres: `y_rink = 16.31 m` left end to `21.03 m` right start, giving a `4.72 m` gap in `1.00 s` (`4.72 m/s` implied speed) with `2.9 mm` lateral disagreement.*

- **Parallax:** Flat ice projection errs by `+41.6 cm` at right-panel entry and `+59.7 cm` approaching the house (`+73.9 cm` past the tee).
- **Hard-sphere collision repair:** Between `4844.80` and `4845.00 s`, raw ByteTrack jumps resting red stone `6700` backward `0.564 m` and incoming yellow stone `7168` straight through it by `0.915 m` ($d_{\text{unsw}} = 1.479\text{ m}$). Swapping tails cuts the step sum to $d_{\text{sw}} = 0.369 + 0.017 = 0.386\text{ m}$ ($0.261\times$, saving `1.093 m`) while OpenCLIP confirms the exact colour flip (`6700` changes from red to yellow, and `7168` changes from yellow to red).
- **Settle & scoring:** Earliest quiet window (`4845.60-4847.60 s`) leaves Italy's yellow stone at radius `0.740 m` beating China's remaining red stone at `1.371 m`, changing the house from `CHN +1` to `ITA +1` (pre-impact receiving speed `2.15 m/s`, curl `-0.294 m`).

---

## 4. Experimental Evaluation

Recordings were partitioned prior to inference. `CAN-SWE 2024` and `NOR-CZE` (`0-840 s`) served for development, and `KOR-EST` (122 blinded labels) served for validation. `LAT-SCO` and `SVK-CZE` were reclassified from test to development after driving code fixes, and `NOR-SWE` was withdrawn due to a 24.9 min dead right panel. `CHN-ITA` (96 human playhead labels in `China_Italy_labels.csv`) served as the untouched frozen unseen broadcast test, and `proxy_01.mp4` (480p 15 fps dual-sheet diagonal club footage, 58 Sheet 2 labels) served as a zero-shot out-of-distribution (OOD) stress test.

### Quick-and-Dirty Component Feasibility Checks (Pre-Freeze Development)

Before freezing the pipeline, we ran targeted sanity and runtime checks on `NOR-CZE` and `CAN-SWE` development clips to filter out infeasible backends and duplicate-box defaults. Here **Non-Maximum Suppression (NMS)** refers to standard detector post-processing that suppresses overlapping duplicate bounding boxes predicted on the same stone (at intersection-over-union threshold `IoU = 0.7`):

| Check | Setup Compared | Observed Result | Engineering Decision |
| :--- | :--- | :--- | :---: |
| Duplicate box suppression | `stones_v4` NMS-free head vs. upstream NMS (`IoU=0.7`, 10 dev frames) | `24/24` stone hits kept, duplicate boxes `4 -> 0` | Enable NMS |
| Zero-shot colour sanity | OpenCLIP `ViT-B-32` zero-shot on saved dev crops (Set 1 + Set 2) | `61/61` readable single stones (`100%`), `2/39` mixed clusters forced | Keep + flag |
| Dense point-tracker runtime | CPU CoTracker3 (14 s clip) vs. 5 Hz iGPU YOLO + ByteTrack | `1,938 s` (`111x` slower than real time) vs. real-time iGPU | Reject CPU CoTracker3 |
| Two-pass SIFT scheduling | Pixel-line trigger only vs. `+ 1 Hz` both-panel probe (`CAN-SWE`, `101,951` frames) | `181/246` vs. `246/246` crossings (`100%` of dense) at `-32.6%` SIFT frames | Two-pass + `1 Hz` probe |
| Sequential GOP colour decode | Per-frame random video seek vs. bounded forward GOP decode (`773` frames) | `177.8 s -> 65.2 s` (`2.73x` faster, SHA-256 byte-identical frames) | Sequential GOP decode |
| Early settle pilot | Motion posterior threshold vs. earliest quiet window (`NOR-CZE`, 10 throws) | Settled boards `8/10 -> 9/10`, trims 235 post-throw clearing samples | Earliest quiet window |

### Controlled Single-Variable Downstream Ablations (`CHN-ITA`, $N = 96$ Throws)

To measure the actual end-to-end contribution of each downstream mechanism without small-sample noise, we ran controlled single-variable ablations on cached Stage 1 and Stage 2 observations from the `CHN-ITA` broadcast match (`9e2159a54f1c`, $N = 96$ human-labelled throws, official 6-end score `CHN 4-2-0-3-1-2 = 12`, `ITA 0-0-2-0-0-0 = 2`). *Provenance note:* each run replays Stages 3 and 4 at `HEAD` (`40ad78c1`) inside an isolated folder (`validation/post-freeze-ablations-2026-12-19/`) while toggling exactly one mechanism off, leaving the untouched frozen evaluation directory (`9e2159a54f1c`) verified unchanged by SHA-256 (`6a119545...`):

| Pipeline Variant (`CHN-ITA`, $N=96$) | Throw TP / FP / FN | Event F1 | Missing Traj. Geom. | Throw Scores Changed | Scoring Teams | Exact End Scores | Reconstructed Final Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full pipeline (`HEAD` baseline)** | **96 / 0 / 0** | **100.0%** | **262 / 62,501 (0.42%)** | **0 / 96 (ref.)** | **6 / 6** | **5 / 6** | **`CHN 11 - 2 ITA`** (`L1 = 1`) |
| `-` Calibrated `M`/`D` hog promotion (`L` only) | 48 / 0 / 48 | 66.7% | 117 / 19,313 (0.61%) | 48 missed throws | 3 / 6 (4 ends) | 1 / 6 | `CHN 8 - 0 ITA` (`L1 = 6`) |
| `-` Pinhole height shift (flat ice $z = 0$) | 96 / 0 / 0 | 100.0% | 262 / 62,442 (0.42%) | **21 / 96** (`59.3 cm` med. shift) | 5 / 6 | **2 / 6** | `CHN 12 - 0 ITA` (`L1 = 2`) |
| `-` Earliest quiet settle (latest quiet window) | 96 / 0 / 0 | 100.0% | 262 / 62,501 (0.42%) | **21 / 96** (`27/96` count flips) | 2 / 6 | **1 / 6** | `CHN 3 - 0 ITA` (`L1 = 11`) |
| `-` Hard-sphere collision ID-swap repair | 96 / 0 / 0 | 100.0% | 262 / 62,501 (0.42%) | **3 / 96** (`M00021/22/41` invert) | 6 / 6 | 5 / 6* | `CHN 11 - 2 ITA`* |
| `-` Stationary inactive-window backfill | 96 / 0 / 0 | 100.0% | **4,773 / 62,501 (7.64%)** | 0 / 96 | 6 / 6 | 5 / 6 | `CHN 11 - 2 ITA` (`L1 = 1`) |

*\*End-final totals match `full` when collision repair is disabled only because none of the 5 head-on collision throws fell on an end's 16th stone, so subsequent throws and fresh crops overwrote the house before the end closed. On the collision throws themselves, disabling swap repair immediately inverts the post-throw house score on 3 takeouts (including worked example `M00041`, which flips from `ITA +1` to a false `CHN +2`), teleports the delivered stone's resting endpoint by `3.73 to 5.43 m` onto the ejected target stone, and raises inconsistent-colour track warnings from `45` to `51`.*

Every mechanism pulls distinct, measurable weight:
- **Calibrated hog promotion (`+33.3` F1 points, `+50.0%` recall):** Relying on the static pixel line alone (`L`) captures `47/48` right-panel departures and only `1/48` left-panel departures (where the thrower and wheelchair occlude the hog line), collapsing end segmentation from 6 ends to 4.
- **3D pinhole height projection (`2/6 -> 5/6` exact ends):** Projecting onto flat ice ($z = 0$) shifts all `283` settled in-play stone observations away from the camera by **59.3 cm median** (`67.3 cm` p95, `69.2 cm` max), shifting the delivered stone's endpoint by `> 28 cm` on `43/96` throws, altering `21/96` per-throw house scores, and wiping out Italy's End 3 score (`CHN 0-2 ITA` flips to `CHN 1-0 ITA`).
- **Earliest quiet-window settle (`1/6 -> 5/6` exact ends):** Picking the latest quiet window before the next throw lets post-throw sweeping and between-end house clearing empty the board before scoring (`M00016` drops `CHN +4 -> 0`, `M00031` drops `ITA +2 -> 0`), cutting exact end scores to `1/6`.
- **Inactive-window backfill (`18.2x` fewer trajectory gaps):** Active `[-18 s, +35 s]` SIFT windows already cover all 96 throw boundaries (keeping end scores intact), while backfilling idle frames from the nearest verified homography cuts missing trajectory geometry along resting tracks from `7.64%` down to `0.42%`.

### End-to-End Evaluation Across Splits

| Match (Split) | $N_{\text{true}}$ | TP / FP / FN | Precision | Recall | F1 | Resolved Boards | Scheduled Reg. (L / R) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `KOR-EST` initial (Val, frozen) | 122 | 64 / 1 / 58 | 98.5% | 52.5% | 68.5% | 61/65 (93.8%) | 98.4% / 99.5% |
| `KOR-EST` rebuild (Val, dev) | 122 | 122 / 0 / 0 | 100.0% | 100.0% | 100.0% | 122/122 (100%) | 98.4% / 99.5% |
| **`CHN-ITA` (Frozen test, 1080p)** | **96** | **96 / 0 / 0** | **100.0%** | **100.0%** | **100.0%** | **96/96 (100%)** | **98.8% / 99.1%** |
| **`proxy_01` (OOD, 480p)** | **58** | **52 / 3 / 6** | **94.5%** | **89.7%** | **92.0%** | **39/55 (70.9%)** | **100% / 100%** |

- **`CHN-ITA` Frozen Unseen Test (1080p, `9e2159a54f1c`, `5c0b770`, 19,678 s):** **96/96 TP, 0 FP, 0 FN, 0 direction errors** (`48/48` left, `48/48` right, median crossing-minus-release offset `+12.16 s`, range `0.14-17.95 s`). All 6/6 ends segmented (`16x6 = 96`), 96/96 boards resolved, 6 collision swaps repaired across 5 throws, and zero-OCR board-only end scores matched official scores on **6/6 scoring teams** and **5/6 exact end scores** (`CHN 11-2 ITA` vs. official `12-2`, off by 1 stone in End 4). Independent OCR matched 11/12 totals (`12/12` after post-audit snapshot fix). Receiving kinematics produced speeds for 96/96 throws (median `1.13 m/s`, range `0.73-2.80 m/s`), with 89/96 cross-view links (median mid-ice speed `3.19 m/s`).
- **`proxy_01.mp4` Zero-Shot OOD Transfer (480p dual-sheet, `8339a8e26948`, `3617536`, 15,830 s):** Calibrating only Sheet 2 with the direct 4-point outer-ring plus hog-line UI yielded **92.0% F1** (52 TP, 3 FP, 6 FN, 29/29 Right-to-Left recall, **0 spillover** from 61 Sheet 1 throws) and 6/6 ends segmented, while flagging downstream degradation explicitly at 480p (39/55 resolved boards, 16/55 `unresolved`, 9/55 unique camera links).

---

## 5. Strengths, Weaknesses, and Failure Modes

1. **Departure-Line Player Occlusion (Recall 52.5% -> 100%).** On `KOR-EST`, players occluded 59/64 odd-end departures at the left pixel line. Promoting unclaimed calibrated receiving-panel hog crossings (`M` events) resolved this structurally. On `CHN-ITA`, 47 of 96 throws entered via receiving promotion (`48 L`, `47 M`, `1 D`) with 0 false positives.
2. **5 Hz Collision Swaps & Reused Tracker IDs.** Hard-sphere repair plus colour flips fixed all 6 swaps on `CHN-ITA`. On `LAT-SCO` (`L00071`), ByteTrack reused an old ID 536 s later, merging an earlier resting stone into a later throw. Arrival re-anchoring, already-resting-stone rejection, and contiguous-episode clipping ($\le 30\text{ s}$ gaps) eliminated this defect.
3. **Frozen Broadcast Panels vs. Live Wide-Shot Motion.** A 10 s per-panel image-mean probe caught `NOR-SWE`'s 24.9 min dead panel, yet on `SVK-CZE` it falsely flagged a quiet live wide shot containing a small moving stone (dropping 55/89 samples). Because dead panels with live overlays overlap quiet live wide shots in pixel-difference space, the probe runs in diagnostic-only mode pending a detection-based dead-panel veto.
4. **480p OOD Degradation, Spin Noise & Unmeasured Ground Truth.** At 480p (`proxy_01`), tiny crops degrade handle colour and cross-view links (16.4% vs. 92.7% on 1080p). In pre-audit `3617536`, unresolved end-final throws caused mid-end board substitution (`RED 4 - YEL 14`) and a hardcoded handedness sign blocked oblique backfill (34.9% missing geometry). Post-audit fixes abstain explicitly (`partial_unknown_ends`) and recover oblique backfill (`34.9% -> 0.07%` missing geometry). Separately, crop-period spin failed on 7/8 receiving views in `NOR-CZE` and fabricated 26 half-turn estimates from negative noise (e.g. `-0.028`) on `CHN-ITA` before post-audit positive similarity floors rejected all 26 (`physical_revolutions: null`). Centimetre-level metric position error and physical identity-switch rate remain unmeasured against independent ground truth.

---

## 6. Conclusion

We built a five-stage pipeline for split-screen curling broadcasts that combines the `stones_v4` stone detector (provided by our supervisor and a collaborating student) and pinned upstream vision models with 3D pinhole height-shifted geometry, three explicit operator calibration modes (point-and-line landmarks, 7-DOF regulation template, and direct outer-ring plus hog-line homography), two-pass active-window scheduling, earliest quiet-board settle detection, and hard-sphere collision ID-swap repair. On an untouched frozen 1080p match (`CHN-ITA`), the pipeline achieved 96/96 TP (100.0% F1, 0 direction errors), 96/96 resolved boards, and 6/6 scoring teams (5/6 exact end scores) purely from reconstructed geometry and zero-shot handle colours, backed by 11/12 (12/12 post-audit) independent OCR totals. Controlled single-variable ablations on `CHN-ITA` verified that calibrated hog promotion (`+50.0%` recall), 3D pinhole height projection (`59.3 cm` parallax removal, `2/6 -> 5/6` exact ends), earliest quiet-window settling (`1/6 -> 5/6` exact ends), collision ID-swap repair (preventing mid-end takeout score inversions such as `M00041`), and inactive-window backfill (`18.2x` fewer trajectory gaps) each drive distinct end-to-end gains. On 480p dual-sheet OOD club footage (`proxy_01.mp4`), event detection retained 92.0% F1 with zero cross-sheet spillover while flagging downstream degradation explicitly. Closing the remaining scientific gaps requires independent centimetre-level metric position ground truth, physical identity-switch scoring across dense clusters, and a detection-based dead-panel veto.

---

## Appendix: Provenance, Post-Audit Regression Check & Reproducibility

### Run Provenance Ledger

| Match (Role) | Job ID | Commit | Calibration Record | Labels | Wall Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `KOR-EST` (Val, frozen) | `a5aeed917bb2` | `ae2db12` | `f77e3e3b963c` (7-DOF) | 122 blinded | 30,034 s |
| `KOR-EST` (Val, dev) | `2edc016d7c2a` | dev | `f77e3e3b963c` (reused) | 122 blinded | 447 s (Stages 3 to 5) |
| `CHN-ITA` (Frozen test) | `9e2159a54f1c` | `5c0b770` | `69dd23d4eb33` (7-DOF) | 96 CSV + official score | 19,678 s (3.05x RT) |
| `proxy_01` (OOD test) | `8339a8e26948` | `3617536` | `3bb39fd729d3` (4-pt) | 58 Sheet 2 CSV | 15,830 s (2.08x RT) |

### Post-Audit Hardening & Isolated Regression Check (Commit `40ad78c1`, Dec 19, 2026)

A five-subsystem code audit fixed defects across calibration and geometry (direct-mode Z-up orientation, 12 px residual gate, positive-depth cheirality, $L_2$ reprojection gating, bundle `record_sha256` sealing, empty YOLO polygon guard, scale-collapse registration checks), observation and OCR (Pass 2 seek checks, separate Pass 1/2 progress files, `StoneDetector` device checks, raw-digit OCR gating, `frozen_panel` exit codes and `fps` scaling, time-bounded crossing re-emission), downstream analytics (contiguous-episode clipping, prohibiting backfill on `alignment_unverified`, `build_state_timeline` active-end and both-end house reporting, viewer `null`-gap and `lateral_sign` fixes, positive similarity floors on spin estimation, complete-over-partial OCR snapshots, prohibiting mid-end board substitution), and workbench security. Unit tests expanded from 228 to **336 passed** (`ruff check` clean). Isolated Stages 3 to 5 rebuilds on saved `CHN-ITA` and `proxy_01` observations verified zero event regression while preserving original frozen job folders untouched:

| Metric | `CHN-ITA` (`5c0b770`) | `CHN-ITA` (`40ad78c1`) | `proxy_01` (`3617536`) | `proxy_01` (`40ad78c1`) |
| :--- | :---: | :---: | :---: | :---: |
| Events (TP/FP/FN, F1) | 96/0/0 (100.0%) | 96/0/0 (100.0%, 0 diffs) | 52/3/6 (92.04%) | 52/3/6 (92.04%, 0 diffs) |
| Resolved boards | 96 / 96 | 96 / 96 | 39 / 55 | 39 / 55 |
| Board end scores | 6/6 teams, 5/6 exact | 6/6 teams, 5/6 exact | 3/6 (+3 subst.) | 3/6 (3 explicit abstentions) |
| Independent OCR | 11 / 12 exact | **12 / 12 exact** | n/a | n/a |
| Missing traj. geometry | 250 (0.40%) | 262 (0.42%, no unv. fill) | 13,060 (34.9%) | **31 (0.07%, oblique fix)** |
| False noise spin peaks | 26 (sim. < 0) | **0 (rejected)** | 0 | 0 |

### Exact Reproduction Commands

```sh
./curling-workbench                                                                                  # Launch web UI (127.0.0.1:8766)
./feasibility/scripts/python.sh -m pytest -q prototype/tests                                         # Run all 336 unit/behavioral tests
PYTHONPATH="$PWD" ./feasibility/scripts/python.sh validation/post-freeze-ablations-2026-12-19/run_chn_ita_ablations.py  # Reproduce CHN-ITA ablations
./feasibility/scripts/python.sh validation/post-freeze-ablations-2026-12-19/generate_m00041_visual.py # Regenerate Figure 1 (worked throw M00041)
./feasibility/scripts/python.sh docs/report/generate_figures.py                                      # Regenerate vector PDF figures
tectonic docs/report/report.tex                                                                      # Compile docs/report/report.pdf
```
