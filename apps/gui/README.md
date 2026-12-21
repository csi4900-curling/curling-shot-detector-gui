# Curling shot detector: GUI (apps/gui)

> Part of the mono-repo: see the [root README](../../README.md) and
> [docs/ONBOARDING.md](../../docs/ONBOARDING.md). This page covers the hog-line detector's
> pages (*Detection*, *Labelling*). The two camera modes have their own pages,
> [`web/single.html`](web/single.html) and [`web/multi.html`](web/multi.html), and their
> contract is [MODES_API.md](MODES_API.md). Commands below run from the repository root.

The web interface of the curling shot detector. You drop a video, mark the hog lines on a
frame, and a shot player opens with every delivery the backend found. In *Labelling* mode
you go through a video yourself, confirm each shot, and export the list as a CSV.

It has no detection code. It talks to a backend over the HTTP API described in
[API.md](API.md), so it can sit in front of any engine that serves that API. The detector
that does is
[csi4900-curling/curling-motion-trail-detector-api](https://github.com/csi4900-curling/curling-motion-trail-detector-api).
Labelling also works without any backend, on videos from your computer
([below](#without-a-backend)).

## Run (Docker)

```bash
docker compose up -d --build        # from the repository root
```

Open <http://localhost:8000/>. For detection, also start the backend, in a clone of the
backend repository: `docker compose up -d --build` there, before or after this one. With
both running:

1. **Drop a video** (MP4, MOV, M4V, MKV, AVI or WebM). It is uploaded to the backend, which
   starts preparing it. A file that is already there is offered to *Open* instead.
   *Cancel upload*, under the progress bar, stops an upload (a wrong file); nothing is kept.
2. **Calibrate.** The editor opens by itself. For each sheet the camera sees, click the two
   ends of the hog line, drag the green arrow down the sheet, and check the stone size.
   *How to calibrate*, at the top of the left panel (click to open it), walks through it.
3. **Save & run detection.** The page shows the backend's progress, then opens the shots.

The home page shows every video on the backend as a card: a frame of the video, its state
(*Ready*, *Needs calibration*, *Detecting · 62%*, …) and one button for the next step (*View
shots*, or *Calibrate*); its *⋯* menu has *Calibrate*, *Shots* and *Label*. The chips above
filter the cards, and the search box finds a video by name.

Every page has the same top bar: the logo and name lead back to the home page, and on a
video's pages come the video's name and, in the middle, its three
pages as tabs: **Calibrate**, **Shots** (once detection has run) and **Label**. The three
pages share one layout, a card on each side of the video, so the video keeps its place and
size from one to the next; in Chrome, Edge and Safari the switch is animated. The *?*
button explains the page and lists its keys; the moon / sun button switches between light and
dark (kept in this browser; by default the system's setting). The home page also has a card for
each camera mode (*Single camera*, *Multi camera*) with what its service is doing; those pages
share the top bar, with the two modes as its tabs. `docker compose down` stops everything;
`docker compose logs -f web` shows the gateway's log.

### Without a backend

To label videos by hand, the GUI is enough: run only `docker compose up -d --build web` from the repository root.
The home page then says no backend is running, and a click on the drop box opens the
labelling page, where you drop or choose a video from this computer. It is played
in the browser, never uploaded, and nothing is suggested. Labels are kept and exported as
with a backend (see [Labelling](#labelling)). The browser must be able to play the file:
MP4 (H.264), WebM and most MOV files work.

The calibration editor, the shot player and detection need the backend. If it is
started later, the pages pick it up without restarting the GUI.

## The pages

**Calibration editor** (`calibrate.html?v=<video>`). The guide, the camera segments and the
sheets are on the left of the picture; the houses, the notes and *Save* on the right. Under
the picture come the time bar, then the background and the zoom. The frame behind the gates can be
*Clean* (a median of frames, people removed), a *Frame* at a chosen time, or a *Motion
trail* of the next 10 s. The time bar moves by 10 s or 1 min, takes a typed time, and after
a first run steps through detected shots. Scrolling (or <kbd>+</kbd> / <kbd>−</kbd>) zooms at
the pointer, *Fit* shows the whole frame; the picture itself does not move when dragged, only
the gates, houses and their handles do. Arrow keys nudge the selected handle (<kbd>Shift</kbd>:
further), <kbd>Esc</kbd> cancels; *?* lists the keys. *Copy from…* starts from another video's
calibration (filmed from the same spot). *Save* only saves; *Save & run detection* also starts
a run.

**Shots** (`player.html?v=<video>&t=<s>`): the shot player. The list of shots is on the left
of the video, the house after the selected shot on the right (empty until the video's houses
are calibrated). <kbd>←</kbd> / <kbd>→</kbd> (or the buttons right under the video) jump between shots, each jump starting *Lead-in* seconds (5)
before the shot; <kbd>Space</kbd> plays or pauses, <kbd>R</kbd> replays. On the timeline each
shot is a stone, blue from end A, orange from end B; a click jumps to the nearest one. The
list's *All / From A / From B* keeps one end's shots. *Playback* holds *Source* (the backend's
640×360 proxy, the original video, or a file chosen on this computer), *Lead-in* and *Hide
shots below* a confidence.

**Labelling** (`label.html?v=<video>`), below.

## Labelling

Open a video's *Label* tab (or *Label* in its card's *⋯* menu). To
upload a new video straight into labelling, open `index.html?mode=label` and drop it there:
the labelling page opens on it instead of the editor, and every card's button is *Label*. *Label a file from this computer*
(`label.html?local`) plays a video from your computer without uploading it, which is what
the page does when there is no backend. Its labels are kept under the name the backend
would give the file, so they are still there if it is uploaded later.

The suggestions (detected shots) are on the left of the video, the shots you confirmed on
the right, with *Open CSV…*, *Export CSV* and *Clear all* under them. Right under the video
come the controls that move in it (*Undo* on the left; −5 s, −1 s, −0.5 s, play/pause, +0.5 s,
+1 s, +5 s; *Playback* on the right, with *Source*, *Speed* and *Lead-in*), then the confirm
buttons, the timeline, and which confirm buttons the video needs (*Sheets*, *Directions*).
*?* in the top bar lists the keys.

* Play the video, and when a stone crosses the hog line (the moment the detector's times
  stand for), press the button of its sheet and of the end it was delivered from. There
  are four (end A's two, then end B's), each with its own colour, which also marks the
  shot in the list and on the timeline:

  | button | key | colour |
  |---|---|---|
  | Sheet 1 · from A | <kbd>1</kbd> | blue |
  | Sheet 1 · from B | <kbd>2</kbd> | teal |
  | Sheet 2 · from A | <kbd>3</kbd> | orange |
  | Sheet 2 · from B | <kbd>4</kbd> | purple |

  End A is the end the camera watches (a stone delivered from there crosses the hog line in
  view); end B is the far end. When the video is calibrated, sheet 1 and sheet 2 are its
  first two sheets, in the calibration's order, and a button's tooltip gives its sheet's
  name (e.g. *S7*). Without a calibration, decide which sheet is 1 and keep to it.
* **Sheets and Directions.** Not every video shows two sheets, or has stones delivered from
  both ends. *Sheets* (1 or 2) and *Directions* (*Both ends*, *Only from A*
  or *Only from B*) hide the buttons the video does not need; the keys are then <kbd>1</kbd> to the
  number of buttons left, in the table's order (one sheet, from B only: *Sheet 1 · from B*
  is <kbd>1</kbd>). The choice is kept per video in this browser. By default a video has
  two sheets and both directions, or one sheet if its calibration has only one. Shots
  already confirmed keep their sheet and end whatever is chosen.
* Other keys: <kbd>Space</kbd> plays or pauses; <kbd>←</kbd> / <kbd>→</kbd> move 5 s
  (<kbd>Shift</kbd>: 1 s); <kbd>,</kbd> / <kbd>.</kbd> pause and move 0.5 s; the buttons
  under the video move 0.5 s (and pause), 1 s or 5 s either way; <kbd>[</kbd> /
  <kbd>]</kbd> change the speed (0.25× to 16×); <kbd>N</kbd> / <kbd>P</kbd> go to the next /
  previous suggestion; <kbd>Ctrl</kbd>+<kbd>Z</kbd> undoes. Clicking the timeline seeks.
* **Suggestions.** If the video was calibrated and went through detection, its detected
  shots are listed and marked on the timeline: click one to watch it, then confirm it
  yourself with its sheet's button, or press its *✓ Confirm* to take the detected time (and
  its sheet and end: the detector's `out` is end A, `in` end B). They are only hints;
  shots the detection missed are confirmed the same way. If the video never went through
  detection, nothing is suggested (the page links to the editor to run it, and comes back
  when it is done).
* Each confirmed shot can be removed (✕), or all of them cleared at once.
* The list is kept in this browser (localStorage), per video, as you go; nothing is sent to
  the backend. **Export CSV** downloads it as `<video>_labels.csv`; **Open CSV…** loads such
  a file back, e.g. in another browser.

The CSV has one row per confirmed shot, in time order:

| column | meaning |
|---|---|
| `video` | video id |
| `shot_idx` | number of the shot, from 0 |
| `time_s`, `time` | the shot's time, in seconds and as h:mm:ss.ss from the start of the video: the playhead when confirmed, or the detected time for a suggestion taken with *✓ Confirm* |
| `sheet` | `1` or `2`, from the button pressed or the suggestion's sheet |
| `direction` | `A` or `B`: the end the stone was delivered from (A: the end the camera watches) |
| `sheet_name` | the calibration's name of that sheet; empty without a calibration |
| `confirmed_by` | `playhead` (a sheet button at that moment) or `suggestion` (*✓ Confirm* on a suggestion) |
| `detected_shot_idx`, `detected_t_cross` | the detection paired with it (its `shot_idx`, and when its stone crossed the hog line); empty: not among the suggestions, or no detection |
| `note` | free text; empty, except for notes kept from an opened CSV that had them |

A confirmed shot and a detection are paired when they are at most 5 s apart, on the same
sheet and from the same end, closest pairs first. A detection on a third sheet or beyond
has no button: confirm it with its *✓ Confirm*. So rows with an empty `detected_shot_idx` are
shots the detection missed, and the suggestions no row points to are the detections nobody
confirmed.

## Where the files go

The GUI keeps no data of its own; a session leaves nothing in the working copy to commit.

* Uploaded videos, calibrations and detection results are stored by the backend, in its own
  folder (it keeps them out of git too). A video labelled from this computer stays where it is.
* Labels live in the browser until exported; the CSV goes to the browser's download folder.
* `.gitignore` leaves out `.env`, `node_modules/`, and video and CSV files saved anywhere in
  the working copy (test clips, exported or test-written label lists). `.dockerignore`
  keeps them out of the image's build context.

## How it reaches the backend

```
browser ──> GUI (nginx, port 8000)
              ├─ /           the pages in web/
              └─ /api/...  ──> backend (CSD_BACKEND_URL)
```

The browser only sees the GUI. nginx serves the pages and forwards every `/api/` request
to the backend unchanged (`gateway/default.conf.template`), with no size limit on uploads.
By default the backend is `csd-backend` on the Docker network `csd`: the name the backend's
compose file gives its API. Both compose files declare that network, so either can start
first and creates it; the second prints a warning that the network already exists, which
is expected. nginx resolves the backend's name while it runs, not only at start, so the
backend may start, stop or restart at any time. While none answers, `/api/` returns 503
with `{"error": "no backend is running at ...", "no_backend": true}`, and the pages switch
to working without it.

For a backend somewhere else, set `CSD_BACKEND_URL`, e.g. `http://192.168.1.20:8001` (the
backend must then be published on `0.0.0.0`).

## Settings

All optional. Put them in a `.env` file next to the root `docker-compose.yml`; `.env.example` lists
them (the camera modes add `CSD_SINGLE_URL`, `CSD_MULTI_URL` and their own settings).

| variable | default | use |
|---|---|---|
| `CSD_PORT` | 8000 | port of the GUI on this machine |
| `CSD_HOST` | 127.0.0.1 | address the GUI is published on; `0.0.0.0` makes it reachable from other machines (there is no login) |
| `CSD_BACKEND_URL` | `http://csd-backend:8001` | the backend API, as `scheme://host:port` (no path) |
| `CSD_NETWORK` | `csd` | Docker network shared with the backend |

The backend refuses requests addressed to host names it does not know (protection against
DNS rebinding); localhost and IP addresses always work. To open the GUI as, say,
`http://coach-laptop.local:8000/`, add `coach-laptop.local` to the backend's
`CSD_ALLOWED_HOSTS`.

## Code

```
web/index.html          home page: drop a video, cards of the videos and their state (?mode=label: uploads open labelling)
web/calibrate.html      calibration editor (SVG over a frame of the video), runs detection
web/player.html         shot player: video, shot list, timeline, ←/→
web/label.html          labelling: confirm shots by hand, suggestions from detection, CSV export
web/app.css             shared look of every page: light and dark colours, top bar, popovers
web/ui.js               shared behaviour: the light/dark button, the "?" and other popovers
web/favicon.svg         the logo (a house) in the browser tab
web/facades/backend.js  the facade: every call to the backend goes through it
gateway/                nginx: serves web/, forwards /api/ to the backend (checks CSD_BACKEND_URL at start)
API.md                  the HTTP API the facade expects
tests/e2e.cjs           browser tests through the gateway to a running backend
Dockerfile                  the gateway image (docker-compose.yml and .env.example are at the repository root)
web/single.html, web/multi.html, web/facades/single.js, web/facades/multi.js   the camera modes (MODES_API.md)
```

The pages are plain HTML and JavaScript, with no build step and no libraries. They never
build a backend URL themselves; they call `Backend.*` in `web/facades/backend.js`. To use
another engine, give it the API in [API.md](API.md), or change the facade's functions to
call the engine's own API and return the same shapes.

## Tests

`apps/gui/tests/e2e.cjs` drives the real pages in Chromium with Playwright, against a running GUI
and (except `label-local`) backend. It needs Node.js and Playwright; install Playwright outside the repository and
point `NODE_PATH` at it:

```bash
mkdir -p ~/csd-e2e && (cd ~/csd-e2e && npm install playwright && npx playwright install chromium)
export NODE_PATH=~/csd-e2e/node_modules
node apps/gui/tests/e2e.cjs http://localhost:8000 run proxy_03
node apps/gui/tests/e2e.cjs http://localhost:8000 unchanged
node apps/gui/tests/e2e.cjs http://localhost:8000 redraw proxy_03 --run
node apps/gui/tests/e2e.cjs http://localhost:8000 upload clip.mp4 proxy_03
node apps/gui/tests/e2e.cjs http://localhost:8000 label proxy_03 proxy_03_labels.csv
node apps/gui/tests/e2e.cjs http://localhost:8000 label-upload clip.webm clip_labels.csv
node apps/gui/tests/e2e.cjs http://localhost:8000 label-local clip.webm clip_labels.csv
```

It prints one JSON line per check and exits with 1 if any failed.

* `run VIDEO` runs detection on a video that is already calibrated and waits for the player.
* `unchanged [VIDEO..]` saves each video's calibration without changes (default: `proxy_01`
  to `proxy_05`); nothing may change.
* `redraw VIDEO [--run]` deletes every sheet, draws it again with the mouse and saves
  (`--run`: and runs detection).
* `upload FILE COPY_FROM` uploads a file, copies another video's calibration, and runs it.
* `label VIDEO [OUT.csv]` labels a video that has detections: checks the four buttons, their
  colours and order, and the control rows, accepts suggestions, confirms shots of its own with keys and buttons, undoes, reloads, exports the CSV (and keeps a copy as `OUT.csv`), then
  loads it back. It changes nothing on the backend.
* `label-upload FILE [OUT.csv]` uploads `FILE` from `index.html?mode=label`, checks that nothing is
  suggested, confirms shots with the keyboard while it plays, and exports the CSV. `FILE`
  must be a video Playwright's Chromium plays (WebM), never run through detection.
* `label-local FILE [OUT.csv]` needs the backend stopped: the home page sends the drop box to
  the labelling page, which opens `FILE` from this computer, suggests nothing, checks the
  0.5 s, 1 s and 5 s steps, exports the
  CSV, and after a reload finds the shots again when `FILE` is opened again. Then it checks
  the play button, and that one sheet, from B only, leaves one button on key 1 and is kept
  after a reload.

These flows use the backend's training videos, calibrated and with results: see the
backend's README (*The training videos*). `run`, `redraw` and `upload` change calibrations
and results on the backend; to undo that, copy its `reference/calib` and `reference/shots`
into place again there. `upload` and `label-upload` leave the uploaded video on the backend
(`data/videos/uploads/`). Test clips and `OUT.csv` files saved here are ignored by git.

Playwright's own Chromium cannot play H.264, so the tests check the shot list, not the
picture; `label-upload` plays the uploaded WebM original instead of the proxy.
