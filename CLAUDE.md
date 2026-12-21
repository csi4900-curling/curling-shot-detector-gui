# Curling shot detector (mono-repo)
apps/gui/: static pages (web/, no build step, no libraries) served by nginx (gateway/). The gateway
forwards /api/single/ to services/gamestate (CSD_SINGLE_URL, :8102), /api/multi/ to services/llm-video
(CSD_MULTI_URL, :8103), both with the prefix stripped, and /api/ to the fixed-camera detector
(CSD_BACKEND_URL, csd-backend:8001: services/detector, its own CLAUDE.md; never commit its data/, calib/,
runs/, shots/, models/ or videos). Any engine missing: 503 {"no_backend": true}.
Pages call engines only through web/facades/ (single.js, multi.js; backend.js is the detector's, unused).
Contracts: apps/gui/MODES_API.md (both camera services), services/*/API.md (extras), apps/gui/API.md (detector).
Change a contract, its service and its facade together.
Flow: index (drop a video, choose Static camera or Multi-camera; cards of both services' videos; delete).
Static -> services/gamestate: calibrate.html (rink template + analysis) -> sheets.html (gamesheets) -> player.html.
Multi -> services/llm-video: the analysis starts after the upload, no calibration -> player.html.
A video's pages take ?v=<id>&cam=static|multi (web/cams.js); one top bar and tabs (ui.js videoTabs).
Every page: app.css + ui.js (theme, popovers).
Static camera service: services/gamestate/api (adapter over prototype/workbench.py; keep
services/gamestate/AGENTS.md's evidence rules when touching the pipeline).
Multi-camera service: services/llm-video/api (runs src/ pipeline as a subprocess; ruff/basedpyright gates).
Only one analysis runs at a time across both services, enforced in the GUI (web/facades/modes.js).
Service HTTP layers are stdlib only; heavy imports only inside pipeline stages.
Run: scripts/dev.sh [--fake] (no Docker) or `docker compose up -d --build`; http://localhost:8000/.
Tests: `python3 -m pytest -q api/tests` in each service; apps/gui/tests/e2e.cjs (Playwright, against scripts/dev.sh --fake).
Onboarding: docs/ONBOARDING.md.
