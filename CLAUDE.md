# Curling shot detector (mono-repo)
apps/gui/: static pages (web/, no build step, no libraries) served by nginx (gateway/). The gateway
forwards /api/single/ to services/gamestate (CSD_SINGLE_URL, :8102), /api/multi/ to services/llm-video
(CSD_MULTI_URL, :8103), both with the prefix stripped, and /api/ to the fixed-camera detector
(CSD_BACKEND_URL, csd-backend:8001: services/detector, its own CLAUDE.md; never commit its data/, calib/,
runs/, shots/, models/ or videos). Any engine missing: 503 {"no_backend": true}.
Pages call engines only through web/facades/ (backend.js, single.js, multi.js).
Contracts: apps/gui/API.md (detector), apps/gui/MODES_API.md (camera modes), services/*/API.md (extras).
Change a contract, its service and its facade together.
Fixed camera pages: index (video cards, no mode switch), calibrate, player, label as one video's tabs
(apps/gui/README.md; labels stay in localStorage). Every page: app.css + ui.js (theme, popovers), same top bar.
Single camera: web/single.html + services/gamestate/api (adapter over prototype/workbench.py; keep
services/gamestate/AGENTS.md's evidence rules when touching the pipeline).
Multi camera: web/multi.html + services/llm-video/api (runs src/ pipeline as a subprocess; ruff/basedpyright gates).
Only one camera mode analyses at a time, enforced in the GUI (web/facades/modes.js), not the services.
Service HTTP layers are stdlib only; heavy imports only inside pipeline stages.
Run: scripts/dev.sh [--fake] (no Docker) or `docker compose up -d --build`; http://localhost:8000/.
Tests: `python3 -m pytest -q api/tests` in each service; apps/gui/tests/e2e.cjs (Playwright, detector pages).
Onboarding: docs/ONBOARDING.md.
