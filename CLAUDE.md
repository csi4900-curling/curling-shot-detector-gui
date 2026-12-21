# Wheelchair curling shot detector: frontend (GUI)
Static pages in web/ (no build step, no libraries) served by nginx (gateway/), which forwards /api/
to the backend (CSD_BACKEND_URL; default csd-backend:8001 on the Docker network "csd").
Pages call the backend only through web/facades/backend.js; API.md is the contract with the backend.
Shots: web/sheets.html (gamesheets, one drawing per shot; where Shots/View shots/finished runs lead) opens
web/player.html at the clicked shot (?t=).
Multi-camera videos (web/multicam.js; the camera type is asked on upload and kept in localStorage, never
on the backend) skip calibration and open web/player.html with preloaded shots (PRELOADED_SHOTS, else 128
placeholders) and no house. The demo game's throw times (China v Canada) are there, under
"China_Canada" and "*".
Without a backend (gateway answers /api/ with 503 {"no_backend": true}) the pages say so; nothing works
without it.
Run: `docker compose up -d --build` (the backend before or after), then http://localhost:8000/.
Tests: tests/e2e.cjs (Playwright) against a running frontend and backend.
