# Wheelchair curling shot detector: frontend (GUI)
Static pages in web/ (no build step, no libraries) served by nginx (gateway/), which forwards /api/
to the backend (CSD_BACKEND_URL; default csd-backend:8001 on the Docker network "csd").
Pages call the backend only through web/facades/backend.js; API.md is the contract with the backend.
web/label.html (labelling) keeps its labels in the browser (localStorage) and exports CSV; the backend
never sees them. It suggests detected shots only when /api/videos gives the video a shot count.
Without a backend (gateway answers /api/ with 503 {"no_backend": true}) the pages say so and labelling
plays a video from this computer (label.html?local); detection needs the backend.
Run: `docker compose up -d --build` (the backend before or after, or not at all), then http://localhost:8000/.
Tests: tests/e2e.cjs (Playwright) against a running frontend and backend.
