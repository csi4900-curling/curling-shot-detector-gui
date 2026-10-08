# Wheelchair curling shot detector: frontend (GUI)
Static pages in web/ (no build step, no libraries) served by nginx (gateway/), which forwards /api/
to the backend (CSD_BACKEND_URL; default csd-backend:8001 on the Docker network "csd").
Pages call the backend only through web/facades/backend.js; API.md is the contract with the backend.
Run: `docker compose up -d --build` (backend first), then http://localhost:8000/.
Tests: tests/e2e.cjs (Playwright) against a running frontend and backend.
