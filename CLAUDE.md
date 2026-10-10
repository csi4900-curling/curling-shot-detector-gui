# Wheelchair curling shot detector (prototype)
Two parts, to become two repositories; each has its own CLAUDE.md, README, Dockerfile and compose file:
- frontend/: the GUI (web/), the facade web/facades/backend.js (the only code that calls the backend),
  the nginx gateway (gateway/). Run: `docker compose up -d --build` in frontend/, then http://localhost:8000/
- backend/: the HTTP API (api/server.py) and the detection engine (csd/, scripts/, tools/).
  Run: `docker compose up -d --build` in backend/ (start it first: it creates the Docker network "csd").
They talk only over HTTP, as described in frontend/API.md: nothing in one folder may read, import or
reference files of the other. Change API.md, the facade and api/server.py together.
