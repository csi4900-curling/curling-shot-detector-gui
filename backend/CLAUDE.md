# Wheelchair curling shot detector: backend (HTTP API + detection engine)
Videos: Google Drive folder https://drive.google.com/drive/folders/1irXewr7pjKqxPxTnEUixtgNO7SzVvlc1?usp=sharing
Fetch with: /opt/venv/bin/gdown --folder <that URL> -O data/videos/
Fixed-camera training footage, 6 videos, no labels. CPU-only VM.
Rules: no sweeping; stone in play once it crosses the hog line at the delivering end;
games: 8 ends, 2 stones per player per end, 16 per end, teams alternate.
Never commit videos (data/ is gitignored). Commit code and outputs often.
API: api/server.py (`docker compose up -d`, port 8001); the GUI is the frontend's, and the frontend's
API.md is the contract. Engine: csd/, scripts/ (pipeline.sh), tools/.
Tests: `python -m unittest discover -s tests`; the frontend's tests/e2e.cjs runs detection through the GUI.
