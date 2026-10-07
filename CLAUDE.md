# Wheelchair curling shot detector (prototype)
Videos: Google Drive folder https://drive.google.com/drive/folders/1irXewr7pjKqxPxTnEUixtgNO7SzVvlc1?usp=sharing
Fetch with: /opt/venv/bin/gdown --folder <that URL> -O data/videos/
Fixed-camera training footage, 6 videos, no labels. CPU-only VM.
Rules: no sweeping; stone in play once it crosses the hog line at the delivering end;
games: 8 ends, 2 stones per player per end, 16 per end, teams alternate.
Never commit videos (data/ is gitignored). Commit code and outputs often.
App (drop a video -> calibrate -> run -> shot player): `docker compose up web`, then http://localhost:8000/
(scripts/app.py + app/). Tests: `python -m unittest discover -s tests`; browser e2e: tests/e2e_app.cjs.
