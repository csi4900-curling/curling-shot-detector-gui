# Curling CV detector: backend (HTTP API) for curling-shot-detector-gui
API: api/server.py (`docker compose up -d`, port 8001); the GUI's API.md is the contract.
Engine: prototype/ is gamestate-explorations' left/right pipeline (commit a7e81ed), copied unchanged:
do not edit prototype/*.py or prototype/config/ (model, thresholds, configs); change only api/, scripts/, docs.
api/gui_calibration.py turns GUI houses into the pipeline's own template-camera records; api/runner.py runs
the five stages exactly as the removed workbench did (Workbench.prepare/execute); api/results.py converts outputs.
Models: models/ via scripts/fetch_models.py (stones_v4.pt is AGPL, copied from ../curling-stone-detector).
Never commit models/, data/, calib/, runs/, shots/ or videos.
Tests: `python -m pytest -q tests prototype/tests` (in the image: docker compose run --rm api ...).
