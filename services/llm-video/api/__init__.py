"""Web service for the GUI's multi-camera videos (see ../SERVICE.md).

The HTTP layer runs on the standard library alone; the pipeline's heavy
modules (OpenCV, YOLO, scenedetect, requests, pydantic) are only loaded by
``pipeline_runner.py``, which the service starts as a subprocess with the
pipeline's own interpreter.
"""

VERSION = "0.1.0"
