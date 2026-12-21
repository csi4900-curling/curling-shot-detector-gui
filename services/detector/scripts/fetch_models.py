#!/usr/bin/env python3
"""Put the files the pipeline loads into models/ (gitignored).

  python scripts/fetch_models.py [--stones PATH] [--openvino]
  (Docker: docker compose run --rm api python scripts/fetch_models.py ...)

* models/stones_v4.pt        the YOLO stone detector (Ultralytics, AGPL-3.0). Not downloadable:
                             copied from --stones, or from ../curling-stone-detector/weights/.
* models/camera-foreground/yolov8n-seg.pt
                             Ultralytics' COCO person segmenter; the pipeline checks its sha256
                             (prototype/config/learned-directional-two-view-explicit-calibration.json).
* models/openclip/           OpenCLIP ViT-B-32 laion2b_s34b_b79k (stone colours; the colour stage
                             runs offline, so the weights must be here first).
* models/ocr/                RapidOCR's default models (scoreboard reading).
* models/stones_v4_openvino_model/   (--openvino) the stone detector exported to OpenVINO by
                             Ultralytics, for the detector's openvino_gpu backend (Intel GPU,
                             docker-compose.gpu.yml): static 1 x 3 x imgsz x imgsz input at the
                             checkpoint's own imgsz, FP32 weights (the GPU runs them in FP16).
                             stones_v4.json in it records the sha256 of the .pt it was made from.

Apart from that export, nothing here changes a model: files are copied or downloaded and checked.
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
# sha256 of the stones_v4.pt that curling-motion-trail-detector-api's stones_v4.onnx was exported
# from (its data/models/stones_v4.onnx.json). Another file is accepted with --stones-sha256.
STONES_SHA256 = "58c310cf8a488caeaca88b14365216af192b80e5ec469ccfb26bdec151854dfa"
SEG_URLS = [f"https://github.com/ultralytics/assets/releases/download/{tag}/yolov8n-seg.pt"
            for tag in ("v8.3.0", "v8.2.0", "v8.1.0", "v0.0.0")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stones(src, expected):
    dst = MODELS / "stones_v4.pt"
    if dst.exists() and (expected == "any" or sha256(dst) == expected):
        return print(f"ok      {dst.relative_to(ROOT)}")
    candidates = [Path(src)] if src else [ROOT.parent / "curling-stone-detector" / "weights" / "stones_v4.pt"]
    for c in candidates:
        if c.is_file():
            got = sha256(c)
            if expected != "any" and got != expected:
                sys.exit(f"{c}: sha256 {got}, expected {expected} (pass --stones-sha256 any to accept it)")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(c, dst)
            return print(f"copied  {c} -> {dst.relative_to(ROOT)}")
    sys.exit("stones_v4.pt not found: copy it to models/stones_v4.pt or pass --stones PATH "
             "(it is in the curling-stone-detector repository, weights/stones_v4.pt)")


def segmenter():
    match = json.loads((ROOT / "prototype/config/learned-directional-two-view-explicit-calibration.json").read_text())
    dst = (ROOT / "prototype/config" / match["camera_foreground_checkpoint"]).resolve()
    expected = match["camera_foreground_sha256"]
    if dst.exists() and sha256(dst) == expected:
        return print(f"ok      {dst.relative_to(ROOT)}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    for url in SEG_URLS:
        try:
            urllib.request.urlretrieve(url, tmp)
        except OSError:
            continue
        if sha256(tmp) == expected:
            tmp.replace(dst)
            return print(f"fetched {url} -> {dst.relative_to(ROOT)}")
    tmp.unlink(missing_ok=True)
    sys.exit(f"no download of yolov8n-seg.pt matched the sha256 the pipeline expects ({expected}); "
             f"copy the file the pipeline was developed with to {dst.relative_to(ROOT)}")


def openclip():
    import open_clip
    cfg = json.loads((ROOT / "prototype/config/stone-colour.example.json").read_text())
    cache = MODELS / "openclip"
    path = open_clip.download_pretrained(open_clip.get_pretrained_cfg(cfg["model"], cfg["pretrained"]),
                                         cache_dir=str(cache))
    print(f"ok      OpenCLIP {cfg['model']} {cfg['pretrained']}: {path}")


def ocr():
    from rapidocr import RapidOCR
    folder = MODELS / "ocr"
    folder.mkdir(parents=True, exist_ok=True)
    if not any(folder.rglob("*.onnx")):
        # rapidocr ships its default models inside the package; use those exact files
        import rapidocr
        for p in (Path(rapidocr.__file__).parent / "models").glob("*.onnx"):
            shutil.copyfile(p, folder / p.name)
    engine = RapidOCR(params={"Global.model_root_dir": str(folder)})
    import numpy as np
    engine(np.full((64, 256, 3), 255, np.uint8))     # loads every model from the folder
    found = sorted(p.relative_to(ROOT).as_posix() for p in folder.rglob("*.onnx"))
    if not found:
        sys.exit(f"RapidOCR put no .onnx models in {folder.relative_to(ROOT)}")
    print("ok      RapidOCR models: " + ", ".join(found))


def openvino_export():
    src = MODELS / "stones_v4.pt"
    dst = MODELS / "stones_v4_openvino_model"
    stamp = dst / "stones_v4.json"
    want = sha256(src)
    if stamp.exists() and json.loads(stamp.read_text()).get("source_sha256") == want and list(dst.glob("*.xml")):
        return print(f"ok      {dst.relative_to(ROOT)}")
    import openvino
    from ultralytics import YOLO
    model = YOLO(str(src))
    imgsz = model.ckpt.get("train_args", {}).get("imgsz")
    if not imgsz:
        sys.exit("stones_v4.pt does not record its training image size (train_args.imgsz)")
    out = Path(model.export(format="openvino", imgsz=imgsz, dynamic=False, half=False))
    if out.resolve() != dst.resolve():
        shutil.rmtree(dst, ignore_errors=True)
        shutil.move(str(out), dst)
    stamp.write_text(json.dumps({"source": "stones_v4.pt", "source_sha256": want, "imgsz": imgsz,
                                 "openvino": openvino.__version__}, indent=2) + "\n")
    print(f"made    {dst.relative_to(ROOT)} (OpenVINO {openvino.__version__}, imgsz {imgsz})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stones", help="path to stones_v4.pt")
    ap.add_argument("--stones-sha256", default=STONES_SHA256, help="expected sha256, or 'any'")
    ap.add_argument("--skip", action="append", default=[], choices=["stones", "segmenter", "openclip", "ocr"])
    ap.add_argument("--openvino", action="store_true",
                    help="also export the stone detector to OpenVINO, for the Intel GPU (docker-compose.gpu.yml)")
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    if "stones" not in a.skip:
        stones(a.stones, a.stones_sha256)
    if "segmenter" not in a.skip:
        segmenter()
    if "openclip" not in a.skip:
        openclip()
    if "ocr" not in a.skip:
        ocr()
    if a.openvino:
        openvino_export()


if __name__ == "__main__":
    main()
