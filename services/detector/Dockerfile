# Curling CV detector, backend: the HTTP API (api/) in front of the left/right pipeline (prototype/).
# CPU only: Python 3.13, PyTorch (CPU), Ultralytics, OpenCLIP, RapidOCR, OpenCV, ffmpeg.
#
#   docker compose up -d --build                         the API on port 8001, for the GUI
#   docker compose run --rm api python scripts/fetch_models.py    put the model files in models/
#
# The compose file mounts this folder at /app, so data/, calib/, runs/, shots/ and models/ are in the
# working copy.
FROM python:3.13-slim-trixie

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Intel GPU compute runtime (OpenCL, Level Zero), for the detector's openvino_gpu backend. 24.35.30872.22 is
# Intel's last release that still runs Gen8-Gen11 GPUs (the *-legacy1 packages: Skylake to Ice Lake, such as
# Iris Plus); the regular packages of the same release run Tiger Lake and newer. Both are installed. Under
# Docker Desktop on Windows the GPU reaches the container through WSL2 (docker-compose.gpu.yml); unused
# otherwise. Checksums are Intel's (ww35.sum, published with the release).
ARG NEO=24.35.30872.22 IGC=1.0.17537.20 GMM=22.5.0 L0=1.3.30872.22
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates wget ocl-icd-libopencl1 \
 && mkdir /tmp/neo && cd /tmp/neo \
 && wget -q https://github.com/intel/intel-graphics-compiler/releases/download/igc-$IGC/intel-igc-core_${IGC}_amd64.deb \
           https://github.com/intel/intel-graphics-compiler/releases/download/igc-$IGC/intel-igc-opencl_${IGC}_amd64.deb \
           https://github.com/intel/compute-runtime/releases/download/$NEO/intel-level-zero-gpu_${L0}_amd64.deb \
           https://github.com/intel/compute-runtime/releases/download/$NEO/intel-level-zero-gpu-legacy1_${L0}_amd64.deb \
           https://github.com/intel/compute-runtime/releases/download/$NEO/intel-opencl-icd_${NEO}_amd64.deb \
           https://github.com/intel/compute-runtime/releases/download/$NEO/intel-opencl-icd-legacy1_${NEO}_amd64.deb \
           https://github.com/intel/compute-runtime/releases/download/$NEO/libigdgmm12_${GMM}_amd64.deb \
           https://github.com/intel/compute-runtime/releases/download/$NEO/ww35.sum \
 && ls *.deb | grep -F -f - ww35.sum > sums && test "$(wc -l < sums)" -eq 7 && sha256sum -c sums \
 && apt-get install -y --no-install-recommends ./*.deb \
 && cd / && rm -rf /tmp/neo && apt-get purge -y wget && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --root-user-action=ignore \
      torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --root-user-action=ignore -r /tmp/requirements.txt \
 # ultralytics pulls in the GUI build of OpenCV; keep only the pinned headless one
 && pip uninstall -y --root-user-action=ignore opencv-python opencv-contrib-python || true \
 && pip install --no-cache-dir --root-user-action=ignore --no-deps --force-reinstall opencv-python-headless==5.0.0.93

# HOME=/tmp: writable whatever uid compose runs as (Ultralytics and Hugging Face keep settings there).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CSD_BIND=0.0.0.0 \
    HOME=/tmp

WORKDIR /app
COPY --chown=1000:1000 . .
RUN mkdir -p data models && chown 1000:1000 . data models
USER 1000:1000

EXPOSE 8001
CMD ["python", "api/server.py"]
