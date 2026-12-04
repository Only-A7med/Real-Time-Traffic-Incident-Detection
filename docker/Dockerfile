# CPU image of the incident detection service. Inference runs on the CPU (OpenVINO or
# ONNX Runtime), so the image carries PyTorch's CPU wheels only.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TID_DATA_ROOT=/data \
    TID_SERVICE_HOST=0.0.0.0 \
    TID_SERVICE_PORT=8000

# Debian's stable packages only receive security fixes, so they are left unpinned.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

COPY configs ./configs
COPY dashboard ./dashboard

# The service finds its configuration, scenes and dashboard relative to the working
# directory's repository layout; data, models and clips live on the mounted volume.
ENV TID_APP_CONFIG=/app/configs/app.yaml
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD curl -fs http://localhost:8000/health || exit 1
CMD ["python", "-m", "incident_detection.service"]
