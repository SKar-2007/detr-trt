# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# Multi-stage demo image: FastAPI + Swagger UI on CPU (ONNX Runtime).
#
#   docker build -f docker/Dockerfile -t detr-trt-demo .
#   docker run --rm -p 8000:8000 -v $PWD/artifacts:/app/artifacts detr-trt-demo
#   open http://127.0.0.1:8000/docs
#
# For a GPU/TensorRT build, change the base images to an NVIDIA TensorRT
# container (e.g. nvcr.io/nvidia/tensorrt:24.08-py3), install CUDA-enabled
# torch, and pass DETR_TRT_ENGINE=/app/artifacts/<model>.engine instead.
# ---------------------------------------------------------------------------

FROM python:3.11-slim AS builder

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[onnx,server]"

# ---------------------------------------------------------------- runtime
FROM python:3.11-slim AS runtime

RUN useradd --create-home --shell /usr/sbin/nologin app
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    # Override at run time: -e DETR_TRT_ONNX=/app/artifacts/model.onnx
    DETR_TRT_MODEL=rfdetr-n

WORKDIR /app
COPY fixtures ./fixtures

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# --factory: create_app() is a factory function, not a module-level app object.
CMD ["uvicorn", "detr_trt.server:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
