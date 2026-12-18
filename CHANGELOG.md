# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

* **TensorRT builder** (`detr-trt build`): dynamic-batch optimization profiles
  (`min/opt/max`), FP16 with optional FP32 pinning of normalization layers under
  `OBEY_PRECISION_CONSTRAINTS` — the fix for FP16 LayerNorm collapse in DETR
  transformers. TensorRT 10.x tensor-name API only
  (`set_input_shape` / `set_tensor_address` / `execute_async_v3`).
* **TensorRT runner** (`detr-trt bench`): CUDA-event latency reporting
  (mean / median / p95 / p99 / FPS) with output-buffer caching.
* **Plugin contract**: `BaseDetectorAdapter` with `spec`, `export_onnx`,
  `run_pytorch`, `postprocess`; RF-DETR (Nano/Small/Medium/Large) and D-FINE
  adapters registered behind a lazy registry.
* **Numerical parity** (`detr-trt verify`): max abs diff + cosine similarity
  between eager PyTorch and any candidate backend (ONNX Runtime / TensorRT) at
  multiple batch sizes.
* **Single-artifact COCO mAP** (`detr-trt map`): pycocotools evaluation run
  against the exact `.engine` / `.onnx` being benchmarked, with correct
  contiguous-index → COCO category-id mapping.
* **ONNX export** (`detr-trt export`): dynamic batch axis by default, with
  input/shape inference from the graph (`inspect_onnx_input`).
* **FastAPI demo** (`detr-trt serve`): `/health`, `/ready`, `/predict`
  (JSON boxes or annotated PNG), injectable backend for tests.
* **Docker**: multi-stage CPU demo image with healthcheck
  (`docker/Dockerfile`).
* **Kaggle smoke script** (`scripts/kaggle_smoke.py`): export → parity →
  naive vs. LayerNorm-pinned FP16 engines → per-engine parity → batch 1/4/8
  latency → optional COCO mAP on a free T4.
* **CI**: CPU-only GitHub Actions job (ruff + pytest) that passes without
  torch, TensorRT, or a GPU.
* Tests: 56 unit tests covering parity, adapters, decoding, COCO evaluation,
  CLI error paths, ONNX runtime, and the demo server.

## [0.1.0] — 2026-12-19

### Added

* Initial scaffold: `pyproject.toml` with optional extras
  (`rfdetr`, `dfine`, `onnx`, `tensorrt`, `eval`, `server`, `dev`),
  `BaseDetectorAdapter`, RF-DETR adapter, parity checker, CI workflow.
