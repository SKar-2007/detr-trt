# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

* **Label-space double mapping (silent mAP corruption).** RF-DETR's COCO head
  has 91 logit slots whose argmax is already the sparse COCO category id
  (verified against `rfdetr`'s own predict: slot 17 = cat, slot 75 = remote),
  but the evaluator remapped it through the contiguous COCO-80 table — cat(17)
  scored as sheep(19), and slots >= 80 crashed. Adapters now declare their own
  label space (`coco_category_ids()` returns the identity over 0..90 for
  RF-DETR), the evaluator uses that declaration instead of re-deriving it from
  names, and the demo server renders sparse labels with the right names and
  category ids. Regression tests: `test_sparse_labels_map_to_same_category_id`,
  `test_rfdetr_label_space_is_sparse_coco_ids`,
  `test_predict_sparse_labels_render_correct_name_and_category_id`.
* **`COCO80_LABELS[68]` typo** — `microphone` is not a COCO category; it is
  `microwave` (cross-checked against Roboflow's `COCO_CLASS_NAMES`).
* **D-FINE adapter pointed at non-existent HF repos.** `PekingU/DFINE-Object-Detection-*`
  returns 401/404; the native-transformers checkpoints live at
  `ustc-community/dfine-{nano,small,medium,large}-coco` (`architectures:
  ["DFineForObjectDetection"]`, 80 contiguous labels in standard COCO order —
  verified against their `config.json`). Export also now pins `dynamo=False`
  (Torch >= 2.6 defaults to the onnxscript exporter) and reads `pred_boxes`
  instead of the non-existent `output.boxes`.
* **Parity check now judges confident detections.** DETR decoders contain
  discrete selections over near-tied scores; ONNX Runtime and PyTorch break
  such ties differently, so junk queries (score < 0.05) can swap boxes
  entirely while every confident detection matches to ~1e-5 — previously this
  failed `detr-trt verify` wholesale. `compare_outputs` now gates both atol
  and cosine on queries whose score reaches `--conf-gate` (default 0.05, the
  conventional detection threshold) in either run; raw metrics are still
  reported, and divergence on confident queries still fails hard.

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
