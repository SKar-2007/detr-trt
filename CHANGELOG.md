# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

* **COCO mAP was scored against images the run never executed (10x
  undercount; vacuous stage-6 gate).** `run_coco_eval` let `COCOeval` default
  to *every* image in the annotation file, so a `max_images=500` run charged
  the 4500 never-run images zero recall. RF-DETR-n measured **AP=0.0497**
  instead of its published 48.4 AP — 50.5 measured on the same subset after
  the fix (AR100=0.059 ≈ recall-on-run-images x 500/5000 coverage), and the
  stage-6 gate passed vacuously because the ONNX
  baseline and the engine were undercounted *identically* (`+0.0001 -> PASS`).
  Measured directly: identical perfect predictions score AP=0.0223 against
  the full file vs 0.2308 restricted to the images run — exactly the coverage
  factor. `run_coco_eval` now takes `img_ids` (defaulting to the ids present
  in `predictions`) and `evaluate_dataset` passes exactly the images it ran.
  Regression tests: `test_run_coco_eval_scores_only_the_images_it_was_given`,
  `test_evaluate_dataset_max_images_subset_scores_only_what_ran`.
* **Stage-6 gate could pass with a near-dead pipeline.** `MIN_BASELINE_AP`
  (20.0) now floors the *baseline*: every model this script runs is
  COCO-trained (RF-DETR-n publishes 48.4 AP on val2017), so a baseline near zero means
  the dataset or pipeline is broken and the drop gate compares two equally
  broken artifacts. The stage also prints the resolved `image_dir` /
  `annotation_file` and the `rfdetr` version — version skew and wrong-root
  fallbacks were previously invisible in the log.
* **Image/annotation frame mismatch now fails loudly.** `evaluate_dataset`
  checks each file's actual size against its annotation record and raises
  with the offending path: a resized mirror or train-images-with-val-annotations
  pairing used to silently score ~0 AP that read like a precision bug.
  (`check_image_frames`, tested by
  `test_evaluate_dataset_rejects_frame_mismatch`.)
* **Stage-4 FP16 gate judged near-threshold non-detections.** Synthetic inputs
  park dozens of queries in [0.05, 0.3); FP16 tie-breaking moved one from
  p=0.067 to p=0.013 (delta 0.054 > `score_atol` 0.02) and swapped its box
  wholesale, failing all four FP16 tables on a T4 while every detection a
  deployment would report matched. FP16 engines are now judged at
  `conf_gate=0.3` (the FP32 control keeps the strict 0.05 — it has no
  precision excuse), and a stage-4 FP16 failure no longer fails the run when
  COCO is attached: stage 6's mAP gate is the authoritative quality check and
  can verify what tensor parity on noise cannot. Without COCO an FP16 tensor
  failure still ends the run red, because then nothing verified FP16 at all.
  Regression test: `test_zone_query_divergence_is_gate_dependent`.
* **`rfdetr` extra bounded to the tested range** (`>=1.13,<1.15`). Kaggle's
  unpinned `pip install` resolved 1.14.x while `uv.lock` had 1.13.2 — a
  version skew that changes nothing visible in the parity tables but sits
  under every benchmark number this repo publishes. The smoke now prints the
  `rfdetr` version it ran with.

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
* **Kaggle T4 crash: `Builder.platform_has_fast_fp16` (AttributeError).**
  Some `tensorrt` wheels (including `tensorrt>=10.4` on Kaggle) no longer
  expose that attribute, so `build_engine` died before producing any engine.
  The capability probe is now feature-detected (`getattr(..., True)`) with a
  regression test built on a fake binding that lacks the attribute.
* **Kaggle T4 crash (second site): TensorRT 11 removed the precision flags.**
  `pip install "tensorrt>=10.4"` resolves to 11.x today, and TensorRT 11
  supports *only strongly-typed networks* — `BuilderFlag.FP16`,
  `OBEY_PRECISION_CONSTRAINTS`, `ILayer.precision` and `platform_has_fast_fp16`
  are gone (NVIDIA 10.x → 11.x migration guide). `build_engine` now
  feature-detects both worlds: 10.x gets the FP16 + LayerNorm-pinning path,
  11.x creates a strongly-typed network, builds a valid FP32 engine and
  prints how to get FP16 back instead of raising `AttributeError`. The
  `tensorrt` extra is pinned `>=10.4,<11` (the builder-flag path this project
  targets), and `pin_normalization_layers` tolerates bindings without
  `ILayer.precision`.
* **Parity reference ran on a different device than the candidate.**
  On Kaggle the RF-DETR reference stayed on CUDA while ONNX Runtime ran
  CPU-only, and cross-device noise (measured 4.4e-3 confident max on a T4
  vs 9.1e-5 same-device) failed batch-4 parity at `atol=1e-3`. Adapters now
  accept `run_pytorch(..., device=...)`, `verify` pins the reference to the
  candidate's execution provider (`cpu` for ONNX Runtime), and
  `kaggle_smoke` stage 2 runs CPU-vs-CPU.
* **Parity tolerance is now relative as well as absolute.**
  `compare_outputs` judges each entry with `atol + rtol*|reference|`
  (numpy `allclose` semantics, `--rtol` default 3e-3): fp32 cross-kernel
  noise scales with magnitude (~4e-4 relative, measured eager-vs-ORT on
  RF-DETR logits — a 1.8e-3 diff on a -4.4 logit with zero argmax flips),
  so a fixed absolute atol alone failed large logits at identical relative
  divergence while under-testing small ones. Synthetic parity inputs are
  also generated in the model's own normalized input range
  (`synthetic_batch`) instead of raw Gaussian noise.
* **Score outputs are judged behaviourally, not by raw-logit atol.**
  A fixed absolute tolerance on logits got the mAP question exactly
  backwards: the second Kaggle T4 run failed stage 2 batch 4 because a
  *saturated* loser-class logit (~−81) drifted 8.2e-2 (relative ~1e-3,
  cosine 0.999999) — sigmoid is 0.0 on both sides, so no detection
  changes. Score outputs now pass when max `|Δsigmoid(score)| <= 0.02`
  (only pairs of detections whose scores differ by less can swap rank in
  COCOeval) plus cosine ≥ 0.999 on confident queries; the same 8.2e-2 on
  a live mid-range logit still fails. `ParityReport` gained `score_delta`,
  `argmax_flips` (reported, not gated — mAP is the class-level authority)
  and `worst_ref`/`worst_cand` so a red row explains itself.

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
  four engines (FP32 control, naive FP16 ablation, LayerNorm-pinned and
  transformer-pinned FP16 candidates) → gated per-engine parity → batch
  1/4/8 latency for every engine → COCO mAP comparing the ONNX FP32
  baseline with the shipped engine (AP-drop gate) on a free T4.
* **Precision pinning scopes** (`detr-trt build --pin-scope`): `none`,
  `layernorm` (classic FP16 LayerNorm collapse fix), `transformer`
  (everything outside `/backbone/` plus all normalizations — the DETR
  decoder, deformable-attention `GridSample`, two-stage `TopK` and the
  box/class heads run FP32 while the backbone keeps FP16), and `all`.
  Motivated by the second T4 run, where LayerNorm-only pinning measured
  as not preserving box outputs (pinned cosine 0.87–0.98 vs naive
  0.91–0.99 — i.e. barely different).
* **FP32 control engine in the smoke gate.** Stage 4 now must pass an
  FP32 engine at FP32 tolerance — proving builder + runner numerics on
  that GPU independently of any precision question — *and* at least one
  pinned FP16 config, before the run can be green. Naive FP16 divergence
  stays informational (the ablation pinning exists to explain).
* **Shared parity renderer** (`eval/report.py`): `detr-trt verify` and
  `kaggle_smoke.py` print the same table, now including `score delta`,
  `class flips`, and the worst judged entry for failures.
* **CI**: CPU-only GitHub Actions job (ruff + pytest) that passes without
  torch, TensorRT, or a GPU.
* Tests: 77 unit tests covering parity, adapters, decoding, COCO evaluation,
  CLI error paths, ONNX runtime, and the demo server.

## [0.1.0] — 2026-12-19

### Added

* Initial scaffold: `pyproject.toml` with optional extras
  (`rfdetr`, `dfine`, `onnx`, `tensorrt`, `eval`, `server`, `dev`),
  `BaseDetectorAdapter`, RF-DETR adapter, parity checker, CI workflow.
