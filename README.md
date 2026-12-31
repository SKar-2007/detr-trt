# detr-trt

[![CI](https://github.com/SKar-2007/detr-trt/actions/workflows/ci.yml/badge.svg)](https://github.com/SKar-2007/detr-trt/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

**Export → FP16-safe TensorRT → single-artifact mAP for Apache-2.0 DETR detectors** (RF-DETR, D-FINE).

Deploying a transformer detector to TensorRT usually fails in exactly three ways.
`detr-trt` is a small CLI that fixes all three in one command:

1. **Dynamic batch engines.** `rfdetr`'s ONNX export supports `dynamic_batch=True`,
   but its TensorRT path has no `min/opt/max` optimization profile, so engines end up
   locked to batch 1. `detr-trt build` always creates a real dynamic-batch profile.
2. **FP16 LayerNorm collapse.** Naive `BuilderFlag.FP16` on a DETR backbone/transformer
   frequently blows up numerically in `LayerNorm`. The builder detects normalization
   layers, pins them to FP32, and sets `OBEY_PRECISION_CONSTRAINTS` so TensorRT cannot
   silently undo it — the rest of the graph stays fast FP16.
3. **Mismatched benchmark numbers.** Reporting PyTorch FP32 mAP next to a TensorRT FP16
   latency makes a table meaningless. `detr-trt map` and `detr-trt bench` run on the
   **exact same `.engine` file** you ship.

---

![One-to-many vs one-to-one assignment](assets/paradigm_comparison.svg)

RF-DETR and D-FINE decode a **fixed set of queries** instead of a dense
proposal list: training matches each ground-truth object to exactly one
query, so inference emits one box per object and needs no NMS step. That is
why `postprocess()` hands back raw query outputs and `detr-trt verify`
compares them query-by-query rather than post-dedup detections.

---

## Install

```bash
git clone https://github.com/SKar-2007/detr-trt.git
cd detr-trt
uv venv --python 3.11 && source .venv/bin/activate

# CPU-only contributor setup (lint + all unit tests, no GPU needed):
uv pip install -e ".[dev,onnx,eval,server]"

# Full GPU setup (Kaggle / workstation with an NVIDIA GPU):
uv pip install -e ".[rfdetr,tensorrt,onnx,eval]"
```

Optional extras keep a MacBook productive: everything in `src/` imports without
torch, TensorRT, or pycocotools until you actually call into it.

| extra | provides |
| --- | --- |
| `rfdetr` | RF-DETR Nano/Small/Medium/Large (Apache-2.0) |
| `dfine` | D-FINE via Hugging Face `transformers` |
| `onnx` | ONNX export + ONNX Runtime reference backend |
| `tensorrt` | TensorRT 10.x (`>=10.4,<11`) engine build + CUDA-event benchmarking |
| `eval` | `pycocotools` single-artifact mAP |
| `server` | FastAPI demo service |
| `dev` | `pytest`, `ruff` |

## Quickstart

```bash
# 1. Export a dynamic-batch ONNX model
detr-trt export --model rfdetr-n --out artifacts/ --dynamic-batch

# 2. Compile it: FP16 with LayerNorm pinned to FP32, batch profile 1/4/8
detr-trt build --onnx artifacts/inference_model.onnx \
               --out artifacts/rfdetr_n_fp16.engine \
               --fp16 --pin-layernorm --min-batch 1 --opt-batch 4 --max-batch 8
#    (or --pin-scope transformer: DETR decoder + heads FP32, backbone FP16;
#     other scopes: none | layernorm | all)

# 3. Verify the engine against eager PyTorch (confident-query max abs diff + cosine)
detr-trt verify --model rfdetr-n --engine artifacts/rfdetr_n_fp16.engine --batches 1,4

# 4. Benchmark it (CUDA events: p50 / p95 / p99 / FPS)
detr-trt bench --engine artifacts/rfdetr_n_fp16.engine --batches 1,4,8 --runs 100

# 5. Score COCO mAP on that same .engine file
detr-trt map --model rfdetr-n --engine artifacts/rfdetr_n_fp16.engine --coco coco/
```

Other commands: `detr-trt models` (list supported ids), `detr-trt serve` (Swagger UI demo).

## Verify on a free GPU (Kaggle T4)

The T4 is the GPU used in the official RF-DETR benchmarks, and Kaggle gives you
2×T4 for ~30 h/week at $0. Open a notebook with **GPU T4 x2 + Internet on** and run:

```bash
!git clone https://github.com/SKar-2007/detr-trt.git
%cd detr-trt
!pip install -q -e ".[rfdetr,tensorrt,onnx,eval]"
!python scripts/kaggle_smoke.py
```

That script runs the whole chain: ONNX export → PyTorch/ONNX parity → four
TensorRT engines (an **FP32 control** that proves the builder/runner on that
GPU, a naive FP16 ablation, and two pinned FP16 candidates: LayerNorm-only vs
transformer+heads FP32) → gated parity per engine (the FP32 control and at
least one pinned config must match ONNX; naive FP16 divergence is reported,
never gated) → latency table at batch 1/4/8 for every engine → optional COCO
mAP comparing the ONNX FP32 baseline against the shipped engine on the same
images (the baseline must clear 20 AP — a near-zero baseline means the dataset
or pipeline is broken, not that the model is weak — and the engine may drop at
most 1.0 AP against it; images and annotations are cross-checked before
anything is scored). It also prints a `trtexec` command so you can
cross-check the Python timings.

## Benchmark table

Measured **2026-12-31** with `scripts/kaggle_smoke.py` (stage 5) on a Kaggle
**NVIDIA Tesla T4**, RF-DETR-nano at 384×384: one ONNX export compiled into four
TensorRT 10.x engines (dynamic batch profile min/opt/max = 1/4/8), CUDA-event
timing, warmup 30 / 100 timed runs per cell. `FPS` is per-image throughput at
median latency. Driver/CUDA versions were not captured in that log; every filled
cell is a direct measurement, and each row states the precision mode that
produced it.

`COCO AP` / `AP50` are still `—`: that run had no COCO dataset attached, so
stage 6 was skipped. mAP must come from the *same* `.engine` file as the
latency (see CONTRIBUTING), so those cells fill in from a COCO-attached run —
never borrowed from a different artifact.

| model | backend | batch | p50 ms | p95 ms | p99 ms | FPS | COCO AP | AP50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rfdetr-n | PyTorch FP32 | 1 | — | — | — | — | — | — |
| rfdetr-n | ONNX Runtime CUDA | 1 | — | — | — | — | — | — |
| rfdetr-n | TensorRT FP32 (control) | 1 | 12.442 | 12.538 | 12.564 | 80.4 | — | — |
| rfdetr-n | TensorRT FP32 (control) | 4 | 41.588 | 42.464 | 42.517 | 96.2 | — | — |
| rfdetr-n | TensorRT FP32 (control) | 8 | 85.262 | 86.056 | 86.143 | 93.8 | — | — |
| rfdetr-n | TensorRT FP16 (naive, no pinning) | 1 | 3.685 | 3.738 | 3.764 | 271.4 | — | — |
| rfdetr-n | TensorRT FP16 (naive, no pinning) | 4 | 9.762 | 9.892 | 9.998 | 409.8 | — | — |
| rfdetr-n | TensorRT FP16 (naive, no pinning) | 8 | 19.886 | 20.058 | 20.224 | 402.3 | — | — |
| rfdetr-n | TensorRT FP16 (LayerNorm pinned) | 1 | 3.342 | 3.434 | 3.445 | 299.2 | — | — |
| rfdetr-n | TensorRT FP16 (LayerNorm pinned) | 4 | 9.805 | 10.008 | 10.031 | 408.0 | — | — |
| rfdetr-n | TensorRT FP16 (LayerNorm pinned) | 8 | 19.609 | 19.862 | 19.871 | 408.0 | — | — |
| rfdetr-n | TensorRT FP16 (transformer+heads pinned) | 1 | 4.245 | 4.401 | 4.419 | 235.6 | — | — |
| rfdetr-n | TensorRT FP16 (transformer+heads pinned) | 4 | 12.432 | 12.685 | 12.716 | 321.8 | — | — |
| rfdetr-n | TensorRT FP16 (transformer+heads pinned) | 8 | 25.220 | 25.619 | 25.677 | 317.2 | — | — |

What the measured rows show:

* **FP16 is 3.4–4.3× faster than the FP32 control** (batch 1: 12.44 → 3.69 ms;
  batch 8: 85.26 → 19.89 ms). Nearly all of that speedup is already present in
  the naive, unpinned FP16 build — see the next two rows for what pinning costs.
* **LayerNorm pinning costs nothing measurable**: `pinned_layernorm` vs naive
  FP16 is −9.3% / +0.4% / −1.4% at batch 1/4/8 — i.e. equal or faster within
  run-to-run noise at every batch. The accuracy fix is free on this GPU.
* **Pinning transformer + heads in FP32 costs 15–27%** vs naive FP16
  (batch 1: 4.25 vs 3.69 ms) but still runs ~3× faster than FP32 — the price
  of the stricter parity configuration.

PyTorch and ONNX Runtime GPU latency are not measured yet (stage 2 runs both on
CPU, on purpose, for parity only). PyTorch FP32 and ONNX Runtime CUDA rows stay
`—` until someone benchmarks them.

Reproduce with:

```bash
detr-trt bench --engine artifacts/rfdetr_n_fp16.engine --batches 1,4,8
detr-trt map   --model rfdetr-n --engine artifacts/rfdetr_n_fp16.engine --coco coco/
```

## Demo service (60-second test drive)

```bash
detr-trt serve --onnx artifacts/inference_model.onnx   # Swagger UI at /docs
# or fully containerized (CPU / ONNX Runtime):
make docker-demo
```

* `GET /health` — liveness
* `GET /ready` — readiness (loads the model on first call)
* `POST /predict?annotate=false` — upload an image, get `{label, score, bbox_xyxy}` JSON
  plus measured `inference_ms`; `annotate=true` returns a PNG with boxes drawn

## Architecture

```mermaid
flowchart TB
    CLI["<b>detr-trt CLI</b><br/>export · build · verify · bench · map · serve"]

    subgraph adapters["adapters/ — one file per model family"]
        RF["RFDETRAdapter<br/>rfdetr-n/s/m/l"]
        DF["DFineAdapter<br/>dfine-n/s/m/l"]
        BASE["<b>BaseDetectorAdapter</b><br/>spec · export_onnx · run_pytorch · postprocess"]
        RF -.implements.-> BASE
        DF -.implements.-> BASE
    end

    subgraph backends["interchangeable backends"]
        PT["PyTorch<br/>(reference)"]
        ORT["ONNX Runtime"]
        TRT["TensorRT 10<br/>execute_async_v3"]
    end

    subgraph trt["trt/"]
        BLD["builder.py<br/>dynamic profile + FP32 LayerNorm pin"]
        RNR["runner.py<br/>CUDA-event p50/p95/p99"]
        BLD --> RNR
    end

    subgraph evaluation["eval/"]
        PAR["parity.py<br/>max abs diff + cosine"]
        MAP["coco_map.py<br/>single-artifact AP"]
    end

    CLI --> adapters
    adapters --> PT & ORT
    CLI --> BLD
    ORT --> TRT
    PT & ORT & TRT --> PAR
    TRT --> MAP
    TRT --> RNR
```

```
src/detr_trt/
├── adapters/
│   ├── base.py          # BaseDetectorAdapter contract + shared DETR decoding
│   ├── rfdetr.py        # RF-DETR Nano/Small/Medium/Large
│   └── dfine.py         # D-FINE (HF transformers)
├── trt/
│   ├── builder.py       # TensorRT 10.x: dynamic profiles + FP32 LayerNorm pinning
│   └── runner.py        # execute_async_v3 wrapper + CUDA-event timing
├── eval/
│   ├── parity.py        # max abs diff / cosine similarity reports
│   ├── onnx_runner.py   # ONNX Runtime reference backend
│   └── coco_map.py      # single-artifact pycocotools evaluation
├── cli.py               # typer CLI: export / build / verify / bench / map / serve
└── server.py            # FastAPI demo
```

Every model family implements one interface, so adding a detector is a single file:

```python
class MyAdapter(BaseDetectorAdapter):
    def spec(self) -> ModelSpec: ...            # input name, H×W, output names
    def export_onnx(self, out, dynamic_batch): ...
    def run_pytorch(self, batch): ...           # reference outputs
    def postprocess(self, outputs, image_sizes): ...  # -> boxes/scores/labels
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full template.

## TensorRT 10 notes

The builder/runner use only the post-10.x tensor-name API:

| removed (≤ 8.x/9.x) | used here |
| --- | --- |
| `context.set_binding_shape` | `context.set_input_shape` |
| `context.set_binding_address` | `context.set_tensor_address` |
| `engine.execute_async_v2` | `context.execute_async_v3` |

**Why `<11`:** TensorRT 11 supports *only strongly-typed networks* — it removed
`BuilderFlag.FP16`, `OBEY_PRECISION_CONSTRAINTS`, `ILayer.precision`, and
`platform_has_fast_fp16`, moving precision into the model graph (NVIDIA's
10.x → 11.x migration guide, "Precision Control"). The FP16 +
LayerNorm-pinning path here targets the TensorRT 10.x builder flags, so the
extra pins `tensorrt>=10.4,<11`. On 11.x `build_engine` does not crash: it
builds a valid FP32 engine and prints how to get FP16 back (graph-level
FP16 is tracked as its own issue).

## Limitations & next steps

* **INT8 is not implemented** — a static calibration workflow with an AP-drop report
  is the natural next precision tier (tracked as a good-first-issue).
* **Single input tensor** — multi-input graphs (e.g. with auxiliary masks) are rejected
  with a clear error rather than silently mis-run.
* **Benchmark numbers above are placeholders** until someone runs `kaggle_smoke.py`
  and opens a PR with real T4 / RTX 4090 / Jetson Orin rows.
* **D-FINE export is validated on CPU** (`dfine-s`: export + PyTorch/ONNX
  parity at batch 1/4 pass against `ustc-community/dfine-*-coco`); its mAP
  row still needs a real COCO run (tracked in issue #6). TensorRT builds for
  both families need a GPU.
* Parity (`detr-trt verify`) judges *confident* detections: divergence is
  confined to queries below the 0.05 reporting threshold (a known TopK
  tie-break difference between ONNX Runtime and PyTorch) and reported as
  `conf max diff` instead of failing the run — see `eval/parity.py`.
  Score outputs (logits) pass **behaviourally**: max
  `|Δsigmoid(score)| <= 0.02` plus cosine ≥ 0.999 on confident queries, so
  raw logit drift that cannot reorder a single detection (a loser-class
  logit at −81 wobbling by 0.08 — measured eager-vs-ORT) passes while the
  same drift on a live logit fails; `score delta` and `class flips` are
  printed either way. Box outputs pass when
  `diff <= atol + rtol*|reference|` (default `1e-3 + 3e-3*|ref|`): fp32
  cross-kernel noise scales with magnitude (~4e-4 relative, measured
  eager-vs-ORT on RF-DETR logits), so a fixed absolute tolerance alone
  would fail large values at identical relative divergence. Both backends
  also run on the *same device* (ONNX parity is CPU-vs-CPU) — CUDA-eager
  vs CPU-ORT noise measured 4.4e-3 on a T4 where the same-device check
  measured 9.1e-5.
* **Segmentation (RF-DETR-Seg) and edge backends (ExecuTorch/CoreML/WebGPU)** are
  deliberately out of scope for now — each is an independent PR against the adapter
  contract.
* Accuracy parity is checked with random and real images at batch 1/4; a full
  5 000-image COCO run is required before publishing AP numbers.

## Contributing

New detector, new hardware, new benchmark table = one clean PR.
Read [CONTRIBUTING.md](CONTRIBUTING.md) — adding an adapter is ~25 lines.

## License

[Apache-2.0](LICENSE) — same as RF-DETR and D-FINE, so commercial teams can adopt it
without AGPL concerns.
