# Contributing to detr-trt

Thanks for helping. This project stays small on purpose: one clean plugin
interface, fast CPU-only tests, and honest benchmark numbers.

## Development setup (no GPU required)

```bash
git clone https://github.com/SKar-2007/detr-trt.git
cd detr-trt
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[dev,onnx,eval,server]"

make check          # ruff + pytest (must be green, < 30 s)
```

GPU work (TensorRT engines, real mAP) happens on a free Kaggle T4 notebook — see
`scripts/kaggle_smoke.py` for the exact pipeline.

## Ground rules

* **CPU-only tests.** Anything needing torch / TensorRT / COCO data must be
  guarded with `pytest.importorskip(...)` or `skipif`. A contributor without CUDA
  must be able to run the whole suite.
* **Lazy heavy imports.** Import torch/tensorrt/pycocotools inside the function
  that needs them, and raise an error that names the pip extra
  (`pip install "detr-trt[tensorrt]"`). `detr-trt --help` must work everywhere.
* **No fabricated numbers.** Benchmark tables only get rows someone actually
  measured. Say which GPU, which driver, which batch sizes.
* Style is enforced by `ruff` (line length 100, isort). Run `make lint`.

## Adding a new detector adapter (the common PR)

1. Create `src/detr_trt/adapters/<family>.py` implementing `BaseDetectorAdapter`:

```python
from pathlib import Path
import numpy as np
from detr_trt.adapters.base import (
    BaseDetectorAdapter, ModelSpec, decode_detr_outputs, sigmoid,
)

class LWDETRAdapter(BaseDetectorAdapter):
    def __init__(self, variant: str = "lwdetr-s"):
        self.variant = variant
        # import your framework here (lazily), load weights

    def spec(self) -> ModelSpec:
        return ModelSpec(
            name=self.variant, input_name="input",
            input_height=640, input_width=640,
            output_names=("dets", "labels"),
            boxes_key="dets", logits_key="labels", box_format="cxcywh",
        )

    def export_onnx(self, output_dir: Path, dynamic_batch: bool = True) -> Path:
        ...

    def run_pytorch(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        ...

    def postprocess(self, outputs, image_sizes):
        return decode_detr_outputs(
            boxes=outputs["dets"],
            scores=sigmoid(outputs["labels"]),
            image_sizes=image_sizes,
            box_format="cxcywh",
        )
```

2. Register it in `src/detr_trt/adapters/__init__.py`:

```python
_REGISTRY["lwdetr"] = ("lwdetr", "detr_trt.adapters.lw_detr", "LWDETRAdapter")
MODEL_IDS = (*MODEL_IDS, "lwdetr-s", "lwdetr-m")
```

3. Add the pip extra to `pyproject.toml` (`lwdetr = ["..."]`).
4. Add tests in `tests/test_adapters.py` covering `preprocess` and `postprocess`
   with synthetic arrays — no weight downloads in tests.
5. `make check` must pass.

`detr-trt export/verify/map --model lwdetr-s` then works with zero CLI changes.

## Adding a new backend

A backend is anything that satisfies `predict(batch: np.ndarray) -> dict[str, np.ndarray]`
(see `eval/onnx_runner.py` and `trt/runner.py`). Wire it into `_make_predict_fn`
in `cli.py`, add a parity test against the ONNX reference, done.

## Benchmark PRs

Include, for every row: GPU model, precision mode (`fp16` + whether LayerNorm was
pinned), batch size, warmup/runs, and both latency and mAP **from the same
artifact**. Copy the table shape from the README.

## Pull request checklist

- [ ] `make check` passes locally (ruff + pytest)
- [ ] New code paths have CPU-only tests, or are `skipif`-guarded with a reason
- [ ] New optional imports raise errors that name the pip extra
- [ ] README/CONTRIBUTING updated if the CLI or plugin contract changed
- [ ] No benchmark numbers that were not measured

## Good first issues

Open [`good first issue`](https://github.com/SKar-2007/detr-trt/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
tickets live on the tracker:

* [#2 — LW-DETR adapter](https://github.com/SKar-2007/detr-trt/issues/2)
* [#3 — RF-DETR-Seg mask post-processing](https://github.com/SKar-2007/detr-trt/issues/3)
* [#5 — Benchmark rows for RTX 4090 / Jetson Orin](https://github.com/SKar-2007/detr-trt/issues/5)
* [#6 — Validate the D-FINE adapter](https://github.com/SKar-2007/detr-trt/issues/6)

[`help wanted`](https://github.com/SKar-2007/detr-trt/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)
(for larger PRs):

* [#1 — INT8 calibration workflow & AP-drop report](https://github.com/SKar-2007/detr-trt/issues/1)
* [#4 — Edge export backend (ExecuTorch / CoreML / WebGPU)](https://github.com/SKar-2007/detr-trt/issues/4)

Questions? Open an issue with what you tried and the traceback.
