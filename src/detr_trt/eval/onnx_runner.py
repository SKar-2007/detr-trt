"""ONNX Runtime inference wrapper — the CPU/GPU reference backend for ``verify``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["OnnxRunner", "cpu_parity_runner"]


class OnnxRunner:
    """Run an ONNX model with dynamic batch support.

    Uses CUDAExecutionProvider when available and falls back to CPU (slower, but
    keeps ``detr-trt verify`` usable on laptops without a GPU).
    """

    def __init__(self, onnx_path: Path, prefer_cuda: bool = True, verbose: bool = False):
        try:
            import onnxruntime as ort
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise ModuleNotFoundError(
                "ONNX Runtime is required: pip install \"detr-trt[onnx]\""
            ) from exc

        available = ort.get_available_providers()
        providers: list[str] = []
        if prefer_cuda and "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        opts = ort.SessionOptions()
        opts.log_severity_level = 3 if not verbose else 0
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=providers)
        self.providers = self.session.get_providers()
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

    def infer(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        if len(self.input_names) != 1:
            raise NotImplementedError(
                f"Multi-input ONNX models are not supported yet: {self.input_names}"
            )
        outputs = self.session.run(self.output_names, {self.input_names[0]: batch})
        return dict(zip(self.output_names, outputs, strict=True))

    # Alias so ONNX and TensorRT backends are interchangeable in eval code.
    infer_numpy = infer


def cpu_parity_runner(onnx_path: Path, verbose: bool = False) -> OnnxRunner:
    """ONNX session pinned to the CPU execution provider for parity checks.

    Parity must run both backends on one device. A CUDA-eager reference vs a
    CPU-only ORT session (the default on Kaggle, where the ``onnxruntime``
    wheel ships no CUDA EP) mixes fp32 accumulation orders across devices and
    measured 4.4e-3 conf max diff at batch 4 where the same-device comparison
    measured 9.1e-5 — i.e. the device gap alone exceeded ``atol``. The CPU EP
    exists on every machine, so pinning both sides to CPU keeps the check
    identical on laptops, CI, and T4 notebooks.
    """
    return OnnxRunner(onnx_path, prefer_cuda=False, verbose=verbose)
