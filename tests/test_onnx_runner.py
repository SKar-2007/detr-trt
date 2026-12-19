"""ONNX Runtime wrapper tests (CPU execution provider)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

onnxruntime = pytest.importorskip("onnxruntime", reason="onnx extra not installed")

from detr_trt.eval.onnx_runner import OnnxRunner, cpu_parity_runner  # noqa: E402


def test_dynamic_batch_inference(tmp_onnx: Path):
    runner = OnnxRunner(tmp_onnx, prefer_cuda=False)
    assert runner.providers == ["CPUExecutionProvider"]
    assert runner.input_names == ["x"]
    assert runner.output_names == ["y"]

    for batch in (1, 4, 7):
        x = np.random.default_rng(0).standard_normal((batch, 3, 4, 4)).astype(np.float32)
        out = runner.infer(x)
        assert set(out) == {"y"}
        assert out["y"].shape == (batch, 3, 4, 4)
        np.testing.assert_allclose(out["y"], x * 2.0, rtol=1e-6, atol=1e-6)


def test_infer_numpy_alias(tmp_onnx: Path):
    runner = OnnxRunner(tmp_onnx, prefer_cuda=False)
    x = np.ones((2, 3, 4, 4), dtype=np.float32)
    assert np.allclose(runner.infer_numpy(x)["y"], 2.0)


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises((FileNotFoundError, Exception)):  # noqa: B017 - ORT raises its own
        OnnxRunner(tmp_path / "nope.onnx")


def test_cpu_parity_runner_is_pinned_to_cpu(tmp_onnx: Path):
    """Parity must run CPU-vs-CPU so the device itself cannot fail the check.

    Regression: on a Kaggle T4 the reference ran on CUDA while the ORT wheel
    had only CPUExecutionProvider; cross-device fp32 noise (4.4e-3) then
    exceeded atol where the same-device comparison measured 9.1e-5.
    """
    runner = cpu_parity_runner(tmp_onnx)
    assert runner.providers == ["CPUExecutionProvider"]
    out = runner.infer(np.ones((2, 3, 4, 4), dtype=np.float32))
    np.testing.assert_allclose(out["y"], 2.0, rtol=1e-6, atol=1e-6)
