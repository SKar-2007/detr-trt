"""TensorRT builder tests.

``inspect_onnx_input`` runs anywhere (pure ONNX graph reading); the actual engine
build is skipped unless a CUDA + TensorRT environment is present (Kaggle T4).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from detr_trt.trt.builder import inspect_onnx_input

TENSORRT_AVAILABLE = importlib.util.find_spec("tensorrt") is not None
CUDA_AVAILABLE = False
if TENSORRT_AVAILABLE:  # pragma: no cover - only on GPU machines
    try:
        import torch

        CUDA_AVAILABLE = torch.cuda.is_available()
    except ImportError:
        CUDA_AVAILABLE = False


def test_inspect_onnx_input_reads_dynamic_batch(tmp_onnx: Path):
    name, height, width = inspect_onnx_input(tmp_onnx)
    assert name == "x"
    assert (height, width) == (4, 4)


def test_inspect_onnx_input_missing_file(tmp_path: Path):
    with pytest.raises(Exception):  # onnx raises its own error type
        inspect_onnx_input(tmp_path / "absent.onnx")


def test_inspect_onnx_input_rejects_non_nchw(tmp_path: Path):
    import onnx
    from onnx import TensorProto, helper

    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [8])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [8])
    node = helper.make_node("Relu", ["x"], ["y"])
    graph = helper.make_graph([node], "g", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    path = tmp_path / "vector.onnx"
    onnx.save(model, str(path))
    with pytest.raises(ValueError, match="NCHW"):
        inspect_onnx_input(path)


@pytest.mark.skipif(
    not (TENSORRT_AVAILABLE and CUDA_AVAILABLE),
    reason="needs tensorrt + CUDA (run on a Kaggle T4 notebook)",
)
def test_build_engine_roundtrip(tmp_onnx: Path, tmp_path: Path):  # pragma: no cover - GPU only
    from detr_trt.trt.builder import build_engine
    from detr_trt.trt.runner import TRTRunner

    engine_path = tmp_path / "double.engine"
    build_engine(
        onnx_path=tmp_onnx,
        engine_path=engine_path,
        input_name="x",
        height=4,
        width=4,
        min_batch=1,
        opt_batch=2,
        max_batch=4,
        fp16=True,
        pin_layernorm_fp32=True,
    )
    assert engine_path.is_file() and engine_path.stat().st_size > 0

    runner = TRTRunner(engine_path)
    result = runner.benchmark(batch_size=2, height=4, width=4, warmup=2, runs=5)
    assert result["fps"] > 0
    assert result["median_ms"] > 0
