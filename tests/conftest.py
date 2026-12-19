"""Shared fixtures: a synthetic detector adapter and tiny images.

Everything here runs on CPU in a few seconds — no torch, no GPU, no downloads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from detr_trt.adapters.base import BaseDetectorAdapter, ModelSpec


class FakeAdapter(BaseDetectorAdapter):
    """Minimal in-memory adapter used across the test suite."""

    def spec(self) -> ModelSpec:
        return ModelSpec(
            name="fake",
            input_name="input",
            input_height=32,
            input_width=32,
            output_names=("dets", "labels"),
            boxes_key="dets",
            logits_key="labels",
            box_format="cxcywh",
        )

    def export_onnx(self, output_dir: Path, dynamic_batch: bool = True) -> Path:
        raise NotImplementedError("fake adapter cannot export")

    def run_pytorch(self, batch: np.ndarray, device: str | None = None) -> dict[str, np.ndarray]:
        n = batch.shape[0]
        return {
            "dets": np.full((n, 100, 4), 0.25, dtype=np.float32),
            "labels": np.zeros((n, 100, 80), dtype=np.float32),
        }

    def postprocess(
        self, outputs: dict[str, np.ndarray], image_sizes: list[tuple[int, int]]
    ) -> list[dict[str, np.ndarray]]:
        from detr_trt.adapters.base import decode_detr_outputs, sigmoid

        return decode_detr_outputs(
            boxes=outputs["dets"],
            scores=sigmoid(outputs["labels"]),
            image_sizes=image_sizes,
            box_format="cxcywh",
        )


@pytest.fixture
def fake_adapter() -> FakeAdapter:
    return FakeAdapter()


@pytest.fixture
def solid_image() -> Image.Image:
    """RGB image with a constant color (easy to assert normalization against)."""
    return Image.new("RGB", (64, 48), (255, 128, 0))


@pytest.fixture
def tmp_onnx(tmp_path: Path) -> Path:
    """Tiny ONNX graph with a dynamic batch axis: y = x * 2."""
    import onnx
    from onnx import TensorProto, helper

    input_info = helper.make_tensor_value_info(
        "x", TensorProto.FLOAT, ["N", 3, 4, 4]
    )
    output_info = helper.make_tensor_value_info(
        "y", TensorProto.FLOAT, ["N", 3, 4, 4]
    )
    two = helper.make_tensor("two", TensorProto.FLOAT, [1], [2.0])
    node = helper.make_node("Mul", ["x", "two"], ["y"], name="double")
    graph = helper.make_graph([node], "double_graph", [input_info], [output_info], [two])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    )
    onnx.checker.check_model(model)
    path = tmp_path / "double.onnx"
    onnx.save(model, str(path))
    return path
