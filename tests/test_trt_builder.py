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


# ------------------------------------------------------------------ fake tensorrt
# A minimal IBuilder stand-in so the full build_engine control flow runs on CPU
# against any TensorRT binding shape — including wheels that no longer expose
# ``platform_has_fast_fp16`` (Kaggle's ``tensorrt>=10.4`` crashed there).


class _FakeLogger:
    WARNING = 2

    def __init__(self, *args, **kwargs):
        pass


class _FakeNetwork:
    num_layers = 0


class _FakeProfile:
    def set_shape(self, name, min=None, opt=None, max=None):
        self.shape = (name, min, opt, max)


class _FakeConfig:
    def __init__(self):
        self.flags: list = []
        self.profiles: list = []

    def set_memory_pool_limit(self, *args):
        pass

    def add_optimization_profile(self, profile):
        self.profiles.append(profile)

    def set_flag(self, flag):
        self.flags.append(flag)


class _FakeParser:
    num_errors = 0

    def __init__(self, network, logger):
        pass

    def parse(self, data):
        return True


class _FakeBuilderBase:
    """No ``platform_has_fast_fp16`` attribute at all — the Kaggle crash case."""

    last_config: _FakeConfig | None = None
    last_network_flags: int | None = None

    def __init__(self, logger):
        self.logger = logger

    def create_network(self, flags) -> _FakeNetwork:
        _FakeBuilderBase.last_network_flags = flags
        return _FakeNetwork()

    def create_builder_config(self) -> _FakeConfig:
        _FakeBuilderBase.last_config = _FakeConfig()
        return _FakeBuilderBase.last_config

    def create_optimization_profile(self) -> _FakeProfile:
        return _FakeProfile()

    def build_serialized_network(self, network, config):
        return b"ENGINE"


class _BuilderWithFastFp16(_FakeBuilderBase):
    platform_has_fast_fp16 = True


class _BuilderWithoutFastFp16(_FakeBuilderBase):
    platform_has_fast_fp16 = False


# Values shared by the fake BuilderFlag enum and the assertions below.
_FP16_FLAG = 1
_OBEY_PRECISION_CONSTRAINTS_FLAG = 2
_STRONGLY_TYPED_FLAG_BIT = 2


def _fake_trt(builder_cls, *, strongly_typed_only: bool = False) -> type:
    if strongly_typed_only:
        # TensorRT 11 shape: precision flags and EXPLICIT_BATCH are gone.
        flag_members = {"DEBUG": 0}
        creation_members = {"STRONGLY_TYPED": _STRONGLY_TYPED_FLAG_BIT}
    else:
        flag_members = {
            "FP16": _FP16_FLAG,
            "OBEY_PRECISION_CONSTRAINTS": _OBEY_PRECISION_CONSTRAINTS_FLAG,
        }
        creation_members = {"EXPLICIT_BATCH": 0}

    class _Trt:
        Logger = _FakeLogger
        OnnxParser = _FakeParser
        Builder = builder_cls
        NetworkDefinitionCreationFlag = type("NetworkDefinitionCreationFlag", (), creation_members)
        BuilderFlag = type("BuilderFlag", (), flag_members)
        float32 = "float32"
        float16 = "float16"

        class MemoryPoolType:
            WORKSPACE = 0

        class LayerType:
            LAYER_NORMALIZATION = 3

    return _Trt


def _build_with_fake_trt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builder_cls,
    *,
    strongly_typed_only: bool = False,
) -> Path:
    import detr_trt.trt.builder as builder_mod

    fake = _fake_trt(builder_cls, strongly_typed_only=strongly_typed_only)
    monkeypatch.setattr(builder_mod, "_import_tensorrt", lambda: fake)
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"fake-onnx-never-parsed-by-the-fake-parser")
    return builder_mod.build_engine(
        onnx_path=onnx_path,
        engine_path=tmp_path / "model.engine",
        input_name="x",
        height=4,
        width=4,
        fp16=True,
        pin_layernorm_fp32=True,
    )


def test_build_engine_survives_missing_platform_has_fast_fp16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression: Kaggle's ``tensorrt>=10.4`` bindings lack the attribute.

    The hard ``builder.platform_has_fast_fp16`` access raised AttributeError
    before any engine was produced. An unknown platform is treated as
    FP16-capable, so the FP16 + precision-constraint flags still get set.
    """
    engine_path = _build_with_fake_trt(tmp_path, monkeypatch, _FakeBuilderBase)
    assert engine_path.read_bytes() == b"ENGINE"
    flags = _FakeBuilderBase.last_config.flags
    assert _FP16_FLAG in flags
    assert _OBEY_PRECISION_CONSTRAINTS_FLAG in flags


def test_build_engine_keeps_fp16_when_platform_supports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    engine_path = _build_with_fake_trt(tmp_path, monkeypatch, _BuilderWithFastFp16)
    assert engine_path.read_bytes() == b"ENGINE"
    assert _FP16_FLAG in _FakeBuilderBase.last_config.flags


def test_build_engine_falls_back_to_fp32_when_platform_lacks_fast_fp16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    engine_path = _build_with_fake_trt(tmp_path, monkeypatch, _BuilderWithoutFastFp16)
    assert engine_path.read_bytes() == b"ENGINE"
    assert _FakeBuilderBase.last_config.flags == []  # no FP16, no constraints
    assert "no fast FP16" in capsys.readouterr().out


def test_build_engine_trt11_strongly_typed_builds_fp32_with_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    """TensorRT 11 removed FP16/OBEY_PRECISION_CONSTRAINTS (strongly-typed only).

    ``pip install "tensorrt>=10.4"`` resolves to 11.x today, which crashed with
    AttributeError on the removed symbols. The build must instead create a
    strongly-typed network, produce a valid FP32 engine, and say how to get
    FP16 back — never raise.
    """
    engine_path = _build_with_fake_trt(
        tmp_path, monkeypatch, _FakeBuilderBase, strongly_typed_only=True
    )
    assert engine_path.read_bytes() == b"ENGINE"
    out = capsys.readouterr().out
    assert "removed the FP16 builder flag" in out
    assert "tensorrt>=10.4,<11" in out
    assert _FakeBuilderBase.last_config.flags == []  # no precision flags set
    # The network was created strongly typed, not with the removed EXPLICIT_BATCH.
    assert _FakeBuilderBase.last_network_flags == (1 << _STRONGLY_TYPED_FLAG_BIT)


# -------------------------------------------------------------- pin_layers scopes
class _FakeTensor:
    def __init__(self, dtype: str):
        self.dtype = dtype


class _FakeLayer:
    """Just enough ILayer for pin_layers: name, type, outputs, precision."""

    def __init__(self, name: str, type_: str = "OTHER", out_dtype: str = "float32"):
        self.name = name
        self.type = type_
        self.precision = None
        self._outputs = [_FakeTensor(out_dtype)]
        self.out_types: list[str | None] = [None]

    @property
    def num_outputs(self) -> int:
        return len(self._outputs)

    def get_output(self, idx: int):
        return self._outputs[idx] if idx < len(self._outputs) else None

    def set_output_type(self, idx: int, dtype: str) -> None:
        self.out_types[idx] = dtype


class _FakeNetWithLayers:
    def __init__(self, layers: list[_FakeLayer]):
        self._layers = layers

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    def get_layer(self, i: int) -> _FakeLayer:
        return self._layers[i]


def _fake_trt_for_pin() -> type:
    class _Trt:
        float32 = "float32"
        float16 = "float16"

        class LayerType:
            LAYER_NORMALIZATION = 3

    return _Trt


def _pin_network() -> _FakeNetWithLayers:
    """A miniature RF-DETR-like graph: backbone block + transformer block."""
    return _FakeNetWithLayers(
        [
            _FakeLayer(
                "/backbone/backbone.0/encoder/layer.0/norm1/LayerNormalization",
                "LAYER_NORMALIZATION",
            ),
            _FakeLayer("/backbone/backbone.0/encoder/layer.0/attention/Softmax"),
            _FakeLayer("/transformer/decoder/layers.0/cross_attn/GridSample"),
            _FakeLayer("/transformer/TopK", out_dtype="int32"),
            _FakeLayer("/bbox_embed/layers.0/MatMul"),
        ]
    )


def test_pin_layers_layernorm_scope_only_touches_normalizations(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    import detr_trt.trt.builder as builder_mod

    monkeypatch.setattr(builder_mod, "_import_tensorrt", _fake_trt_for_pin)
    net = _pin_network()
    assert builder_mod.pin_layers(net, "layernorm") == 1
    assert net.get_layer(0).precision == "float32"
    assert net.get_layer(2).precision is None  # transformer untouched
    assert "scope=layernorm" in capsys.readouterr().out


def test_pin_layers_transformer_scope_pins_non_backbone_plus_norms(
    monkeypatch: pytest.MonkeyPatch,
):
    """The T4-motivated scope: decoder/heads FP32, backbone stays FP16.

    LayerNorm-only pinning measured as insufficient to preserve box outputs,
    so the scope must select everything outside ``/backbone/`` (GridSample,
    TopK, heads) *plus* backbone normalizations, while leaving backbone
    compute in FP16 and skipping integer-output layers.
    """
    import detr_trt.trt.builder as builder_mod

    monkeypatch.setattr(builder_mod, "_import_tensorrt", _fake_trt_for_pin)
    net = _pin_network()
    # Backbone LN + GridSample + bbox_embed MatMul; backbone Softmax stays
    # FP16 and the int32-output TopK is skipped entirely.
    assert builder_mod.pin_layers(net, "transformer", verbose=False) == 3
    pinned = [layer.name for layer in net._layers if layer.precision == "float32"]
    assert "/transformer/decoder" in pinned[0] or any("GridSample" in n for n in pinned)
    assert any("bbox_embed" in n for n in pinned)
    assert any("norm1" in n for n in pinned)  # backbone LN is pinned too
    assert not any("Softmax" in n for n in pinned)  # backbone compute stays FP16
    # int32-output layer (TopK indices) must not be constrained to FP32.
    assert not any("TopK" in n for n in pinned)


def test_pin_layers_rejects_unknown_scope(monkeypatch: pytest.MonkeyPatch):
    import detr_trt.trt.builder as builder_mod

    monkeypatch.setattr(builder_mod, "_import_tensorrt", _fake_trt_for_pin)
    with pytest.raises(ValueError, match="pin scope"):
        builder_mod.pin_layers(_pin_network(), "decoder")
    assert builder_mod.pin_layers(_pin_network(), "none") == 0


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
