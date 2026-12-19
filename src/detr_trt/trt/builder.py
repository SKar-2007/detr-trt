"""TensorRT 10.x engine builder with dynamic-batch optimization profiles and
FP16 LayerNorm precision pinning.

Why this exists
---------------
Naive ``BuilderFlag.FP16`` conversion of transformer detectors frequently
collapses numerically in ``LayerNorm`` layers. Pinning normalization layers to
FP32 (with ``OBEY_PRECISION_CONSTRAINTS``) keeps FP16 speed for the rest of the
graph while staying faithful to the FP32 baseline.

TensorRT 10 removed the legacy ``execute_async_v2`` / ``set_binding_shape`` APIs;
everything here targets the v3 tensor-name API (``set_input_shape`` /
``set_tensor_address`` / ``execute_async_v3``).

TensorRT 11 supports only *strongly-typed* networks and removed the FP16 /
``OBEY_PRECISION_CONSTRAINTS`` builder flags and ``ILayer.precision`` (precision
now lives in the model graph). This module feature-detects both worlds: 10.x
gets the FP16 + LayerNorm-pinning path below, 11.x builds a valid FP32 engine
and prints how to get FP16 back (``pip install "tensorrt>=10.4,<11"``) instead
of crashing on the removed symbols.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = [
    "PIN_SCOPES",
    "build_engine",
    "inspect_onnx_input",
    "pin_layers",
    "pin_normalization_layers",
]


def _import_tensorrt():
    try:
        import tensorrt as trt
    except ModuleNotFoundError as exc:  # pragma: no cover - needs CUDA wheels
        raise ModuleNotFoundError(
            "TensorRT is required for engine building. "
            'Install with: pip install "detr-trt[tensorrt]" (needs an NVIDIA GPU + CUDA).'
        ) from exc
    return trt


def inspect_onnx_input(onnx_path: Path) -> tuple[str, int, int]:
    """Return ``(input_name, height, width)`` for a static-shape or dynamic-batch ONNX."""
    try:
        import onnx
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "Reading input shapes from ONNX needs the `onnx` package: "
            'pip install "detr-trt[onnx]" (or pass --input-name/--height/--width).'
        ) from exc

    model = onnx.load(str(onnx_path))
    initializers = {v.name for v in model.graph.initializer}
    graph_inputs = [i for i in model.graph.input if i.name not in initializers]
    if not graph_inputs:
        raise ValueError(f"{onnx_path} declares no graph inputs")
    # Prefer an NCHW image input; otherwise take the first input.
    chosen = None
    for inp in graph_inputs:
        dims = [d.dim_param or d.dim_value for d in inp.type.tensor_type.shape.dim]
        if len(dims) == 4:
            chosen = (inp, dims)
            break
    if chosen is None:
        first = graph_inputs[0]
        dims = [d.dim_param or d.dim_value for d in first.type.tensor_type.shape.dim]
        chosen = (first, dims)
    inp, dims = chosen
    if len(dims) != 4:
        raise ValueError(
            f"Input '{inp.name}' has shape {dims}; expected NCHW. "
            "Pass --height/--width explicitly."
        )
    height = int(dims[2]) if isinstance(dims[2], int) and dims[2] else 0
    width = int(dims[3]) if isinstance(dims[3], int) and dims[3] else 0
    if not height or not width:
        raise ValueError(
            f"Input '{inp.name}' has dynamic spatial dims {dims}; pass --height/--width."
        )
    return str(inp.name), height, width


#: FP32 pinning strategies (``build_engine(pin_scope=...)`` / ``--pin-scope``).
PIN_SCOPES = ("none", "layernorm", "transformer", "all")


def pin_layers(network, scope: str = "layernorm", verbose: bool = True) -> int:
    """Force selected layers to FP32 (honoured under ``OBEY_PRECISION_CONSTRAINTS``).

    Scopes:

    ``none``
        Pin nothing.
    ``layernorm``
        Normalization layers only — the classic FP16 LayerNorm-collapse fix.
    ``transformer``
        Everything outside the ``/backbone/`` name prefix **plus** every
        normalization layer: the DETR decoder, deformable-attention sampling
        (``GridSample``), two-stage ``TopK`` query selection and the box/class
        heads run FP32 while the backbone keeps its FP16 kernels. Node names
        come from the ONNX graph (RF-DETR exports ``/backbone/...`` vs
        ``/transformer/...``), which is what makes this split possible.
    ``all``
        Every floating-point layer (an FP16 build that behaves like FP32).

    Returns the number of pinned layers.
    """
    trt = _import_tensorrt()
    if scope not in PIN_SCOPES:
        raise ValueError(f"Unknown pin scope {scope!r}; choose from {PIN_SCOPES}")
    if scope == "none":
        return 0

    # LayerType member names differ across TensorRT minor versions.
    norm_types = {
        getattr(trt.LayerType, attr)
        for attr in ("LAYER_NORMALIZATION", "NORMALIZATION")
        if hasattr(trt.LayerType, attr)
    }
    # Only floating-point layers may be given a float precision: shape/int
    # subgraphs (Shape/Gather/TopK indices) would otherwise be constrained
    # to a dtype they cannot compute in.
    float_types = {trt.float32, trt.float16}
    bfloat16 = getattr(trt, "bfloat16", None)
    if bfloat16 is not None:
        float_types.add(bfloat16)

    pinned = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        name_lower = layer.name.lower()
        is_norm = (
            layer.type in norm_types
            or "layernorm" in name_lower
            or "layer_norm" in name_lower
        )
        if scope == "layernorm":
            selected = is_norm
        elif scope == "transformer":
            selected = is_norm or "backbone" not in name_lower
        else:  # "all"
            selected = True
        if not selected:
            continue
        if not hasattr(layer, "precision"):
            # TensorRT 11 removed ILayer.precision (strongly-typed networks:
            # precision is declared in the model graph, see "Precision Control"
            # in the TensorRT docs). Reachable only when called directly on 11.x.
            if verbose:
                print(
                    "[detr-trt] Warning: this TensorRT removed ILayer.precision; "
                    "layers cannot be pinned here. Declare FP32 on the graph "
                    'instead, or install "tensorrt>=10.4,<11".'
                )
            return pinned
        out0 = layer.get_output(0)
        if out0 is None or out0.dtype not in float_types:
            continue  # shape-tensor / integer layer: precision pin is meaningless
        layer.precision = trt.float32
        if hasattr(layer, "set_output_type"):
            for out_idx in range(layer.num_outputs):
                out = layer.get_output(out_idx)
                if out is not None and out.dtype in float_types:
                    layer.set_output_type(out_idx, trt.float32)
        pinned += 1
    if verbose:
        print(f"[detr-trt] Pinned {pinned} layer(s) to FP32 (scope={scope}).")
    if pinned == 0 and verbose:
        print(
            f"[detr-trt] Warning: pin scope {scope!r} matched no layers — "
            "the graph's node names may have changed; precision pinning is a no-op."
        )
    return pinned


def pin_normalization_layers(network, verbose: bool = True) -> int:
    """Backward-compatible alias for ``pin_layers(network, 'layernorm')``."""
    return pin_layers(network, "layernorm", verbose)


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    input_name: str | None = None,
    height: int | None = None,
    width: int | None = None,
    min_batch: int = 1,
    opt_batch: int = 4,
    max_batch: int = 8,
    fp16: bool = True,
    pin_layernorm_fp32: bool = True,
    pin_scope: str | None = None,
    workspace_gb: int = 4,
) -> Path:
    """Compile an ONNX model into a serialized TensorRT engine.

    Args:
        onnx_path: source model.
        engine_path: destination ``.engine`` file.
        input_name / height / width: inferred from the ONNX when omitted.
        min_batch / opt_batch / max_batch: dynamic-batch optimization profile.
        fp16: enable FP16 for the whole network.
        pin_layernorm_fp32: with ``fp16``, pin normalization layers to FP32 and
            set ``OBEY_PRECISION_CONSTRAINTS`` so TensorRT cannot undo it.
            Ignored when ``pin_scope`` is given.
        pin_scope: explicit pinning strategy — one of :data:`PIN_SCOPES`
            (``none`` / ``layernorm`` / ``transformer`` / ``all``). The
            ``transformer`` scope pins the DETR decoder, deformable-attention
            sampling and heads to FP32 while the backbone keeps FP16; it exists
            because measured T4 runs showed LayerNorm pinning alone did not
            preserve box outputs.
        workspace_gb: builder workspace size in GiB.

    Returns:
        The path to the written engine.
    """
    trt = _import_tensorrt()
    onnx_path = Path(onnx_path)
    engine_path = Path(engine_path)

    if pin_scope is None:
        pin_scope = "layernorm" if pin_layernorm_fp32 else "none"
    if pin_scope not in PIN_SCOPES:
        raise ValueError(f"Unknown pin scope {pin_scope!r}; choose from {PIN_SCOPES}")

    if input_name is None or height is None or width is None:
        inferred_name, inferred_h, inferred_w = inspect_onnx_input(onnx_path)
        input_name = input_name or inferred_name
        height = height or inferred_h
        width = width or inferred_w

    if not (1 <= min_batch <= opt_batch <= max_batch):
        raise ValueError(
            f"Require 1 <= min_batch <= opt_batch <= max_batch, got "
            f"{min_batch}/{opt_batch}/{max_batch}"
        )

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    # TensorRT 11 supports *only* strongly-typed networks: the precision
    # builder flags (FP16, OBEY_PRECISION_CONSTRAINTS) and ILayer.precision
    # were removed, and precision must be declared in the model graph instead
    # (NVIDIA "10.x -> 11.x" migration guide; docs page "Precision Control").
    # Feature-detect rather than parse versions: the FP16 flag exists exactly
    # on the classic builder-flag path this project targets (TensorRT 10.x).
    fp16_flag = getattr(trt.BuilderFlag, "FP16", None)
    strongly_typed_only = fp16_flag is None

    flags = 0
    if strongly_typed_only:
        strongly = getattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED", None)
        if strongly is not None:
            flags = 1 << int(strongly)
    else:
        # EXPLICIT_BATCH is a no-op (and deprecated) in TensorRT 10; guard for both.
        explicit = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
        if explicit is not None:
            flags = 1 << int(explicit)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"ONNX parsing failed for {onnx_path}:\n{errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))

    # Dynamic-batch optimization profile (the feature rfdetr's exporter lacks).
    profile = builder.create_optimization_profile()
    profile.set_shape(
        input_name,
        min=(min_batch, 3, height, width),
        opt=(opt_batch, 3, height, width),
        max=(max_batch, 3, height, width),
    )
    config.add_optimization_profile(profile)

    # ``platform_has_fast_fp16`` exists on classic IBuilder bindings, but some
    # wheels no longer expose it (a Kaggle T4 run died with ``'tensorrt_
    # bindings.tensorrt.Builder' object has no attribute
    # 'platform_has_fast_fp16'`` before producing any engine). Treat an unknown
    # platform as FP16-capable: the flag below is what actually matters, and
    # LayerNorm pinning keeps the risky layers honest either way.
    fast_fp16 = bool(getattr(builder, "platform_has_fast_fp16", True))
    if fp16 and strongly_typed_only:
        print(
            "[detr-trt] Warning: this TensorRT removed the FP16 builder flag "
            "(strongly-typed networks only; precision must live in the model "
            "graph). Building an FP32 engine — install \"tensorrt>=10.4,<11\" "
            "for FP16 + LayerNorm pinning."
        )
    elif fp16 and fast_fp16:
        config.set_flag(fp16_flag)
        if pin_scope != "none":
            obey = getattr(trt.BuilderFlag, "OBEY_PRECISION_CONSTRAINTS", None)
            if obey is not None:
                config.set_flag(obey)
            else:  # pragma: no cover - only exotic builds lack the flag
                print(
                    "[detr-trt] Warning: this TensorRT lacks "
                    "OBEY_PRECISION_CONSTRAINTS; the builder may undo the "
                    "precision pinning below."
                )
            pin_layers(network, pin_scope)
    elif fp16:
        print("[detr-trt] Warning: platform has no fast FP16; building FP32 engine.")

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(
            "TensorRT engine build returned None. Check the ONNX graph, the "
            "optimization profile, and available GPU memory."
        )

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    return engine_path
