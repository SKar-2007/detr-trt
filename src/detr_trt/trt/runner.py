"""TensorRT 10.x execution wrapper + CUDA-event benchmarking.

Uses the post-10.x tensor-name API only:

* ``context.set_input_shape``      (replaces ``set_binding_shape``)
* ``context.set_tensor_address``   (replaces ``set_binding_address``)
* ``context.execute_async_v3``     (replaces ``execute_async_v2``)

Timing uses ``torch.cuda.Event`` so the numbers measure pure GPU execution
without a PyCUDA dependency. Cross-check with ``trtexec --dumpProfile`` when
you need an independent measurement.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = ["TRTRunner"]


def _import_tensorrt_and_torch():
    try:
        import tensorrt as trt
    except ModuleNotFoundError as exc:  # pragma: no cover - needs CUDA wheels
        raise ModuleNotFoundError(
            "Running TensorRT engines needs TensorRT + torch: "
            'pip install "detr-trt[tensorrt]"'
        ) from exc
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "Running TensorRT engines needs PyTorch (for CUDA buffers/events): "
            'pip install "detr-trt[tensorrt]"'
        ) from exc
    return trt, torch


class TRTRunner:
    """Deserialize an ``.engine`` file and run inference on CUDA tensors.

    Output tensors returned by :meth:`infer` are *reused buffers*: they stay
    valid until the next :meth:`infer` call with a different shape.
    """

    def __init__(self, engine_path: Path, verbose: bool = False):
        self.trt, self.torch = _import_tensorrt_and_torch()
        trt = self.trt
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.input_names: list[str] = []
        self.output_names: list[str] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)
        if not self.input_names:
            raise RuntimeError("Engine exposes no input tensors")
        self._buffers: dict[str, tuple[tuple[int, ...], torch.Tensor]] = {}

    # ------------------------------------------------------------------ inference
    def input_shape(self) -> tuple[int, ...]:
        """Engine input shape with ``-1`` for dynamic dimensions (usually batch)."""
        return tuple(self.engine.get_tensor_shape(self.input_names[0]))

    def infer(self, input_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run one inference. ``input_tensor`` must be a contiguous CUDA tensor."""
        torch = self.torch
        if not input_tensor.is_cuda:
            raise ValueError("Input tensor must be on CUDA")
        x = input_tensor.contiguous()
        in_name = self.input_names[0]
        self.context.set_input_shape(in_name, tuple(x.shape))
        self.context.set_tensor_address(in_name, int(x.data_ptr()))

        outputs: dict[str, torch.Tensor] = {}
        for out_name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(out_name))
            cached = self._buffers.get(out_name)
            if cached is not None and cached[0] == shape:
                buf = cached[1]
            else:
                dtype = self._torch_dtype(out_name)
                buf = torch.empty(shape, dtype=dtype, device=x.device)
                self._buffers[out_name] = (shape, buf)
            self.context.set_tensor_address(out_name, int(buf.data_ptr()))
            outputs[out_name] = buf

        stream = torch.cuda.current_stream(x.device)
        ok = self.context.execute_async_v3(stream.cuda_stream)
        if ok is False:  # some TRT builds return None instead of True
            raise RuntimeError("execute_async_v3 failed")
        stream.synchronize()
        return outputs

    def infer_numpy(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        """NumPy convenience wrapper (NCHW float32 in, NumPy dicts out)."""
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(batch)).to("cuda")
        raw = self.infer(x)
        return {k: v.detach().cpu().numpy() for k, v in raw.items()}

    def _torch_dtype(self, tensor_name: str):
        trt = self.trt
        np_dtype = trt.nptype(self.engine.get_tensor_dtype(tensor_name))
        return self.torch.from_numpy(np.empty(0, dtype=np_dtype)).dtype

    # ----------------------------------------------------------------- benchmark
    def infer_shape(self, batch_size: int, height: int, width: int) -> tuple[int, int]:
        """Resolve (height, width) from the engine when not given explicitly."""
        shape = self.input_shape()
        if height <= 0 or width <= 0:
            if len(shape) == 4:
                h, w = shape[2], shape[3]
                height = int(h) if isinstance(h, int) and h > 0 else height
                width = int(w) if isinstance(w, int) and w > 0 else width
        if height <= 0 or width <= 0:
            raise ValueError(
                f"Engine input shape {shape} has dynamic spatial dims; pass --height/--width."
            )
        return height, width

    def benchmark(
        self,
        batch_size: int,
        height: int,
        width: int,
        warmup: int = 30,
        runs: int = 100,
    ) -> dict[str, float]:
        """CUDA-event timing: mean / median / p95 / p99 latency and FPS."""
        torch = self.torch
        if not torch.cuda.is_available():  # pragma: no cover - guarded upstream
            raise RuntimeError("CUDA is not available; cannot benchmark a TensorRT engine")
        x = torch.randn((batch_size, 3, height, width), device="cuda", dtype=torch.float32)
        for _ in range(warmup):
            self.infer(x)
        torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
        for i in range(runs):
            starts[i].record()
            self.infer(x)
            ends[i].record()
        torch.cuda.synchronize()

        times = np.array([s.elapsed_time(e) for s, e in zip(starts, ends, strict=True)])
        median = float(np.median(times))
        return {
            "batch_size": float(batch_size),
            "height": float(height),
            "width": float(width),
            "runs": float(runs),
            "mean_ms": float(np.mean(times)),
            "median_ms": median,
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)),
            "fps": float(batch_size * 1000.0 / median),
        }
