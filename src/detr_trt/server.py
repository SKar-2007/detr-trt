"""FastAPI demo service: one command, Swagger UI, JSON boxes + optional annotated image.

    detr-trt serve --onnx artifacts/inference_model.onnx
    # then open http://127.0.0.1:8000/docs and POST an image to /predict
"""

import io
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from detr_trt.adapters import get_adapter
from detr_trt.adapters.base import COCO80_LABELS

__all__ = ["create_app"]


def _import_fastapi():
    try:
        from fastapi import FastAPI, File, HTTPException, UploadFile
        from fastapi.responses import JSONResponse, Response
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            'The demo server needs the server extra: pip install "detr-trt[server]"'
        ) from exc
    return FastAPI, File, HTTPException, UploadFile, JSONResponse, Response


def _label_names(adapter) -> tuple[str, ...]:
    """Display names indexed by *model label* (not by COCO id)."""
    if adapter is None:
        return COCO80_LABELS
    # Sparse-label-space adapters (RF-DETR) expose label_names() directly.
    label_names = getattr(adapter, "label_names", None)
    if callable(label_names):
        try:
            return tuple(label_names())
        except Exception:  # noqa: BLE001 - fall through to the next source  # pragma: no cover
            pass
    if hasattr(adapter, "class_labels"):
        try:
            return tuple(adapter.class_labels())
        except Exception:  # noqa: BLE001 - fall back to COCO-80 names  # pragma: no cover
            pass
    return COCO80_LABELS


def _coco_ids(adapter) -> tuple[int, ...] | None:
    """Adapter-declared model-label -> COCO category-id map, if any."""
    getter = getattr(adapter, "coco_category_ids", None) if adapter is not None else None
    if callable(getter):
        try:
            return tuple(int(c) for c in getter())
        except Exception:  # noqa: BLE001 - category_id then falls back to raw label  # pragma: no cover
            pass
    return None


def _load_backend(model: str, onnx_path: Path | None, engine_path: Path | None):
    """Return ``(predict_fn, backend_name, spec)`` for the requested artifact."""
    if engine_path is not None:
        from detr_trt.trt.runner import TRTRunner

        runner = TRTRunner(engine_path)
        return runner.infer_numpy, f"tensorrt:{engine_path.name}", runner
    if onnx_path is not None:
        from detr_trt.eval.onnx_runner import OnnxRunner

        runner = OnnxRunner(onnx_path)
        return runner.infer, f"onnxruntime:{onnx_path.name} ({','.join(runner.providers)})", runner

    # No artifact given: export the model once into a temp cache and serve that.
    adapter = get_adapter(model)
    cache = Path(tempfile.gettempdir()) / "detr_trt_cache"
    onnx_file = adapter.export_onnx(cache, dynamic_batch=True)
    from detr_trt.eval.onnx_runner import OnnxRunner

    runner = OnnxRunner(onnx_file)
    return runner.infer, f"onnxruntime:{onnx_file.name} (auto-exported)", runner


def _annotate(image: Image.Image, det: dict[str, Any], labels: tuple[str, ...]) -> bytes:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for box, score, label in zip(det["boxes"], det["scores"], det["labels"], strict=True):
        x0, y0, x1, y1 = [float(v) for v in box]
        name = labels[int(label)] if int(label) < len(labels) else str(int(label))
        draw.rectangle([x0, y0, x1, y1], outline=(0, 220, 60), width=3)
        draw.text((x0 + 4, max(0, y0 - 14)), f"{name} {float(score):.2f}", fill=(0, 220, 60))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def create_app(
    model: str | None = None,
    onnx_path: Path | None = None,
    engine_path: Path | None = None,
    adapter: Any = None,
    predict_fn: Any = None,
) -> Any:
    """Build the FastAPI application.

    Arguments fall back to ``DETR_TRT_MODEL`` / ``DETR_TRT_ONNX`` /
    ``DETR_TRT_ENGINE`` environment variables (used by the Docker demo).

    The model is loaded lazily on the first request so ``/health`` is instant;
    ``/ready`` triggers the load and reports 503 until it succeeds.

    ``adapter`` / ``predict_fn`` are injectable so tests (and custom backends)
    can wire in a detector without touching the filesystem.
    """
    # NOTE: server.py intentionally does NOT use `from __future__ import annotations`:
    # FastAPI/pydantic must resolve `UploadFile` in this scope at def time.
    FastAPI, File, HTTPException, UploadFile, JSONResponse, Response = _import_fastapi()

    model = model or os.environ.get("DETR_TRT_MODEL", "rfdetr-n")
    if onnx_path is None and os.environ.get("DETR_TRT_ONNX"):
        onnx_path = Path(os.environ["DETR_TRT_ONNX"])
    if engine_path is None and os.environ.get("DETR_TRT_ENGINE"):
        engine_path = Path(os.environ["DETR_TRT_ENGINE"])

    state: dict[str, Any] = {
        "predict": predict_fn,
        "adapter": adapter,
        "backend": "injected" if predict_fn is not None else None,
        "labels": _label_names(adapter) if adapter is not None else None,
        "coco_ids": _coco_ids(adapter),
        "error": None,
    }

    def _ensure_loaded() -> None:
        if state["predict"] is not None or state["error"] is not None:
            return
        try:
            loaded_adapter = get_adapter(model)
            predict, backend, _runner = _load_backend(model, onnx_path, engine_path)
            state["adapter"] = loaded_adapter
            state["predict"] = predict
            state["backend"] = backend
            state["labels"] = _label_names(loaded_adapter)
            state["coco_ids"] = _coco_ids(loaded_adapter)
        except Exception as exc:  # noqa: BLE001 - surfaced through /ready  # pragma: no cover
            state["error"] = f"{type(exc).__name__}: {exc}"

    app = FastAPI(
        title="detr-trt demo",
        description="Upload an image, get DETR bounding boxes as JSON (or annotated PNG).",
        version="0.1.0",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> Any:
        _ensure_loaded()
        if state["error"]:
            raise HTTPException(status_code=503, detail=state["error"])
        if state["predict"] is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return JSONResponse(
            {"ready": True, "backend": state["backend"], "model": model}
        )

    @app.post("/predict")
    async def predict(
        file: UploadFile = File(...),  # noqa: B008 - FastAPI dependency pattern
        annotate: bool = False,
    ) -> Any:
        _ensure_loaded()
        if state["error"]:
            raise HTTPException(status_code=503, detail=state["error"])
        try:
            raw = await file.read()
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

        adapter = state["adapter"]
        batch = adapter.preprocess([image])
        started = time.perf_counter()
        outputs = state["predict"](batch)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        det = adapter.postprocess(outputs, [image.size])[0]

        labels = state["labels"]
        coco_ids = state.get("coco_ids")

        def _category_id(c: int) -> int:
            if coco_ids is not None and 0 <= c < len(coco_ids):
                return coco_ids[c]
            return int(c)

        detections = [
            {
                "label": labels[int(c)] if int(c) < len(labels) else str(int(c)),
                "category_id": _category_id(int(c)),
                "score": round(float(s), 5),
                "bbox_xyxy": [round(float(v), 2) for v in box],
            }
            for box, s, c in zip(det["boxes"], det["scores"], det["labels"], strict=True)
        ]

        if annotate:
            return Response(content=_annotate(image, det, labels), media_type="image/png")
        return {
            "backend": state["backend"],
            "model": model,
            "inference_ms": round(elapsed_ms, 2),
            "image_size": {"width": image.size[0], "height": image.size[1]},
            "detections": detections,
        }

    return app
