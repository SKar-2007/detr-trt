"""Adapter registry.

Every supported detector family plugs in through :class:`BaseDetectorAdapter`.
Model families are imported lazily so that ``detr-trt --help`` and the CPU test
suite work on machines without torch / TensorRT installed.
"""

from __future__ import annotations

from detr_trt.adapters.base import BaseDetectorAdapter, ModelSpec

__all__ = [
    "BaseDetectorAdapter",
    "MODEL_IDS",
    "ModelSpec",
    "available_models",
    "extra_for",
    "get_adapter",
    "model_ids_for",
]

# Model prefix -> (detr-trt extra that provides it, module path, class name).
_REGISTRY: dict[str, tuple[str, str, str]] = {
    "rfdetr": ("rfdetr", "detr_trt.adapters.rfdetr", "RFDETRAdapter"),
    "dfine": ("dfine", "detr_trt.adapters.dfine", "DFineAdapter"),
}

#: All model ids the CLI accepts out of the box.
MODEL_IDS: tuple[str, ...] = (
    "rfdetr-n",
    "rfdetr-s",
    "rfdetr-m",
    "rfdetr-l",
    "dfine-n",
    "dfine-s",
    "dfine-m",
    "dfine-l",
)


def available_models() -> tuple[str, ...]:
    """Model ids accepted by ``detr-trt --model``."""
    return MODEL_IDS


def get_adapter(model: str) -> BaseDetectorAdapter:
    """Instantiate the adapter for ``model`` (e.g. ``"rfdetr-n"`` or ``"dfine-s"``).

    Raises:
        ValueError: unknown model id.
        ImportError: the optional dependency group for that family is not installed.
    """
    key = model.split("-", 1)[0]
    entry = _REGISTRY.get(key)
    if entry is None:
        raise ValueError(
            f"Unknown model '{model}'. Supported families: {sorted(_REGISTRY)}. "
            f"Known ids: {list(MODEL_IDS)}"
        )
    extra, module_path, cls_name = entry
    try:
        module = __import__(module_path, fromlist=[cls_name])
    except ImportError as exc:
        raise ImportError(
            f"Model '{model}' needs optional dependencies. "
            f'Install them with: pip install "detr-trt[{extra}]"'
        ) from exc
    adapter_cls = getattr(module, cls_name)
    return adapter_cls(model)


def model_ids_for(extra: str) -> tuple[str, ...]:
    """Model ids that come from a given optional-dependency group."""
    return tuple(m for m in MODEL_IDS if _REGISTRY.get(m.split("-", 1)[0], ("",))[0] == extra)


def extra_for(model: str) -> str:
    """Name of the ``pyproject`` extra that provides ``model``."""
    key = model.split("-", 1)[0]
    entry = _REGISTRY.get(key)
    if entry is None:
        raise ValueError(f"Unknown model '{model}'. Known ids: {list(MODEL_IDS)}")
    return entry[0]
