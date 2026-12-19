"""D-FINE adapter (plugin #2) — proves the ``BaseDetectorAdapter`` contract generalizes.

D-FINE is Apache-2.0 and available through Hugging Face ``transformers``
(``DFineForObjectDetection`` + ``AutoImageProcessor``). The adapter is imported
lazily by the registry so CPU-only installs still work.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from detr_trt.adapters.base import (
    COCO80_CATEGORY_IDS,
    BaseDetectorAdapter,
    ModelSpec,
    decode_detr_outputs,
    sigmoid,
)

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover - exercised on CPU-only installs
    raise ModuleNotFoundError(
        'The D-FINE adapter needs PyTorch. Install it with: pip install "detr-trt[dfine]"'
    ) from exc

# Verified against the HF API (2026-12): PekingU/DFINE-Object-Detection-* does
# not exist; these are the native-transformers D-FINE COCO checkpoints
# (architectures: ["DFineForObjectDetection"], 80 contiguous labels in the
# standard COCO order with VOC-style synonyms, e.g. "motorbike").
DFINE_VARIANTS: dict[str, str] = {
    "dfine-n": "ustc-community/dfine-nano-coco",
    "dfine-s": "ustc-community/dfine-small-coco",
    "dfine-m": "ustc-community/dfine-medium-coco",
    "dfine-l": "ustc-community/dfine-large-coco",
}


class DFineAdapter(BaseDetectorAdapter):
    def __init__(self, variant: str = "dfine-s", repo_id: str | None = None):
        if variant not in DFINE_VARIANTS:
            raise ValueError(f"Unsupported variant: {variant}. Choose from {list(DFINE_VARIANTS)}")
        self.variant = variant
        self.repo_id = repo_id or DFINE_VARIANTS[variant]

        try:
            from transformers import AutoImageProcessor, DFineForObjectDetection
        except ImportError as exc:  # pragma: no cover - depends on transformers version
            raise ImportError(
                "D-FINE needs a transformers build that ships `DFineForObjectDetection` "
                '(>= 4.51). Install with: pip install "detr-trt[dfine]"'
            ) from exc

        self.processor = AutoImageProcessor.from_pretrained(self.repo_id)
        self.model = DFineForObjectDetection.from_pretrained(self.repo_id)

    def spec(self) -> ModelSpec:
        size = getattr(self.processor, "size", {}) or {}
        if "height" in size and "width" in size:
            height, width = int(size["height"]), int(size["width"])
        else:  # pragma: no cover - only if transformers changes the processor config
            raise RuntimeError(
                f"Unexpected D-FINE processor size config: {size!r}; "
                "detr-trt expects an explicit {height, width} resize."
            )
        mean = tuple(float(v) for v in getattr(self.processor, "image_mean", (0.485, 0.456, 0.406)))
        std = tuple(float(v) for v in getattr(self.processor, "image_std", (0.229, 0.224, 0.225)))
        return ModelSpec(
            name=self.variant,
            input_name="pixel_values",
            input_height=height,
            input_width=width,
            output_names=("logits", "boxes"),
            mean=mean,
            std=std,
            boxes_key="boxes",
            logits_key="logits",
            box_format="cxcywh",
        )

    def preprocess(self, images: list[Image.Image]) -> np.ndarray:
        """Route through the HF image processor so preprocessing matches ``model`` exactly."""
        rgb = [img.convert("RGB") for img in images]
        return self.processor(images=rgb, return_tensors="np")["pixel_values"]

    def class_labels(self) -> tuple[str, ...]:
        """Contiguous class index -> COCO category *name*, used to build the id map."""
        id2label = getattr(self.model.config, "id2label", None) or {}
        labels: list[str] = []
        for idx in range(len(id2label)):
            labels.append(str(id2label.get(idx, id2label.get(str(idx), ""))))
        if not labels or not any(labels):  # pragma: no cover - defensive
            raise RuntimeError("D-FINE config exposes no usable id2label mapping.")
        return tuple(labels)

    def export_onnx(self, output_dir: Path, dynamic_batch: bool = True) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        spec = self.spec()
        output_path = output_dir / f"{self.variant}.onnx"

        class _ExportWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, pixel_values):
                out = self.model(pixel_values=pixel_values)
                # HF names the field pred_boxes; we export it as "boxes".
                return out.logits, out.pred_boxes

        wrapper = _ExportWrapper(self.model.eval())
        dummy = torch.zeros(1, 3, spec.input_height, spec.input_width)
        dynamic_axes = None
        if dynamic_batch:
            dynamic_axes = {
                "pixel_values": {0: "batch"},
                "logits": {0: "batch"},
                "boxes": {0: "batch"},
            }
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy,),
                str(output_path),
                input_names=["pixel_values"],
                output_names=["logits", "boxes"],
                dynamic_axes=dynamic_axes,
                opset_version=17,
                # Torch 2.6+ defaults to the dynamo exporter, which needs the
                # optional `onnxscript` package. RF-DETR's own exporter pins
                # the TorchScript path too — same graph style, no extra dep.
                dynamo=False,
            )
        return output_path

    @torch.no_grad()
    def run_pytorch(self, batch: np.ndarray, device: str | None = None) -> dict[str, np.ndarray]:
        if device is not None:
            self.model.to(device)  # see BaseDetectorAdapter.run_pytorch: parity pins the device
        model_device = next(self.model.parameters()).device
        tensor = torch.from_numpy(batch).to(model_device)
        out = self.model(pixel_values=tensor)
        return {
            "logits": out.logits.detach().cpu().numpy(),
            "boxes": out.pred_boxes.detach().cpu().numpy(),
        }

    def postprocess(
        self, outputs: dict[str, np.ndarray], image_sizes: list[tuple[int, int]]
    ) -> list[dict[str, np.ndarray]]:
        spec = self.spec()
        scores = sigmoid(outputs[spec.logits_key])
        return decode_detr_outputs(
            boxes=outputs[spec.boxes_key],
            scores=scores,
            image_sizes=image_sizes,
            box_format=spec.box_format,
        )

    def coco_category_ids(self) -> tuple[int, ...]:
        """Contiguous label -> COCO id via the standard COCO-80 order.

        The ``ustc-community/dfine-*-coco`` checkpoints use 80 contiguous
        labels whose order matches ``COCO80_CATEGORY_IDS`` exactly (verified
        against their ``id2label``). Name-based lookup is deliberately *not*
        used: their names carry VOC synonyms ("motorbike", "aeroplane",
        "sofa") that do not appear in COCO annotation files.
        """
        return COCO80_CATEGORY_IDS
