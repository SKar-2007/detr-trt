from __future__ import annotations

from pathlib import Path

import numpy as np

from detr_trt.adapters.base import (
    BaseDetectorAdapter,
    ModelSpec,
    coco_sparse_label_names,
    decode_detr_outputs,
    sigmoid,
)

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover - exercised on CPU-only installs
    raise ModuleNotFoundError(
        'The RF-DETR adapter needs PyTorch. Install it with: pip install "detr-trt[rfdetr]"'
    ) from exc

RFDETR_VARIANTS = {
    "rfdetr-n": ("RFDETRNano", 384),
    "rfdetr-s": ("RFDETRSmall", 512),
    "rfdetr-m": ("RFDETRMedium", 576),
    "rfdetr-l": ("RFDETRLarge", 704),
}


class RFDETRAdapter(BaseDetectorAdapter):
    def __init__(self, variant: str = "rfdetr-n"):
        if variant not in RFDETR_VARIANTS:
            raise ValueError(f"Unsupported variant: {variant}. Choose from {list(RFDETR_VARIANTS)}")
        self.variant = variant
        cls_name, self.resolution = RFDETR_VARIANTS[variant]
        try:
            import rfdetr
        except ModuleNotFoundError as exc:  # pragma: no cover - depends on install
            raise ModuleNotFoundError(
                'RF-DETR support needs the rfdetr package: pip install "detr-trt[rfdetr]"'
            ) from exc

        self.wrapper = getattr(rfdetr, cls_name)()

    def spec(self) -> ModelSpec:
        return ModelSpec(
            name=self.variant,
            input_name="input",
            input_height=self.resolution,
            input_width=self.resolution,
            output_names=("dets", "labels"),
            boxes_key="dets",
            logits_key="labels",
            box_format="cxcywh",
        )

    def coco_category_ids(self) -> tuple[int, ...]:
        """RF-DETR COCO heads are *not* contiguous — label index = COCO id.

        The head has 91 logit slots and the argmax over them is already the
        sparse COCO category id (verified against ``rfdetr``'s own predict on
        a real COCO image: slot 17 -> "cat", slot 75 -> "remote", and the
        official code does ``COCO_CLASSES.get(int(class_id))`` directly).
        So the label -> category-id map is the identity over 0..90; slot 0
        and the id gaps are background slots that never match ground truth.
        Returning the contiguous COCO80 table here would map cat(17) to
        sheep(19) — a silent mAP corruption.
        """
        return tuple(range(91))

    def label_names(self) -> tuple[str, ...]:
        """Display names indexed by model label (label == COCO category id)."""
        return coco_sparse_label_names(90)

    def export_onnx(self, output_dir: Path, dynamic_batch: bool = True) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        before = {p.resolve() for p in output_dir.glob("*.onnx")}
        self.wrapper.export(
            output_dir=str(output_dir),
            format="onnx",
            dynamic_batch=dynamic_batch,
            opset_version=17,
        )
        produced = [p for p in output_dir.glob("*.onnx") if p.resolve() not in before]
        if not produced:
            # Export may have overwritten an existing file in place.
            produced = sorted(output_dir.glob("*.onnx"), key=lambda p: p.stat().st_mtime)
        if not produced:
            raise FileNotFoundError(f"No ONNX file produced in {output_dir}")
        return max(produced, key=lambda p: p.stat().st_mtime)

    def _torch_model(self):
        """Return the underlying nn.Module across rfdetr wrapper layouts."""
        inner = getattr(self.wrapper, "model", None)
        if inner is None:
            raise AttributeError(
                "rfdetr wrapper exposes no `.model` attribute; "
                "the rfdetr package layout changed and detr-trt needs an update."
            )
        if not hasattr(inner, "eval"):  # wrapper nests one more level: wrapper.model.model
            inner = getattr(inner, "model", None)
        if inner is None or not hasattr(inner, "eval"):
            raise AttributeError(
                "Could not locate the torch nn.Module inside the rfdetr wrapper "
                f"(type={type(self.wrapper).__name__})."
            )
        return inner.eval()

    @torch.no_grad()
    def run_pytorch(self, batch: np.ndarray, device: str | None = None) -> dict[str, np.ndarray]:
        model = self._torch_model()
        if device is not None:
            # rfdetr defers its first .to(device) until predict()/export(), so
            # on a GPU box the model sits on CUDA while an ONNX Runtime wheel
            # may only have CPUExecutionProvider. Parity passes an explicit
            # device to keep both backends on the same hardware.
            model.to(device)
        model_device = next(model.parameters()).device
        tensor = torch.from_numpy(batch).to(model_device)
        out = model(tensor)
        if isinstance(out, dict):  # rfdetr returns a dict; some forks return a dataclass
            boxes, logits = out["pred_boxes"], out["pred_logits"]
        else:  # pragma: no cover - depends on rfdetr version
            boxes, logits = out.pred_boxes, out.pred_logits
        return {
            "dets": boxes.detach().cpu().numpy(),
            "labels": logits.detach().cpu().numpy(),
        }

    def postprocess(
        self, outputs: dict[str, np.ndarray], image_sizes: list[tuple[int, int]]
    ) -> list[dict[str, np.ndarray]]:
        """Decode raw model outputs into per-image {boxes_xyxy, scores, labels}.

        RF-DETR emits normalized ``cxcywh`` boxes and raw logits; scores are
        obtained with a sigmoid (matching ``RFDETR.predict``).
        """
        spec = self.spec()
        boxes = outputs[spec.boxes_key]  # (N, Q, 4)
        logits = outputs[spec.logits_key]  # (N, Q, C)
        scores = sigmoid(logits)
        return decode_detr_outputs(
            boxes=boxes,
            scores=scores,
            image_sizes=image_sizes,
            box_format=spec.box_format,
        )
