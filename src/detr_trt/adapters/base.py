from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ModelSpec:
    name: str
    input_name: str
    input_height: int
    input_width: int
    output_names: tuple[str, ...]
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    # Output tensor names + geometry, used by eval/coco_map.py to decode any adapter.
    boxes_key: str = "dets"
    logits_key: str = "labels"
    box_format: str = "cxcywh"  # normalized to [0, 1] relative to the model input frame


class BaseDetectorAdapter(ABC):
    """Plugin contract for any Apache-2.0 DETR detector family."""

    @abstractmethod
    def spec(self) -> ModelSpec: ...

    @abstractmethod
    def export_onnx(self, output_dir: Path, dynamic_batch: bool = True) -> Path: ...

    @abstractmethod
    def run_pytorch(self, batch: np.ndarray, device: str | None = None) -> dict[str, np.ndarray]:
        """Run eager PyTorch on ``device`` (``None`` keeps the model where it is).

        ``device`` exists so parity checks can pin *both* backends to one
        device. Comparing a CUDA-eager reference against a CPU-only ONNX
        Runtime session mixes fp32 accumulation orders across devices: that
        noise alone measured 4.4e-3 conf max diff on a T4 where the same
        comparison on a single device measured 9.1e-5 — larger than ``atol``.
        """

    @abstractmethod
    def postprocess(
        self, outputs: dict[str, np.ndarray], image_sizes: list[tuple[int, int]]
    ) -> list[dict[str, np.ndarray]]:
        """Decode raw model outputs into per-image detections.

        Args:
            outputs: raw tensors from any backend (PyTorch / ONNX Runtime / TensorRT).
            image_sizes: per-image ``(width, height)`` of the *original* images.

        Returns:
            One dict per image with ``boxes`` (N, 4) in original-image ``xyxy``
            pixels, ``scores`` (N,), and ``labels`` (N,) **contiguous class
            indices** (the COCO id mapping is applied later by the evaluator).
        """

    def preprocess(self, images: list[Image.Image]) -> np.ndarray:
        """PIL bilinear resize + ImageNet normalization.

        Same geometry and normalization as ``rfdetr``'s own ``predict`` (which
        resizes with antialias-free torch bilinear). PIL's downscale filter
        antialiases where torch does not — a per-pixel difference that leaves
        detections intact: top detections agree with ``rfdetr.predict`` on COCO
        images to ~0.01 in score and ~1 px in box edge.
        """
        s = self.spec()
        mean = np.array(s.mean, dtype=np.float32).reshape(3, 1, 1)
        std = np.array(s.std, dtype=np.float32).reshape(3, 1, 1)
        arrays = []
        for img in images:
            resized = img.convert("RGB").resize((s.input_width, s.input_height), Image.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            arr = arr.transpose(2, 0, 1)  # HWC -> CHW
            arrays.append((arr - mean) / std)
        return np.stack(arrays, axis=0)  # NCHW


def synthetic_batch(spec: ModelSpec, n: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic synthetic inputs placed in the model's own input range.

    Uniform "pixels" pushed through ``spec``'s normalization land where real
    preprocessed images do (roughly [-2.1, 2.6] for ImageNet stats). That
    matters for parity: raw ``standard_normal`` noise is out of distribution,
    inflates activations (and therefore the fp32 error margin) and rarely
    produces confident detections — the queries mAP is actually decided on.
    """
    pixels = rng.uniform(0.0, 1.0, (n, 3, spec.input_height, spec.input_width))
    mean = np.array(spec.mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(spec.std, dtype=np.float32).reshape(1, 3, 1, 1)
    return ((pixels - mean) / std).astype(np.float32)


# COCO 80-class contiguous index -> COCO category id (the standard gap-y map).
COCO80_CATEGORY_IDS: tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
)

# Names in the same contiguous order as COCO80_CATEGORY_IDS.
COCO80_LABELS: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

# COCO category id -> name (sparse: only the 80 thing classes exist).
COCO_ID_TO_NAME: dict[int, str] = dict(
    zip(COCO80_CATEGORY_IDS, COCO80_LABELS, strict=True)
)


def coco_sparse_label_names(max_coco_id: int = 90) -> tuple[str, ...]:
    """Display names for models whose *label index is the COCO category id*.

    RF-DETR's COCO-pretrained heads have 91 logit slots where slot ``i`` is
    predicted as category id ``i`` (verified against ``rfdetr``'s own predict:
    slot 17 = cat, slot 75 = remote). The returned tuple is indexed by that
    slot: real categories carry their name, slot 0 and the unused id gaps
    (12, 26, 29, ...) carry ``""``.
    """
    names = [""] * (max_coco_id + 1)
    for cid, name in COCO_ID_TO_NAME.items():
        if cid <= max_coco_id:
            names[cid] = name
    return tuple(names)


def category_ids_from_names(labels: tuple[str, ...] | list[str]) -> tuple[int, ...] | None:
    """Map contiguous class labels onto COCO category ids by name.

    Returns None when any label is not a known COCO class (the caller should
    then fall back to resolving names against the ground-truth annotation file).
    """
    lookup = {name: cid for name, cid in zip(COCO80_LABELS, COCO80_CATEGORY_IDS, strict=True)}
    out: list[int] = []
    for label in labels:
        cid = lookup.get(str(label).strip().lower())
        if cid is None:
            return None
        out.append(cid)
    return tuple(out)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically safe sigmoid used to turn DETR logits into class scores."""
    x = np.clip(x.astype(np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def decode_detr_outputs(
    boxes: np.ndarray,
    scores: np.ndarray,
    image_sizes: list[tuple[int, int]],
    box_format: str = "cxcywh",
    topk: int = 300,
) -> list[dict[str, np.ndarray]]:
    """Shared DETR-style decoding used by every adapter's ``postprocess``.

    Args:
        boxes: (N, Q, 4) boxes normalized to [0, 1] in the model input frame.
        scores: (N, Q, C) class probabilities (already sigmoid-ed).
        image_sizes: per-image ``(width, height)`` of the *original* images.
        box_format: ``"cxcywh"`` or ``"xyxy"``.
        topk: max detections kept per image (DETR convention: 300).

    Returns:
        One dict per image with ``boxes`` (xyxy pixels), ``scores``, and
        ``labels`` in the model's *own label space* (contiguous indices for
        D-FINE-style heads, COCO category ids directly for RF-DETR). The
        adapter declares that space via ``coco_category_ids()`` /
        ``class_labels()``; dataset-specific id mapping happens exactly once
        in ``eval/coco_map.py``.
    """
    n, q, c = scores.shape
    if len(image_sizes) != n:
        raise ValueError(f"Expected {n} image sizes, got {len(image_sizes)}")
    cls_idx = scores.argmax(axis=-1)  # (N, Q)
    best = scores[np.arange(n)[:, None], np.arange(q)[None, :], cls_idx]  # (N, Q)

    results: list[dict[str, np.ndarray]] = []
    for i, (w, h) in enumerate(image_sizes):
        order = np.argsort(-best[i], kind="stable")
        sel = order[: min(topk, q)]
        b = boxes[i][sel].astype(np.float64).copy()
        if box_format == "cxcywh":
            # Copy the columns: they are views into `b`, and we overwrite `b` below.
            cx, cy, bw, bh = (b[:, i].copy() for i in range(4))
            b[:, 0] = cx - bw / 2.0
            b[:, 1] = cy - bh / 2.0
            b[:, 2] = cx + bw / 2.0
            b[:, 3] = cy + bh / 2.0
        elif box_format != "xyxy":
            raise ValueError(f"Unknown box_format: {box_format}")
        # Normalized coords span the whole (square-resized) input frame, which maps
        # linearly onto the original image -> scale by the original size.
        b[:, [0, 2]] *= w
        b[:, [1, 3]] *= h
        results.append(
            {
                "boxes": b,
                "scores": best[i][sel].astype(np.float64),
                "labels": cls_idx[i][sel].astype(np.int64),
            }
        )
    return results
