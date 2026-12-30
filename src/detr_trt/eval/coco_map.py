"""Single-artifact COCO mAP evaluation.

The point of this module: accuracy and latency are measured on the **same**
compiled artifact. Reporting PyTorch FP32 mAP next to a TensorRT FP16 latency
number is the single most common way benchmark tables become misleading.

Works with any backend that exposes ``predict(batch: np.ndarray) -> dict[str, np.ndarray]``
(PyTorch, ONNX Runtime, or a TensorRT engine through ``TRTRunner.infer_numpy``).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:  # pragma: no cover
    from detr_trt.adapters.base import BaseDetectorAdapter

__all__ = [
    "CocoEvalResult",
    "check_image_frames",
    "detections_to_coco_results",
    "evaluate_dataset",
    "locate_coco",
    "resolve_category_ids",
    "run_coco_eval",
]

PredictFn = Callable[[np.ndarray], dict[str, Any]]


@dataclass
class CocoEvalResult:
    """COCO AP/AR summary plus run metadata."""

    AP: float = 0.0
    AP50: float = 0.0
    AP75: float = 0.0
    APs: float = 0.0
    APm: float = 0.0
    APl: float = 0.0
    AR1: float = 0.0
    AR10: float = 0.0
    AR100: float = 0.0
    num_images: int = 0
    batch_size: int = 1
    seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> dict[str, float]:
        return {
            "AP": self.AP,
            "AP50": self.AP50,
            "AP75": self.AP75,
            "AR100": self.AR100,
        }


def locate_coco(coco_root: Path) -> tuple[Path, Path]:
    """Find ``(image_dir, annotation_file)`` under a COCO root or a val2017 dir."""
    root = Path(coco_root)
    candidates = [
        (root / "val2017", root / "annotations" / "instances_val2017.json"),
        (root, root / "annotations" / "instances_val2017.json"),
        (root.parent / "val2017", root / "instances_val2017.json"),
        (root, root / "instances_val2017.json"),
    ]
    for image_dir, ann in candidates:
        if ann.is_file() and image_dir.is_dir():
            return image_dir, ann
    raise FileNotFoundError(
        f"Could not locate COCO val2017 images + instances_val2017.json under {root}. "
        "Expected layout: <root>/val2017/*.jpg and <root>/annotations/instances_val2017.json"
    )


def resolve_category_ids(
    annotation_file: Path,
    class_labels: tuple[str, ...] | list[str] | None = None,
    coco_ids: tuple[int, ...] | list[int] | None = None,
) -> tuple[int, ...]:
    """Decide the model-label -> COCO category-id mapping.

    Priority:
      1. an explicit ``coco_ids`` map from the adapter — it declares the
         adapter's label space, which is authoritative (RF-DETR returns the
         identity over 0..90 because its labels *are* COCO ids; D-FINE
         returns the standard COCO-80 order),
      2. class *names* resolved against the ground-truth category names,
      3. hard failure (an identity map would silently corrupt mAP for
         adapters that predict contiguous indices).
    """
    if coco_ids is not None:
        return tuple(int(c) for c in coco_ids)
    if not class_labels:
        raise ValueError(
            "Cannot map model classes to COCO category ids: the adapter exposes "
            "neither coco_category_ids() nor class_labels()."
        )
    with open(annotation_file, encoding="utf-8") as f:
        gt = json.load(f)
    name_to_id = {str(c["name"]).strip().lower(): int(c["id"]) for c in gt["categories"]}
    out: list[int] = []
    for label in class_labels:
        cid = name_to_id.get(str(label).strip().lower())
        if cid is None:
            raise ValueError(
                f"Class label '{label}' does not match any COCO category name in "
                f"{annotation_file}. Provide a custom mapping before evaluating."
            )
        out.append(cid)
    return tuple(out)


def detections_to_coco_results(
    detections: list[dict[str, np.ndarray]],
    image_ids: list[int],
    max_dets: int = 300,
) -> list[dict[str, Any]]:
    """Convert decoded detections into the COCO results JSON schema."""
    results: list[dict[str, Any]] = []
    for det, image_id in zip(detections, image_ids, strict=True):
        boxes = np.asarray(det["boxes"], dtype=np.float64)[:max_dets]
        scores = np.asarray(det["scores"], dtype=np.float64)[:max_dets]
        labels = np.asarray(det["labels"], dtype=np.int64)[:max_dets]
        for (x0, y0, x1, y1), score, label in zip(boxes, scores, labels, strict=True):
            results.append(
                {
                    "image_id": int(image_id),
                    "category_id": int(label),
                    "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                    "score": float(score),
                }
            )
    return results


def run_coco_eval(
    annotation_file: Path,
    predictions: list[dict[str, Any]],
    max_dets: int = 300,
    img_ids: list[int] | None = None,
) -> dict[str, float]:
    """Score COCO-format predictions with ``pycocotools.cocoeval``.

    Args:
        annotation_file: ground-truth COCO instances JSON.
        predictions: COCO-format result dicts.
        max_dets: third ``params.maxDets`` entry (DETR convention: 300).
        img_ids: images the caller actually ran. ``COCOeval`` defaults to *every*
            image in the annotation file, so scoring a ``max_images=500`` subset
            without this would charge the 4500 never-run images zero recall and
            divide AP/AR by ~10 — measured at exactly 10x on COCO val2017
            (0.0223 vs 0.2308 for identical perfect predictions). Defaults to
            the image ids present in ``predictions``.
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            'COCO evaluation needs pycocotools: pip install "detr-trt[eval]"'
        ) from exc

    if not predictions:
        return {k: 0.0 for k in ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100")}

    coco_gt = COCO(str(annotation_file))
    coco_dt = coco_gt.loadRes(predictions)
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.params.maxDets = [1, 10, int(max_dets)]
    # Score only what ran (see docstring): without this a subset run is
    # penalised for every image in the annotation file it never predicted on.
    if img_ids is None:
        img_ids = [int(p["image_id"]) for p in predictions]
    ev.params.imgIds = sorted({int(i) for i in img_ids})
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    keys = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100")
    stats = [float(v) for v in ev.stats[: len(keys)]]

    # pycocotools computes the headline AP with a hardcoded maxDets=100 lookup;
    # when params.maxDets has no 100 entry (DETR convention is 300) that stat
    # comes back as -1 — which is why the raw table printed above shows
    # "maxDets=100 = -1.000". Recompute it against maxDets[2] so the number
    # is real, and say so, because the printed line is otherwise convincing.
    if stats[0] < 0 and int(max_dets) != 100:
        precision = ev.eval["precision"][:, :, :, 0, 2]  # IoU x R x class, area=all, maxDets[2]
        valid = precision[precision > -1]
        stats[0] = float(valid.mean()) if valid.size else -1.0
        print(
            f"[detr-trt] The raw 'maxDets=100 = -1.000' line above is a pycocotools "
            f"lookup quirk (params.maxDets=[1, 10, {max_dets}] has no 100 entry); "
            f"headline AP is recomputed at maxDets={max_dets} = {stats[0]:.4f}."
        )
    return dict(zip(keys, stats, strict=True))


def check_image_frames(
    images: list[dict[str, Any]],
    sizes: list[tuple[int, int]],
    image_dir: Path,
    annotation_file: Path,
) -> None:
    """Fail loudly when image files disagree with their annotation records.

    Predictions are scored in the *image's* coordinate frame while ground truth
    lives in the *annotation's* frame. If the two come from different sources —
    a resized mirror, or train2017 images paired with instances_val2017.json —
    every box misses, mAP collapses to ~0, and the number reads like a model or
    precision bug instead of the dataset problem it is. Checked here because a
    near-zero AP that is allowed to score is indistinguishable from a real one.
    """
    for im, size in zip(images, sizes, strict=True):
        want = im.get("width"), im.get("height")
        if None in want:
            continue  # annotation records without declared dimensions: nothing to compare
        if (int(want[0]), int(want[1])) != size:
            raise ValueError(
                f"COCO image/annotation frame mismatch: {annotation_file.name} records "
                f"{im['file_name']} as {want[0]}x{want[1]}, but the file in {image_dir} "
                f"is {size[0]}x{size[1]}. The images and the annotation file come from "
                "different sources (a resized mirror, or a different split/year), so "
                "every box would be scored against the wrong frame and mAP would "
                "collapse to ~0. Attach COCO val2017 images and "
                "instances_val2017.json from the same dataset."
            )


def _as_numpy(outputs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Accept torch tensors or NumPy arrays from any backend."""
    out: dict[str, np.ndarray] = {}
    for key, value in outputs.items():
        if hasattr(value, "detach"):
            out[key] = value.detach().cpu().numpy()
        else:
            out[key] = np.asarray(value)
    return out


def evaluate_dataset(
    adapter: BaseDetectorAdapter,
    predict_fn: PredictFn,
    image_dir: Path,
    annotation_file: Path,
    batch_size: int = 1,
    max_images: int | None = None,
    topk: int = 300,
    progress: Callable[[int, int], None] | None = None,
) -> CocoEvalResult:
    """Run a backend over a COCO-style dataset and score it with pycocotools.

    Args:
        adapter: provides preprocessing (``preprocess``) and decoding (``postprocess``).
        predict_fn: backend callable, e.g. ``TRTRunner.infer_numpy`` or ``OnnxRunner.infer``.
        image_dir: directory containing the images referenced by ``annotation_file``.
        annotation_file: COCO instances JSON (ground truth).
        batch_size: images per inference call (1, 4, 8, ...).
        max_images: optional cap for smoke tests.
        topk: max detections per image (DETR convention: 300).
        progress: optional ``callback(done, total)``.
    """
    image_dir = Path(image_dir)
    annotation_file = Path(annotation_file)
    with open(annotation_file, encoding="utf-8") as f:
        gt = json.load(f)
    images = sorted(gt["images"], key=lambda im: int(im["id"]))
    if max_images is not None:
        images = images[:max_images]

    class_labels = None
    if hasattr(adapter, "class_labels"):
        class_labels = adapter.class_labels()
    coco_ids = None
    if hasattr(adapter, "coco_category_ids"):
        coco_ids = adapter.coco_category_ids()
    # The adapter's explicit label -> id map wins: it declares the model's
    # label space (RF-DETR labels are COCO ids already; D-FINE labels are
    # contiguous). Name resolution is the fallback for adapters that only
    # expose class names.
    category_ids = resolve_category_ids(
        annotation_file,
        class_labels=class_labels if coco_ids is None else None,
        coco_ids=coco_ids,
    )

    predictions: list[dict[str, Any]] = []
    started = time.perf_counter()
    total = len(images)
    dropped_no_object = 0
    for start in range(0, total, batch_size):
        chunk = images[start : start + batch_size]
        pil_images = [Image.open(image_dir / im["file_name"]).convert("RGB") for im in chunk]
        sizes = [img.size for img in pil_images]  # (width, height)
        check_image_frames(chunk, sizes, image_dir, annotation_file)
        batch = adapter.preprocess(pil_images)
        outputs = _as_numpy(predict_fn(batch))
        detections = adapter.postprocess(outputs, sizes)

        # Map labels to COCO category ids exactly once, here, using the
        # adapter-declared label space. Labels beyond the mapping are
        # background/no-object slots and get dropped.
        det: list[dict[str, np.ndarray]] = []
        for d in detections:
            labels = np.asarray(d["labels"], dtype=np.int64)
            keep = labels < len(category_ids)
            if not keep.all():
                dropped_no_object += int((~keep).sum())
                d = {
                    k: (np.asarray(v)[keep] if isinstance(v, np.ndarray) else v)
                    for k, v in d.items()
                }
                labels = labels[keep]
            mapped = np.asarray([category_ids[int(i)] for i in labels], dtype=np.int64)
            det.append({**d, "labels": mapped})
        predictions.extend(
            detections_to_coco_results(det, [int(im["id"]) for im in chunk], max_dets=topk)
        )
        if progress is not None:
            progress(min(start + batch_size, total), total)

    elapsed = time.perf_counter() - started
    if dropped_no_object:
        print(f"[detr-trt] Dropped {dropped_no_object} no-object-class detections.")
    # Hand the evaluator exactly the images that ran — including any that
    # produced zero detections — so a max_images subset is scored on its own
    # terms instead of against every image in the annotation file.
    stats = run_coco_eval(
        annotation_file,
        predictions,
        max_dets=topk,
        img_ids=[int(im["id"]) for im in images],
    )
    return CocoEvalResult(
        num_images=total,
        batch_size=batch_size,
        seconds=elapsed,
        extra={"predictions": len(predictions)},
        **stats,
    )
