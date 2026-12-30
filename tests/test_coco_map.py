"""Single-artifact COCO mAP evaluator tests.

Uses a synthetic COCO dataset (4 tiny images + perfect predictions) so the full
``evaluate_dataset -> pycocotools`` path is exercised without downloading COCO.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from detr_trt.adapters.base import BaseDetectorAdapter, ModelSpec
from detr_trt.eval.coco_map import (
    check_image_frames,
    detections_to_coco_results,
    evaluate_dataset,
    locate_coco,
    resolve_category_ids,
    run_coco_eval,
)

pycocotools = pytest.importorskip("pycocotools", reason="eval extra not installed")


class FixedBoxAdapter(BaseDetectorAdapter):
    """Adapter that always predicts one box matching the synthetic ground truth."""

    def spec(self) -> ModelSpec:
        return ModelSpec(
            name="fixed",
            input_name="input",
            input_height=32,
            input_width=32,
            output_names=("dets", "labels"),
        )

    def export_onnx(self, output_dir: Path, dynamic_batch: bool = True) -> Path:
        raise NotImplementedError

    def run_pytorch(self, batch: np.ndarray, device: str | None = None) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def class_labels(self) -> tuple[str, ...]:
        return ("person",)

    def postprocess(
        self, outputs: dict[str, np.ndarray], image_sizes: list[tuple[int, int]]
    ) -> list[dict[str, np.ndarray]]:
        out = []
        for (w, h) in image_sizes:
            # Ground-truth box is [10, 10, 50, 50] xyxy in a 100x100 image.
            out.append(
                {
                    "boxes": np.array([[10.0, 10.0, 50.0, 50.0]]),
                    "scores": np.array([0.95]),
                    "labels": np.array([0]),  # contiguous class index
                }
            )
        return out


@pytest.fixture
def tiny_coco(tmp_path: Path) -> tuple[Path, Path]:
    image_dir = tmp_path / "val2017"
    ann_dir = tmp_path / "annotations"
    image_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    images, annotations = [], []
    for i in range(4):
        Image.new("RGB", (100, 100), (20 * i, 40, 60)).save(image_dir / f"{i:012d}.jpg")
        images.append({"id": i, "file_name": f"{i:012d}.jpg", "width": 100, "height": 100})
        annotations.append(
            {
                "id": i + 1,
                "image_id": i,
                "category_id": 1,
                "bbox": [10.0, 10.0, 40.0, 40.0],
                "area": 1600.0,
                "iscrowd": 0,
            }
        )
    gt = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}],
    }
    ann_file = ann_dir / "instances_val2017.json"
    ann_file.write_text(json.dumps(gt))
    return image_dir, ann_file


def _predict(batch: np.ndarray) -> dict[str, np.ndarray]:
    n = batch.shape[0]
    return {"dets": np.zeros((n, 1, 4), dtype=np.float32)}


def test_locate_coco_finds_standard_layout(tmp_path: Path, tiny_coco):
    image_dir, _ = tiny_coco
    found_images, found_ann = locate_coco(tmp_path)
    assert found_images == image_dir
    assert found_ann.name == "instances_val2017.json"


def test_locate_coco_missing_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Could not locate"):
        locate_coco(tmp_path / "nothing")


def test_resolve_category_ids_from_names(tiny_coco):
    _, ann = tiny_coco
    assert resolve_category_ids(ann, class_labels=("person",)) == (1,)
    with pytest.raises(ValueError, match="does not match any COCO category"):
        resolve_category_ids(ann, class_labels=("spaceship",))


def test_resolve_category_ids_prefers_explicit_map(tiny_coco):
    _, ann = tiny_coco
    assert resolve_category_ids(ann, coco_ids=(7, 8)) == (7, 8)


def test_resolve_category_ids_requires_some_mapping(tiny_coco):
    _, ann = tiny_coco
    with pytest.raises(ValueError, match="neither"):
        resolve_category_ids(ann)


def test_detections_to_coco_results_format():
    det = [
        {
            "boxes": np.array([[10.0, 20.0, 40.0, 60.0]]),  # xyxy
            "scores": np.array([0.87]),
            "labels": np.array([3]),
        }
    ]
    results = detections_to_coco_results(det, image_ids=[42])
    assert results == [
        {"image_id": 42, "category_id": 3, "bbox": [10.0, 20.0, 30.0, 40.0], "score": 0.87}
    ]


def test_run_coco_eval_perfect_predictions(tiny_coco):
    _, ann = tiny_coco
    predictions = [
        {
            "image_id": i,
            "category_id": 1,
            "bbox": [10.0, 10.0, 40.0, 40.0],
            "score": 0.99,
        }
        for i in range(4)
    ]
    stats = run_coco_eval(ann, predictions)
    assert stats["AP"] == pytest.approx(1.0, abs=1e-6)
    assert stats["AP50"] == pytest.approx(1.0, abs=1e-6)


def test_run_coco_eval_empty_predictions_returns_zeros(tiny_coco):
    _, ann = tiny_coco
    stats = run_coco_eval(ann, [])
    assert stats["AP"] == 0.0


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_evaluate_dataset_end_to_end(tiny_coco, batch_size: int):
    image_dir, ann = tiny_coco
    result = evaluate_dataset(
        FixedBoxAdapter(),
        _predict,
        image_dir=image_dir,
        annotation_file=ann,
        batch_size=batch_size,
    )
    assert result.num_images == 4
    assert result.batch_size == batch_size
    assert result.AP == pytest.approx(1.0, abs=1e-6)
    assert result.AP50 == pytest.approx(1.0, abs=1e-6)
    assert result.extra["predictions"] == 4
    assert result.seconds > 0


def test_evaluate_dataset_rejects_frame_mismatch(tiny_coco):
    """Image files that disagree with their annotation record must fail, not score.

    A resized mirror, or train images paired with val annotations, turns every
    box into a miss: the evaluator would return a plausible-looking near-zero
    AP that reads like a model or precision bug. It has to say what is wrong.
    """
    image_dir, ann = tiny_coco
    Image.new("RGB", (50, 50), (10, 20, 30)).save(image_dir / "000000000000.jpg")
    with pytest.raises(ValueError, match="frame mismatch"):
        evaluate_dataset(
            FixedBoxAdapter(),
            _predict,
            image_dir=image_dir,
            annotation_file=ann,
            batch_size=4,
        )


def test_check_image_frames_skips_records_without_dimensions():
    """Annotations without declared width/height have nothing to compare."""
    check_image_frames(
        [{"file_name": "x.jpg"}],
        [(1, 1)],
        Path("/images"),
        Path("/ann/instances_val2017.json"),
    )


def test_run_coco_eval_scores_only_the_images_it_was_given(tiny_coco):
    """Unrun images must not count as zero-recall misses.

    ``COCOeval`` defaults to every image in the annotation file, so scoring a
    ``max_images`` subset against the whole file divides AP/AR by the coverage
    factor — measured at exactly 10x on COCO val2017 (0.0223 vs 0.2308 for
    identical perfect predictions).
    """
    _, ann = tiny_coco
    preds = [{"image_id": 0, "category_id": 1, "bbox": [10.0, 10.0, 40.0, 40.0], "score": 0.95}]
    subset = run_coco_eval(ann, preds, img_ids=[0])
    assert subset["AP"] == pytest.approx(1.0, abs=1e-6)
    assert subset["AR100"] == pytest.approx(1.0, abs=1e-6)

    # Same predictions, old behaviour: the three images that never ran are
    # scored as misses, so recall tops out at 1/4 and AP collapses below it.
    whole = run_coco_eval(ann, preds, img_ids=[0, 1, 2, 3])
    assert whole["AR100"] == pytest.approx(0.25, abs=1e-6)
    assert whole["AP"] < subset["AP"]


def test_evaluate_dataset_max_images_subset_scores_only_what_ran(tiny_coco):
    """``max_images=1`` must still report a real AP for the image it ran."""
    image_dir, ann = tiny_coco
    result = evaluate_dataset(
        FixedBoxAdapter(),
        _predict,
        image_dir=image_dir,
        annotation_file=ann,
        batch_size=1,
        max_images=1,
    )
    assert result.num_images == 1
    assert result.AP == pytest.approx(1.0, abs=1e-6)
    assert result.AR100 == pytest.approx(1.0, abs=1e-6)


class SparseLabelAdapter(BaseDetectorAdapter):
    """RF-DETR-style adapter: model label index IS the COCO category id.

    Deliberately exposes *no* ``class_labels()`` so the evaluator must use the
    adapter's ``coco_category_ids()`` declaration (the identity over 0..90).
    """

    def spec(self) -> ModelSpec:
        return ModelSpec(
            name="sparse",
            input_name="input",
            input_height=32,
            input_width=32,
            output_names=("dets", "labels"),
        )

    def export_onnx(self, output_dir: Path, dynamic_batch: bool = True) -> Path:
        raise NotImplementedError

    def run_pytorch(self, batch: np.ndarray, device: str | None = None) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def coco_category_ids(self) -> tuple[int, ...]:
        return tuple(range(91))

    def postprocess(
        self, outputs: dict[str, np.ndarray], image_sizes: list[tuple[int, int]]
    ) -> list[dict[str, np.ndarray]]:
        out = []
        for (w, h) in image_sizes:
            out.append(
                {
                    "boxes": np.array([[10.0, 10.0, 50.0, 50.0]]),
                    "scores": np.array([0.95]),
                    # Raw argmax over a 91-slot COCO head: 17 == "cat".
                    "labels": np.array([17]),
                }
            )
        return out


@pytest.fixture
def cat_coco(tmp_path: Path) -> tuple[Path, Path]:
    """One 100x100 image with a single ground-truth 'cat' (COCO id 17)."""
    image_dir = tmp_path / "val2017"
    ann_dir = tmp_path / "annotations"
    image_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    Image.new("RGB", (100, 100), (90, 70, 60)).save(image_dir / "000000000001.jpg")
    gt = {
        "images": [
            {"id": 1, "file_name": "000000000001.jpg", "width": 100, "height": 100}
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 17,
                "bbox": [10.0, 10.0, 40.0, 40.0],
                "area": 1600.0,
                "iscrowd": 0,
            }
        ],
        "categories": [{"id": 17, "name": "cat"}],
    }
    ann_file = ann_dir / "instances_val2017.json"
    ann_file.write_text(json.dumps(gt))
    return image_dir, ann_file


def test_sparse_labels_map_to_same_category_id(cat_coco):
    """Regression: RF-DETR label 17 must stay category 17 (cat), not COCO80[17]=19.

    The adapter declares its label space via coco_category_ids(); the evaluator
    must use that map and not remap through the contiguous COCO-80 table.
    """
    image_dir, ann = cat_coco
    result = evaluate_dataset(
        SparseLabelAdapter(),
        _predict,
        image_dir=image_dir,
        annotation_file=ann,
        batch_size=1,
    )
    # A wrong map (label 17 -> 19) would leave the only category without any
    # detection, so AP could never be perfect.
    assert result.AP == pytest.approx(1.0, abs=1e-6)
    assert result.AP50 == pytest.approx(1.0, abs=1e-6)
    assert result.extra["predictions"] == 1


def test_resolve_category_ids_explicit_map_wins_over_names(tiny_coco):
    """coco_ids must beat class_labels: it declares the actual label space."""
    _, ann = tiny_coco
    assert resolve_category_ids(
        ann, class_labels=("person",), coco_ids=tuple(range(91))
    ) == tuple(range(91))
