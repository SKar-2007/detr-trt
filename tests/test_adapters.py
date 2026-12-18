"""Adapter contract tests: preprocessing, registry, DETR decoding."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from PIL import Image

from detr_trt.adapters import available_models, extra_for, get_adapter
from detr_trt.adapters.base import (
    COCO80_CATEGORY_IDS,
    COCO80_LABELS,
    COCO_ID_TO_NAME,
    category_ids_from_names,
    coco_sparse_label_names,
    decode_detr_outputs,
    sigmoid,
)

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
RFDETR_AVAILABLE = importlib.util.find_spec("rfdetr") is not None


# --------------------------------------------------------------------- registry
def test_available_models_cover_both_families():
    models = available_models()
    assert "rfdetr-n" in models and "dfine-s" in models
    assert all("-" in m for m in models)


def test_extra_for_maps_to_pyproject_groups():
    assert extra_for("rfdetr-n") == "rfdetr"
    assert extra_for("dfine-m") == "dfine"
    with pytest.raises(ValueError, match="Unknown model"):
        extra_for("yolo-v8")


def test_unknown_model_raises_value_error():
    with pytest.raises(ValueError, match="Unknown model"):
        get_adapter("doesnot-exist")


@pytest.mark.skipif(RFDETR_AVAILABLE, reason="rfdetr installed; import succeeds")
def test_missing_extra_raises_helpful_import_error():
    with pytest.raises(ImportError, match=r"detr-trt\[rfdetr\]"):
        get_adapter("rfdetr-n")


@pytest.mark.skipif(TORCH_AVAILABLE, reason="torch installed; import succeeds")
def test_dfine_without_torch_mentions_extra():
    with pytest.raises(ImportError, match=r"detr-trt\[dfine\]"):
        get_adapter("dfine-s")


# ----------------------------------------------------------------- preprocessing
def test_preprocess_shape_and_dtype(fake_adapter, solid_image):
    batch = fake_adapter.preprocess([solid_image, solid_image])
    assert batch.shape == (2, 3, 32, 32)
    assert batch.dtype == np.float32


def test_preprocess_normalizes_with_imagenet_stats(fake_adapter, solid_image):
    # Constant pixel (255, 128, 0) -> (1, 0.50196, 0) -> ImageNet normalization.
    (arr,) = fake_adapter.preprocess([solid_image])
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    expected = (np.array([1.0, 128 / 255, 0.0], dtype=np.float32) - mean) / std
    np.testing.assert_allclose(arr[:, 0, 0], expected, rtol=1e-5, atol=1e-6)
    # Channels are constant across the image.
    assert np.allclose(arr[0, 0], arr[0, 0, 0])


def test_preprocess_resizes_arbitrary_input(fake_adapter):
    img = Image.new("RGB", (123, 77), (10, 20, 30))
    batch = fake_adapter.preprocess([img])
    assert batch.shape == (1, 3, 32, 32)


# ---------------------------------------------------------------------- decoding
def test_decode_converts_cxcywh_to_xyxy_pixels():
    boxes = np.array([[[0.5, 0.5, 0.25, 0.5]]], dtype=np.float32)  # centered, half-height
    scores = np.full((1, 1, 3), 0.1, dtype=np.float32)
    scores[..., 2] = 0.9  # class 2 wins
    (det,) = decode_detr_outputs(boxes, scores, image_sizes=[(200, 100)], box_format="cxcywh")
    np.testing.assert_allclose(det["boxes"][0], [75.0, 25.0, 125.0, 75.0], atol=1e-5)
    assert det["labels"][0] == 2
    assert det["scores"][0] == pytest.approx(0.9)


def test_decode_keeps_topk_most_confident():
    q, c = 50, 4
    boxes = np.full((1, q, 4), 0.5, dtype=np.float32)
    scores = np.full((1, q, c), 0.01, dtype=np.float32)
    scores[0, 7, 1] = 0.99
    scores[0, 3, 2] = 0.5
    (det,) = decode_detr_outputs(boxes, scores, image_sizes=[(64, 64)], topk=2)
    assert len(det["boxes"]) == 2
    assert det["labels"][0] == 1
    assert det["labels"][1] == 2


def test_decode_rejects_bad_image_count():
    boxes = np.zeros((2, 4, 4), dtype=np.float32)
    scores = np.zeros((2, 4, 80), dtype=np.float32)
    with pytest.raises(ValueError, match="image sizes"):
        decode_detr_outputs(boxes, scores, image_sizes=[(10, 10)])


def test_decode_rejects_unknown_box_format():
    boxes = np.zeros((1, 4, 4), dtype=np.float32)
    scores = np.zeros((1, 4, 80), dtype=np.float32)
    with pytest.raises(ValueError, match="box_format"):
        decode_detr_outputs(boxes, scores, image_sizes=[(10, 10)], box_format="ltrb")


def test_sigmoid_is_bounded_and_monotonic():
    out = sigmoid(np.array([-1e9, 0.0, 1e9], dtype=np.float32))
    assert np.all(np.isfinite(out))
    assert out[0] == pytest.approx(0.0, abs=1e-6)
    assert out[1] == pytest.approx(0.5)
    assert out[2] == pytest.approx(1.0, abs=1e-6)


# -------------------------------------------------------------------- COCO id map
def test_coco80_tables_are_consistent():
    assert len(COCO80_CATEGORY_IDS) == 80
    assert len(COCO80_LABELS) == 80
    assert len(set(COCO80_CATEGORY_IDS)) == 80  # no duplicates
    assert len(set(COCO80_LABELS)) == 80


def test_category_ids_from_names():
    assert category_ids_from_names(["person", "dog"]) == (1, 18)
    assert category_ids_from_names(["Person", "DOG"]) == (1, 18)
    assert category_ids_from_names(["some_defect"]) is None


def test_coco80_name_at_slot_68_is_microwave():
    """Regression: slot 68 used to read 'microphone'; COCO has no microphone."""
    assert COCO80_LABELS[68] == "microwave"
    assert COCO_ID_TO_NAME[COCO80_CATEGORY_IDS[68]] == "microwave"
    # Every name must round-trip through the id -> name dict.
    assert [COCO_ID_TO_NAME[c] for c in COCO80_CATEGORY_IDS] == list(COCO80_LABELS)


def test_coco_sparse_label_names_indexed_by_category_id():
    names = coco_sparse_label_names(90)
    assert len(names) == 91
    assert names[17] == "cat"      # label == COCO id for RF-DETR heads
    assert names[75] == "remote"
    assert names[90] == "toothbrush"
    assert names[0] == ""          # background slot
    assert names[12] == ""         # unused COCO id gap


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_rfdetr_label_space_is_sparse_coco_ids():
    """RF-DETR's declared label space, verified against rfdetr's own predict.

    Constructing the adapter would download weights, so these unbound calls
    are used instead — neither method touches instance state.
    """
    from detr_trt.adapters.rfdetr import RFDETRAdapter

    # Identity over 0..90: the argmax over the 91-slot head is already the
    # COCO category id (slot 17 = cat, slot 75 = remote). Returning the
    # contiguous COCO80 table here silently maps cat -> sheep in mAP.
    assert RFDETRAdapter.coco_category_ids(None) == tuple(range(91))
    names = RFDETRAdapter.label_names(None)
    assert names[17] == "cat"
    assert names[75] == "remote"
