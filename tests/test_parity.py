"""Numerical parity checker unit tests."""

from __future__ import annotations

import numpy as np
import pytest

from detr_trt.eval.parity import compare_outputs


def _outputs(scale: float = 1.0, noise: float = 0.0, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((2, 100, 4)).astype(np.float32) * scale
    return {"dets": base + noise, "labels": (base * 0.5 + noise).astype(np.float32)}


def test_identical_outputs_pass():
    ref = _outputs()
    reports = compare_outputs(ref, {k: v.copy() for k, v in ref.items()})
    assert len(reports) == 2
    for r in reports:
        assert r.passed
        assert r.max_abs_diff == 0.0
        assert r.mean_abs_diff == 0.0
        assert r.cosine_sim == pytest.approx(1.0)


def test_tiny_noise_within_atol_passes():
    ref = _outputs()
    cand = {k: v + 1e-5 for k, v in ref.items()}
    reports = compare_outputs(ref, cand, atol=1e-3)
    assert all(r.passed for r in reports)


def test_large_divergence_fails():
    ref = _outputs()
    cand = {k: v * 1.5 + 10.0 for k, v in ref.items()}
    reports = compare_outputs(ref, cand, atol=1e-3)
    assert not any(r.passed for r in reports)
    assert all(r.max_abs_diff > 1e-3 for r in reports)


def test_low_cosine_fails_even_with_small_abs_diff():
    # Opposite-sign outputs can have small-ish diffs but terrible alignment.
    ref = {"dets": np.full((4,), 1.0, dtype=np.float32)}
    cand = {"dets": np.full((4,), -1.0, dtype=np.float32)}
    (report,) = compare_outputs(ref, cand, atol=10.0)
    assert report.max_abs_diff <= 10.0
    assert report.cosine_sim == pytest.approx(-1.0)
    assert not report.passed


def test_missing_candidate_output_raises():
    ref = _outputs()
    with pytest.raises(KeyError):
        compare_outputs(ref, {"dets": ref["dets"]})


def _scored_outputs() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Reference/candidate pair: 1 confident query, 299 junk queries.

    The candidate flips junk queries by a huge amount (score stays below the
    gate on both sides) while the confident query is identical — the exact
    signature of a TopK tie-break difference between backends.
    """
    rng = np.random.default_rng(0)
    ref_logits = np.full((1, 300, 91), -8.0, dtype=np.float32)  # sigmoid ~3e-4
    ref_logits[0, 0, 5] = 6.0  # the one confident query
    ref_boxes = rng.normal(0, 0.2, (1, 300, 4)).astype(np.float32)

    cand_logits = ref_logits.copy()
    cand_logits[0, 10:] = -6.0  # junk flips by 2.0 abs, still sigmoid ~0.0025
    cand_boxes = ref_boxes.copy()
    cand_boxes[0, 10:] += 0.5  # junk boxes move enormously

    return (
        {"logits": ref_logits, "boxes": ref_boxes},
        {"logits": cand_logits, "boxes": cand_boxes},
    )


def test_junk_query_divergence_does_not_fail():
    ref, cand = _scored_outputs()
    reports = compare_outputs(ref, cand, atol=1e-3, conf_gate=0.05)
    for r in reports:
        assert r.passed, r
        # Raw metrics still expose the divergence.
        if r.output_name == "logits":
            assert r.max_abs_diff == pytest.approx(2.0, abs=1e-6)
            assert r.conf_max_abs == pytest.approx(0.0)


def test_confident_query_divergence_fails():
    """A logit shift that moves sigmoid(score) by > score_atol must fail.

    6.0 -> 3.0 changes the score 0.9975 -> 0.9526 (delta 0.045 > 0.02): mAP
    ranks detections by score, so this is exactly the divergence that matters,
    even though cosine stays ~1 over 91 classes.
    """
    ref, cand = _scored_outputs()
    cand["logits"][0, 0, 5] = 3.0
    reports = compare_outputs(ref, cand, atol=1e-3, conf_gate=0.05)
    logits_report = next(r for r in reports if r.output_name == "logits")
    assert not logits_report.passed
    assert logits_report.score_delta == pytest.approx(0.045, abs=1e-3)
    assert logits_report.conf_max_abs == pytest.approx(3.0, abs=1e-6)
    assert logits_report.worst_ref == pytest.approx(6.0, abs=1e-6)
    assert logits_report.worst_cand == pytest.approx(3.0, abs=1e-6)
    # boxes for the confident query are untouched -> still pass
    boxes_report = next(r for r in reports if r.output_name == "boxes")
    assert boxes_report.passed


def test_zone_query_divergence_is_gate_dependent():
    """FP16 tie-breaking on a near-threshold non-detection.

    The measured T4 signature: a query at p=0.067 moving to p=0.013 (logits
    -2.64 -> -4.32, delta 0.054 > score_atol 0.02) while a real detection is
    untouched. Both sides of that query sit below any reporting threshold, so
    mAP cannot see it — the strict gate (0.05) counts it as confident and
    fails, the detection-level gate the smoke uses for FP16 engines (0.3)
    does not, and boxes follow the same mask.
    """
    ref, cand = _scored_outputs()
    ref["logits"][0, 5, 7] = -2.64
    cand["logits"][0, 5, 7] = -4.32
    cand["boxes"][0, 5] += 1.0  # wholesale box swap on that query

    strict = {r.output_name: r for r in compare_outputs(ref, cand, atol=1e-3, conf_gate=0.05)}
    assert not strict["logits"].passed
    assert strict["logits"].score_delta == pytest.approx(0.054, abs=1e-3)
    assert not strict["boxes"].passed

    detection_level = {
        r.output_name: r for r in compare_outputs(ref, cand, atol=1e-3, conf_gate=0.3)
    }
    assert detection_level["logits"].passed
    assert detection_level["boxes"].passed
    # The real detection is judged at both gates and identical there.
    assert detection_level["logits"].conf_max_abs == pytest.approx(0.0, abs=1e-6)


def test_outputs_without_score_signal_stay_strict():
    # No score-named output -> no gating, strict atol applies everywhere.
    ref = {"boxes": np.zeros((1, 50, 4), dtype=np.float32)}
    cand = {"boxes": np.full((1, 50, 4), 0.5, dtype=np.float32)}
    (report,) = compare_outputs(ref, cand, atol=1e-3)
    assert report.conf_max_abs is None
    assert not report.passed
    assert report.worst_ref == 0.0
    assert report.worst_cand == pytest.approx(0.5)


def test_relative_gate_tolerates_magnitude_scaled_fp32_noise():
    """Regression from the first real T4 run: 1.8e-3 on a -4.4 logit.

    Measured eager-CPU vs ORT-CPU on RF-DETR with zero argmax flips — pure
    fp32 cross-kernel noise at ~4e-4 relative. Raw-logit tolerance used to be
    the only criterion; now the report passes because sigmoid(-4.4) and
    sigmoid(-4.3982) differ by ~2e-5, i.e. the drift cannot change a score.
    """
    ref_logits = np.full((1, 300, 91), -8.0, dtype=np.float32)
    ref_logits[0, 0, 5] = 6.0  # the one confident query
    ref_logits[0, 0, 22] = -4.4  # large-magnitude loser class inside it
    cand_logits = ref_logits.copy()
    cand_logits[0, 0, 22] += 1.8e-3

    (report,) = compare_outputs(
        {"logits": ref_logits}, {"logits": cand_logits}, atol=1e-3, rtol=3e-3
    )
    assert report.conf_max_abs == pytest.approx(1.8e-3, abs=1e-6)
    assert report.score_delta is not None and report.score_delta < 1e-4
    assert report.passed
    assert report.cosine_sim >= 0.999


def test_saturated_logit_drift_passes_but_decision_logit_drift_fails():
    """The second real T4 failure, pinned down: stage 2 batch-4 labels.

    Kaggle CPU-vs-CPU measured conf max 8.2e-2 on a confident query's loser
    class (logit ~-81, cosine 0.999999). Sigmoid is 0.0 on both sides, so no
    detection changes — it must pass. The *identical* 8.2e-2 drift on a live
    mid-range logit (0 -> 0.082, score 0.5 -> 0.52) crosses score_atol and
    must fail: same raw diff, opposite verdicts, because only the second one
    can reorder detections.
    """
    base = np.full((1, 300, 91), -8.0, dtype=np.float32)
    base[0, 0, 5] = 6.0  # the one confident query

    # Saturated loser class: drift is behaviourally invisible.
    ref = base.copy()
    ref[0, 0, 22] = -81.0
    cand = ref.copy()
    cand[0, 0, 22] += 8.2e-2  # the measured Kaggle drift
    (passed,) = compare_outputs({"labels": ref}, {"labels": cand})
    assert passed.passed
    assert passed.score_delta is not None and passed.score_delta < 1e-6

    # Same 8.2e-2 on a live mid-range logit: score 0.5 -> 0.5205.
    ref = base.copy()
    ref[0, 0, 22] = 0.0
    cand = ref.copy()
    cand[0, 0, 22] += 8.2e-2
    (failed,) = compare_outputs({"labels": ref}, {"labels": cand})
    assert not failed.passed
    assert failed.score_delta is not None and failed.score_delta > 0.02
    assert failed.worst_ref == pytest.approx(0.0, abs=1e-6)


def test_near_tie_argmax_flip_is_reported_but_not_gated():
    """A flip between near-tied classes is reported, not failed.

    The two candidates' scores differ by <1e-4, so COCOeval sees the same
    ranking either way; the class-level authority is `detr-trt map` (mAP), not
    this tensor check.
    """
    ref, cand = _scored_outputs()
    ref["logits"][0, 0, 6] = 5.99  # near-tie with class 5 (6.0)
    cand["logits"][0, 0, 5] = 5.99  # candidate breaks the tie the other way
    cand["logits"][0, 0, 6] = 6.01
    (report,) = [r for r in compare_outputs(ref, cand) if r.output_name == "logits"]
    assert report.passed
    assert report.score_delta is not None and report.score_delta < 1e-4
    assert report.argmax_flips == 1
