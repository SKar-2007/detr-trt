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
    ref, cand = _scored_outputs()
    # Perturb only the confident query (index 0).
    cand["logits"][0, 0, 5] += 0.5
    reports = compare_outputs(ref, cand, atol=1e-3, conf_gate=0.05)
    logits_report = next(r for r in reports if r.output_name == "logits")
    assert not logits_report.passed
    assert logits_report.conf_max_abs == pytest.approx(0.5, abs=1e-6)
    # boxes for the confident query are untouched -> still pass
    boxes_report = next(r for r in reports if r.output_name == "boxes")
    assert boxes_report.passed


def test_outputs_without_score_signal_stay_strict():
    # No score-named output -> no gating, strict atol applies everywhere.
    ref = {"boxes": np.zeros((1, 50, 4), dtype=np.float32)}
    cand = {"boxes": np.full((1, 50, 4), 0.5, dtype=np.float32)}
    (report,) = compare_outputs(ref, cand, atol=1e-3)
    assert report.conf_max_abs is None
    assert not report.passed


def test_relative_gate_tolerates_magnitude_scaled_fp32_noise():
    """Regression from the first real T4 run: 1.8e-3 on a -4.4 logit.

    Measured eager-CPU vs ORT-CPU on RF-DETR with zero argmax flips — pure
    fp32 cross-kernel noise at ~4e-4 relative. A fixed absolute atol (1e-3)
    failed this even though the graphs match; ``atol + rtol*|ref|`` passes it.
    """
    ref_logits = np.full((1, 300, 91), -8.0, dtype=np.float32)
    ref_logits[0, 0, 5] = 6.0  # the one confident query
    ref_logits[0, 0, 22] = -4.4  # large-magnitude loser class inside it
    cand_logits = ref_logits.copy()
    cand_logits[0, 0, 22] += 1.8e-3

    (report,) = compare_outputs(
        {"logits": ref_logits}, {"logits": cand_logits}, atol=1e-3, rtol=1e-3
    )
    assert report.conf_max_abs == pytest.approx(1.8e-3, abs=1e-6)
    assert report.passed  # 1.8e-3 <= 1e-3 + 1e-3 * 4.4 = 5.4e-3
    assert report.cosine_sim >= 0.999


def test_relative_gate_still_fails_small_magnitude_divergence():
    """Same 1.8e-3 diff where |reference| is tiny -> tolerance stays ~atol."""
    ref_logits = np.full((1, 300, 91), -8.0, dtype=np.float32)
    ref_logits[0, 0, 5] = 6.0  # confident query so the gate applies
    ref_logits[0, 0, 30] = -0.001
    cand_logits = ref_logits.copy()
    cand_logits[0, 0, 30] += 1.8e-3

    (report,) = compare_outputs(
        {"logits": ref_logits}, {"logits": cand_logits}, atol=1e-3, rtol=1e-3
    )
    assert report.conf_max_abs == pytest.approx(1.8e-3, abs=1e-6)
    assert not report.passed  # 1.8e-3 > 1e-3 + 1e-6
