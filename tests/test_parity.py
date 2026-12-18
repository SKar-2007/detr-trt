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
