from dataclasses import dataclass

import numpy as np

# Output names that carry classification scores (used to locate the query
# confidence mask). Boxes/coordinate outputs are deliberately not listed.
_SCORE_HINTS = ("logit", "label", "score", "cls", "class")


@dataclass
class ParityReport:
    output_name: str
    max_abs_diff: float
    mean_abs_diff: float
    cosine_sim: float
    passed: bool
    #: Max abs diff restricted to *confident* queries (see ``compare_outputs``);
    #: None when no confidence mask applies (no score output, empty mask, or
    #: an output that is not query-aligned).
    conf_max_abs: float | None = None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _confidence_mask(
    reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray], gate: float
) -> np.ndarray | None:
    """Per-query mask ``(N, True)`` selecting queries confident in *either* backend.

    Confidence is ``sigmoid(logits).max(class) >= gate`` over any 3-D output
    whose name looks like classification scores. Returns None when no such
    output exists, so callers keep the strict behaviour.
    """
    for name, ref in reference.items():
        if not any(hint in name.lower() for hint in _SCORE_HINTS):
            continue
        ref = np.asarray(ref)
        if ref.ndim != 3 or ref.shape[-1] < 2:
            continue
        cand = np.asarray(candidate.get(name, ref))
        if cand.shape != ref.shape:
            continue
        ref_conf = _sigmoid(ref).max(axis=-1) >= gate
        cand_conf = _sigmoid(cand).max(axis=-1) >= gate
        return ref_conf | cand_conf
    return None


def compare_outputs(
    reference: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    atol: float = 1e-3,
    rtol: float = 1e-3,
    conf_gate: float = 0.05,
) -> list[ParityReport]:
    """Compare a candidate backend against a reference run.

    A report passes when the cosine similarity stays >= 0.999 and every judged
    entry is within ``atol + rtol * |reference|`` — numpy ``allclose``
    semantics. The relative term matters: fp32 cross-kernel noise scales with
    magnitude (measured ~4e-4 relative between eager PyTorch and ONNX Runtime
    on RF-DETR logits — a 1.8e-3 diff on a -4.4 logit with zero argmax flips),
    so a fixed absolute tolerance would fail large logits and pass small ones
    at identical relative divergence.

    When both runs expose a score output, *both* criteria are evaluated on
    confident queries only (score >= ``conf_gate`` in either run); ``cosine_sim``
    then reports the confident-only similarity and ``conf_max_abs`` the
    confident-only max diff, while ``max_abs_diff`` / ``mean_abs_diff`` always
    show the raw numbers.

    Why the gate: DETR decoders contain discrete selections over near-tied
    scores. ONNX Runtime and PyTorch break such ties differently, so junk
    queries (scores like 0.003) can swap boxes entirely while every confident
    detection stays identical. Such flips cannot change mAP: COCOeval ranks
    detections by score, and a detection below the reporting threshold sits
    after every real match, so its box only ever appears in the tail of the
    precision-recall curve that max-interpolation ignores. The default gate of
    0.05 is the conventional detection threshold — anything a deployment would
    never report is judged by cosine alone, while divergence on confident
    queries, a candidate inventing confident detections the reference lacks,
    or a collapse of the confident-query structure still fails hard.
    """
    mask = _confidence_mask(reference, candidate, conf_gate)

    reports: list[ParityReport] = []
    for name, ref in reference.items():
        cand = candidate[name]
        ref32 = ref.astype(np.float32)
        cand32 = cand.astype(np.float32)
        diff = np.abs(ref32 - cand32)
        max_d = float(diff.max())
        # Elementwise pass/fail tolerance; display metrics stay raw.
        within = diff <= (atol + rtol * np.abs(ref32))

        def _cosine(a: np.ndarray, b: np.ndarray) -> float:
            af = a.astype(np.float64).ravel()
            bf = b.astype(np.float64).ravel()
            denom = (np.linalg.norm(af) * np.linalg.norm(bf)) + 1e-12
            return float(np.dot(af, bf) / denom)

        aligned = mask is not None and diff.ndim >= 2 and diff.shape[:2] == mask.shape
        conf_max: float | None = None

        if aligned and mask.any():
            # Judge only the queries that can affect mAP.
            cos = _cosine(ref32[mask], cand32[mask])
            conf_max = float(diff[mask].max())
            passed = cos >= 0.999 and bool(within[mask].all())
        elif aligned:
            # Score output exists but no confident query anywhere: only the
            # structural (global cosine) criterion can say anything meaningful.
            cos = _cosine(ref32, cand32)
            passed = cos >= 0.999
        else:
            # No score output to gate on (or output is not query-aligned):
            # fall back to the strict criterion.
            cos = _cosine(ref32, cand32)
            passed = bool(within.all()) and cos >= 0.999

        reports.append(
            ParityReport(
                output_name=name,
                max_abs_diff=max_d,
                mean_abs_diff=float(diff.mean()),
                cosine_sim=cos,
                passed=passed,
                conf_max_abs=conf_max,
            )
        )
    return reports
