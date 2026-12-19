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
    #: Max ``|sigmoid(ref) - sigmoid(cand)|`` over confident queries — the
    #: score output's *behavioral* deviation. None for non-score outputs.
    score_delta: float | None = None
    #: Confident queries whose argmax class changed. Reported, not gated:
    #: flips only happen between near-tied classes at this point, and COCO
    #: mAP (``detr-trt map``) is the authoritative class-level gate.
    argmax_flips: int | None = None
    #: Raw reference/candidate values of the worst judged entry — set only
    #: when the report failed, so a red row explains itself.
    worst_ref: float | None = None
    worst_cand: float | None = None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _confidence_mask(
    reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray], gate: float
) -> tuple[np.ndarray | None, str | None]:
    """Per-query mask ``(N, Q)`` selecting queries confident in *either* backend.

    Confidence is ``sigmoid(logits).max(class) >= gate`` over any 3-D output
    whose name looks like classification scores. Returns ``(None, None)`` when
    no such output exists, so callers keep the strict behaviour; otherwise the
    mask together with the name of the output that provided it (that output is
    judged behaviourally, see :func:`compare_outputs`).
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
        return ref_conf | cand_conf, name
    return None, None


def compare_outputs(
    reference: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    atol: float = 1e-3,
    rtol: float = 3e-3,
    conf_gate: float = 0.05,
    score_atol: float = 0.02,
) -> list[ParityReport]:
    """Compare a candidate backend against a reference run.

    Two judging modes, chosen by whether the output *carries the confidence
    mask* (its name looks like classification scores):

    * **Score output** — judged behaviourally, because that is all mAP can
      see: COCOeval ranks detections by score and matches them by argmax
      class, never by raw logit magnitude. The report passes when the raw
      cosine stays >= 0.999 (structure intact) and every confident query's
      ``|sigmoid(ref) - sigmoid(cand)| <= score_atol`` (default 0.02 — only
      pairs of detections whose scores differ by less than that can swap
      rank). Raw logit drift is therefore tolerated when it cannot change a
      single decision: a loser-class logit at -81 wobbling by 0.08 (relative
      ~1e-3, cosine 0.999999 — measured eager-CPU vs ORT-CPU on a T4) keeps
      sigmoid at 0.0 on both sides, while the same 0.08 on a logit of 1.0
      moves the score by 0.07 and fails. A fixed absolute atol on logits got
      this exactly backwards: it failed saturated entries and passed
      decision-critical ones.

    * **Every other output** (boxes) — judged with numpy ``allclose``
      semantics: ``|diff| <= atol + rtol * |ref|`` (rtol defaults to 3e-3;
      fp32 cross-machine noise on bounded box coords measured up to 1.7e-3)
      plus cosine >= 0.999, restricted to confident queries when a mask
      applies.

    When both runs expose a score output, the *other* criteria are evaluated
    on confident queries only (score >= ``conf_gate`` in either run);
    ``cosine_sim`` then reports the confident-only similarity and
    ``conf_max_abs`` the confident-only raw max diff, while ``max_abs_diff`` /
    ``mean_abs_diff`` always show the raw numbers. ``score_delta`` and
    ``argmax_flips`` are populated on the score row only.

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
    mask, score_name = _confidence_mask(reference, candidate, conf_gate)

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
        score_delta: float | None = None
        flips: int | None = None
        worst_ref: float | None = None
        worst_cand: float | None = None

        if aligned and mask.any():
            # Judge only the queries that can affect mAP.
            cos = _cosine(ref32[mask], cand32[mask])
            conf_max = float(diff[mask].max())
            if name == score_name:
                # Behavioural judging (see docstring): scores + structure.
                ref_s = _sigmoid(ref32)[mask]
                cand_s = _sigmoid(cand32)[mask]
                deltas = np.abs(ref_s - cand_s)
                score_delta = float(deltas.max())
                flips = int((ref32[mask].argmax(-1) != cand32[mask].argmax(-1)).sum())
                passed = cos >= 0.999 and score_delta <= score_atol
                if not passed:
                    k = int(np.argmax(deltas))
                    worst_ref = float(ref32[mask].ravel()[k])
                    worst_cand = float(cand32[mask].ravel()[k])
            else:
                passed = cos >= 0.999 and bool(within[mask].all())
                if not passed:
                    mk = diff[mask]
                    k = int(np.argmax(mk))
                    worst_ref = float(ref32[mask].ravel()[k])
                    worst_cand = float(cand32[mask].ravel()[k])
        elif aligned:
            # Score output exists but no confident query anywhere: only the
            # structural (global cosine) criterion can say anything meaningful.
            cos = _cosine(ref32, cand32)
            passed = cos >= 0.999
            if not passed:
                k = int(np.argmax(diff))
                worst_ref = float(ref32.ravel()[k])
                worst_cand = float(cand32.ravel()[k])
        else:
            # No score output to gate on (or output is not query-aligned):
            # fall back to the strict criterion.
            cos = _cosine(ref32, cand32)
            passed = bool(within.all()) and cos >= 0.999
            if not passed:
                k = int(np.argmax(diff))
                worst_ref = float(ref32.ravel()[k])
                worst_cand = float(cand32.ravel()[k])

        reports.append(
            ParityReport(
                output_name=name,
                max_abs_diff=max_d,
                mean_abs_diff=float(diff.mean()),
                cosine_sim=cos,
                passed=passed,
                conf_max_abs=conf_max,
                score_delta=score_delta,
                argmax_flips=flips,
                worst_ref=worst_ref,
                worst_cand=worst_cand,
            )
        )
    return reports
