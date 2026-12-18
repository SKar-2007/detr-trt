from dataclasses import dataclass

import numpy as np


@dataclass
class ParityReport:
    output_name: str
    max_abs_diff: float
    mean_abs_diff: float
    cosine_sim: float
    passed: bool


def compare_outputs(
    reference: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    atol: float = 1e-3,
) -> list[ParityReport]:
    reports = []
    for name, ref in reference.items():
        cand = candidate[name]
        diff = np.abs(ref.astype(np.float32) - cand.astype(np.float32))
        ref_flat = ref.astype(np.float64).ravel()
        cand_flat = cand.astype(np.float64).ravel()
        denom = (np.linalg.norm(ref_flat) * np.linalg.norm(cand_flat)) + 1e-12
        cos = float(np.dot(ref_flat, cand_flat) / denom)
        max_d = float(diff.max())
        reports.append(
            ParityReport(
                output_name=name,
                max_abs_diff=max_d,
                mean_abs_diff=float(diff.mean()),
                cosine_sim=cos,
                passed=max_d <= atol and cos >= 0.999,
            )
        )
    return reports
