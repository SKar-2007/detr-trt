"""Shared rich rendering for :class:`~detr_trt.eval.parity.ParityReport` lists.

Used by ``detr-trt verify`` and ``scripts/kaggle_smoke.py`` so both show the
same columns — including the behavioural score metrics that decide pass/fail
for classification outputs.
"""

from __future__ import annotations

from collections.abc import Iterable

import rich.console
import rich.table

from detr_trt.eval.parity import ParityReport

__all__ = ["print_parity"]


def print_parity(
    reports: Iterable[ParityReport],
    title: str = "Numerical parity (reference vs candidate)",
    console: rich.console.Console | None = None,
) -> bool:
    """Render one parity table plus failure diagnostics; return ``all passed``."""
    reports = list(reports)
    console = console or rich.console.Console()
    gated = any(r.conf_max_abs is not None for r in reports)
    behavioural = any(r.score_delta is not None for r in reports)

    table = rich.table.Table(title=title)
    table.add_column("output")
    table.add_column("max abs diff", justify="right")
    if gated:
        table.add_column("conf max diff", justify="right")
    if behavioural:
        table.add_column("score delta", justify="right")
        table.add_column("class flips", justify="right")
    table.add_column("mean abs diff", justify="right")
    table.add_column("cosine sim", justify="right")
    table.add_column("result", justify="right")

    for r in reports:
        status = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        row = [r.output_name, f"{r.max_abs_diff:.3e}"]
        if gated:
            row.append("—" if r.conf_max_abs is None else f"{r.conf_max_abs:.3e}")
        if behavioural:
            row.append("—" if r.score_delta is None else f"{r.score_delta:.3e}")
            row.append("—" if r.argmax_flips is None else str(r.argmax_flips))
        row += [f"{r.mean_abs_diff:.3e}", f"{r.cosine_sim:.6f}", status]
        table.add_row(*row)
    console.print(table)

    if gated:
        console.print(
            "[dim]conf max diff = raw max abs diff over confident queries "
            "(score >= gate). Score outputs pass behaviourally: max "
            "|Δsigmoid(score)| <= score_atol and cosine >= 0.999 — raw logit "
            "drift that cannot change a detection does not fail.[/dim]"
        )
    for r in reports:
        if not r.passed and r.worst_ref is not None:
            console.print(
                f"  [red]{r.output_name}[/red] worst judged entry: "
                f"ref={r.worst_ref:.6g} cand={r.worst_cand:.6g}"
            )
    return all(r.passed for r in reports)
