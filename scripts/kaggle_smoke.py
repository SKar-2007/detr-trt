"""End-to-end GPU smoke test — run this on a free Kaggle T4 notebook.

Kaggle setup: Create -> New Notebook -> Settings: Accelerator = GPU T4 x2,
Internet = On. Then:

    !git clone https://github.com/SKar-2007/detr-trt.git
    %cd detr-trt
    !pip install -q -e ".[rfdetr,tensorrt,onnx,eval]"
    !python scripts/kaggle_smoke.py

What it proves, in order:
  1. RF-DETR exports a *dynamic-batch* ONNX model.
  2. ONNX matches eager PyTorch behaviourally at batch 1 and 4 (score delta +
     cosine on confident queries). Both sides run on CPU: comparing a
     CUDA-eager reference against the CPU-only ONNX Runtime wheel mixes fp32
     accumulation orders across devices, and that gap alone measured 4.4e-3.
  3. Four engines build: an FP32 control, a naive FP16 ablation, and two
     pinned FP16 candidates (LayerNorm-only vs transformer+heads FP32).
  4. The FP32 control must match ONNX — it proves the builder/runner on this
     GPU — and at least one pinned FP16 config must preserve detections to
     ship. The naive engine is the ablation whose divergence explains why
     pinning exists; it never fails the run.
  5. Latency (p50/p95/p99/FPS) for every engine at batch 1/4/8 on the T4.
  6. If COCO val2017 is attached, mAP is scored for the ONNX baseline and the
     shipped .engine on the *same* images, gated on an AP drop <= 1.0.
     Without COCO, FP16 quality is explicitly marked unverified.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import rich.console
import rich.table

from detr_trt.adapters import get_adapter
from detr_trt.eval.parity import compare_outputs

console = rich.console.Console()
ARTIFACTS = Path("artifacts")
MODEL = sys.argv[1] if len(sys.argv) > 1 else "rfdetr-n"
SEED = 0
# Non-score outputs (boxes) of an FP16 engine are judged at 1e-2 — FP16 has
# ~3 significant digits, and a real precision collapse produces O(1) diffs
# that still fails loudly. Score outputs are judged behaviourally by
# compare_outputs (max |Δsigmoid| <= 0.02 + cosine), independent of this.
ENGINE_ATOL = 1e-2
# Stage-6 gate: how much COCO AP the shipped engine may lose vs the ONNX
# FP32 baseline on the same images (COCOeval noise on a 500-image subset is
# a few tenths of AP, so 1.0 is a real but not brittle bar).
MAX_AP_DROP = 1.0


def _check(
    title: str,
    reference: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    atol: float = 1e-3,
) -> bool:
    from detr_trt.eval.report import print_parity

    reports = compare_outputs(reference, candidate, atol=atol)
    return print_parity(reports, title=title, console=console)


def _random_batch(adapter, n: int, rng: np.random.Generator) -> np.ndarray:
    """Synthetic batch in the model's own input range (see ``synthetic_batch``)."""
    from detr_trt.adapters.base import synthetic_batch

    return synthetic_batch(adapter.spec(), n, rng)


def main() -> int:
    from detr_trt.trt.builder import build_engine
    from detr_trt.trt.runner import TRTRunner

    rng = np.random.default_rng(SEED)
    ok = True

    # ---------------------------------------------------------------- 1. export
    console.rule("[bold]1. ONNX export (dynamic batch)")
    adapter = get_adapter(MODEL)
    spec = adapter.spec()
    onnx_path = adapter.export_onnx(ARTIFACTS, dynamic_batch=True)
    console.print(f"exported {onnx_path}")

    # ------------------------------------------------------- 2. PyTorch vs ONNX
    console.rule("[bold]2. PyTorch vs ONNX parity")
    from detr_trt.eval.onnx_runner import cpu_parity_runner

    # CPU-vs-CPU on purpose: rfdetr defers its move to CUDA until export(), so
    # an unpinned reference ran on the T4 while this ONNX Runtime wheel only
    # has CPUExecutionProvider — cross-device fp32 noise (4.4e-3 conf max diff
    # at batch 4) then failed a check that measures 9.1e-5 on one device.
    onnx_runner = cpu_parity_runner(onnx_path)
    console.print(f"onnxruntime providers: {onnx_runner.providers}")
    console.print("[dim]reference: eager PyTorch on 'cpu' (same device as ONNX Runtime)[/dim]")
    for n in (1, 4):
        batch = _random_batch(adapter, n, rng)
        reference = adapter.run_pytorch(batch, device="cpu")
        ok &= _check(f"PyTorch vs ONNX (batch={n})", reference, onnx_runner.infer(batch))

    # ------------------------------------- 3. FP32 control + FP16 candidates
    console.rule("[bold]3. TensorRT engines (FP32 control + FP16 candidates)")
    engines = {}
    engine_specs = (
        # Control: proves builder + runner numerics on this GPU, independent
        # of any precision question. If this fails, the FP16 rows prove nothing.
        ("fp32", {"fp16": False}),
        # Ablation: naive FP16, reported only (never gates the run).
        ("naive_fp16", {"fp16": True, "pin_scope": "none"}),
        # Candidate 1: the classic LayerNorm-collapse fix.
        ("pinned_layernorm", {"fp16": True, "pin_scope": "layernorm"}),
        # Candidate 2: DETR decoder + deformable-attention sampling + heads in
        # FP32, backbone stays FP16. LayerNorm pinning alone measured as not
        # preserving box outputs on T4, and the ONNX node names
        # (/backbone/... vs /transformer/...) make this split possible.
        ("pinned_transformer", {"fp16": True, "pin_scope": "transformer"}),
    )
    for label, kwargs in engine_specs:
        engine_path = ARTIFACTS / f"{MODEL}_{label}.engine"
        build_engine(
            onnx_path=onnx_path,
            engine_path=engine_path,
            input_name=spec.input_name,
            height=spec.input_height,
            width=spec.input_width,
            min_batch=1,
            opt_batch=4,
            max_batch=8,
            **kwargs,
        )
        engines[label] = engine_path
        console.print(f"built {engine_path}")

    # ------------------------------------------------------ 4. engine vs ONNX
    console.rule("[bold]4. Engine vs ONNX parity")
    runners = {name: TRTRunner(path) for name, path in engines.items()}
    engine_passed: dict[str, bool] = {}
    for name, runner in runners.items():
        # The FP32 control is judged at FP32 tolerance; FP16 candidates at
        # FP16 tolerance (boxes) with behavioural score judging either way.
        atol = 1e-3 if name == "fp32" else ENGINE_ATOL
        good = True
        for n in (1, 4):
            batch = _random_batch(adapter, n, rng)
            good &= _check(
                f"ONNX vs TensorRT {name} (batch={n})",
                onnx_runner.infer(batch),
                runner.infer_numpy(batch),
                atol=atol,
            )
        engine_passed[name] = good

    ok &= engine_passed["fp32"]
    if not engine_passed["fp32"]:
        console.print(
            "[red]FP32 control diverged from ONNX — that is a builder/runner "
            "bug on this GPU, not a precision issue; the FP16 rows below are "
            "not interpretable.[/red]"
        )

    fp16_candidates = [n for n in ("pinned_layernorm", "pinned_transformer")]
    shipping = [n for n in fp16_candidates if engine_passed.get(n)]
    if shipping:
        shipped = shipping[0]  # prefer the cheaper pin (fewer FP32 layers)
        console.print(
            f"[green]ship-ready FP16 config: {shipped}[/green] "
            f"(candidates passed: {', '.join(shipping)})"
        )
    else:
        shipped = "pinned_transformer"  # still measured in stages 5/6
        ok = False
        console.print(
            "[red]No pinned FP16 config preserved detections on this GPU — "
            "see the tables above; COCO mAP in stage 6 quantifies the damage.[/red]"
        )
    if not engine_passed.get("naive_fp16", True):
        console.print(
            "[yellow]naive FP16 diverges from the ONNX reference — the "
            "precision collapse pinning exists to prevent "
            "(informational ablation; never gates the run).[/yellow]"
        )

    # ------------------------------------------------------------- 5. benchmark
    console.rule("[bold]5. Latency benchmark on this GPU")
    bench_table = rich.table.Table(title="TensorRT latency")
    for col in ("engine", "batch", "mean ms", "median ms", "p95 ms", "p99 ms", "FPS"):
        bench_table.add_column(col, justify="right")
    for name, runner in runners.items():
        for n in (1, 4, 8):
            stats = runner.benchmark(n, spec.input_height, spec.input_width, warmup=30, runs=100)
            bench_table.add_row(
                name,
                str(n),
                f"{stats['mean_ms']:.3f}",
                f"{stats['median_ms']:.3f}",
                f"{stats['p95_ms']:.3f}",
                f"{stats['p99_ms']:.3f}",
                f"{stats['fps']:.1f}",
            )
    console.print(bench_table)

    trtexec = shutil.which("trtexec")
    if trtexec:
        console.print(
            f"[dim]trtexec found at {trtexec} — cross-check with:[/dim]\n"
            f"  {trtexec} --loadEngine={engines[shipped]} --dumpProfile"
        )

    # -------------------------------- 6. optional single-artifact mAP gate
    console.rule("[bold]6. COCO mAP: ONNX baseline vs shipped engine (if dataset attached)")
    from detr_trt.eval.coco_map import evaluate_dataset, locate_coco

    for root in (
        Path("/kaggle/input/coco-2017-dataset/coco2017"),
        Path("/kaggle/input/coco2017"),
        Path("coco"),
    ):
        try:
            image_dir, ann_file = locate_coco(root)
        except FileNotFoundError:
            continue

        aps: dict[str, float] = {}

        def _score(title: str, predict_fn, key: str, progress=None):
            result = evaluate_dataset(
                adapter,
                predict_fn,
                image_dir=image_dir,
                annotation_file=ann_file,
                batch_size=4,
                max_images=500,
                progress=progress,
            )
            aps[key] = result.AP
            console.print(
                f"[bold]{title}[/bold]: AP={result.AP:.4f} AP50={result.AP50:.4f} "
                f"({result.num_images} imgs, {result.seconds:.1f}s)"
            )
            return result

        # The baseline is the artifact-independent yardstick: same images, same
        # evaluator, ONNX FP32 instead of the compiled engine.
        _score(
            "ONNX FP32 baseline",
            onnx_runner.infer,
            key="baseline",
            progress=lambda done, total: console.print(f"  [{done}/{total}]", highlight=False),
        )
        for name in shipping or [shipped]:
            _score(f"{engines[name].name}", runners[name].infer_numpy, key=name)
        drop = aps["baseline"] - aps[shipped]
        gate_ok = drop <= MAX_AP_DROP
        ok &= gate_ok
        console.print(
            f"AP drop of {shipped} vs ONNX baseline: {drop:+.4f} "
            f"(gate: <= {MAX_AP_DROP}) -> {'[green]PASS[/green]' if gate_ok else '[red]FAIL[/red]'}"
        )
        break
    else:
        console.print(
            "[yellow]COCO val2017 not attached — mAP gate skipped. FP16 quality "
            "is UNVERIFIED by this run: the stage-4 tables show tensor-level "
            "agreement only, which is not an mAP guarantee. Attach COCO "
            "(e.g. the 'coco-2017-dataset' dataset) to gate on real AP.[/yellow]"
        )

    console.rule("[bold]Summary")
    console.print(
        "[green]ALL CHECKS PASSED[/green]" if ok else "[red]SOME CHECKS FAILED[/red]"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    # Show a friendly hint instead of a traceback when extras are missing.
    try:
        raise SystemExit(main())
    except ModuleNotFoundError as exc:
        console.print(f"[red]Missing dependency:[/red] {exc}")
        console.print('Install GPU extras with: pip install "detr-trt[rfdetr,tensorrt,onnx,eval]"')
        raise SystemExit(2) from exc
