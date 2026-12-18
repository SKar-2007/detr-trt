"""End-to-end GPU smoke test — run this on a free Kaggle T4 notebook.

Kaggle setup: Create -> New Notebook -> Settings: Accelerator = GPU T4 x2,
Internet = On. Then:

    !git clone https://github.com/SKar-2007/detr-trt.git
    %cd detr-trt
    !pip install -q -e ".[rfdetr,tensorrt,onnx,eval]"
    !python scripts/kaggle_smoke.py

What it proves, in order:
  1. RF-DETR exports a *dynamic-batch* ONNX model.
  2. ONNX matches eager PyTorch (max abs diff + cosine) at batch 1 and 4.
  3. A naive FP16 TensorRT engine and a LayerNorm-FP32-pinned FP16 engine both build.
  4. Each engine matches the ONNX reference numerically.
  5. Latency (p50/p95/p99/FPS) for both engines at batch 1/4/8 on the T4.
  6. If COCO val2017 is attached, mAP is scored on the *same* .engine file.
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


def _check(title: str, reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray]) -> bool:
    reports = compare_outputs(reference, candidate, atol=1e-3)
    gated = any(r.conf_max_abs is not None for r in reports)
    table = rich.table.Table(title=title)
    cols = ["output", "max abs diff"]
    if gated:
        cols.append("conf max diff")
    cols += ["mean abs diff", "cosine sim", "result"]
    for col in cols:
        table.add_column(col, justify="right")
    for r in reports:
        row = [r.output_name, f"{r.max_abs_diff:.3e}"]
        if gated:
            row.append("—" if r.conf_max_abs is None else f"{r.conf_max_abs:.3e}")
        row += [
            f"{r.mean_abs_diff:.3e}",
            f"{r.cosine_sim:.6f}",
            "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]",
        ]
        table.add_row(*row)
    console.print(table)
    return all(r.passed for r in reports)


def _random_batch(adapter, n: int, rng: np.random.Generator) -> np.ndarray:
    spec = adapter.spec()
    return rng.standard_normal((n, 3, spec.input_height, spec.input_width)).astype(np.float32)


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
    from detr_trt.eval.onnx_runner import OnnxRunner

    onnx_runner = OnnxRunner(onnx_path)
    console.print(f"onnxruntime providers: {onnx_runner.providers}")
    for n in (1, 4):
        batch = _random_batch(adapter, n, rng)
        reference = adapter.run_pytorch(batch)
        ok &= _check(f"PyTorch vs ONNX (batch={n})", reference, onnx_runner.infer(batch))

    # ------------------------------------------------- 3. build both FP16 engines
    console.rule("[bold]3. TensorRT engines (naive FP16 vs LayerNorm-pinned FP16)")
    engines = {}
    for label, pin in (("naive_fp16", False), ("pinned_fp16", True)):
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
            fp16=True,
            pin_layernorm_fp32=pin,
        )
        engines[label] = engine_path
        console.print(f"built {engine_path}")

    # ------------------------------------------------------ 4. engine vs ONNX
    console.rule("[bold]4. Engine vs ONNX parity")
    runners = {name: TRTRunner(path) for name, path in engines.items()}
    for name, runner in runners.items():
        for n in (1, 4):
            batch = _random_batch(adapter, n, rng)
            ok &= _check(
                f"ONNX vs TensorRT {name} (batch={n})",
                onnx_runner.infer(batch),
                runner.infer_numpy(batch),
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
            f"  {trtexec} --loadEngine={engines['pinned_fp16']} --dumpProfile"
        )

    # ------------------------------------------- 6. optional single-artifact mAP
    console.rule("[bold]6. COCO mAP on the compiled engine (if dataset attached)")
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
        result = evaluate_dataset(
            adapter,
            runners["pinned_fp16"].infer_numpy,
            image_dir=image_dir,
            annotation_file=ann_file,
            batch_size=4,
            max_images=500,
            progress=lambda done, total: console.print(f"  [{done}/{total}]", highlight=False),
        )
        console.print(
            f"[bold]{root}[/bold] on {engines['pinned_fp16'].name}: "
            f"AP={result.AP:.4f} AP50={result.AP50:.4f} "
            f"({result.num_images} imgs, {result.seconds:.1f}s)"
        )
        break
    else:
        console.print("[yellow]COCO val2017 not attached — skipping mAP.[/yellow]")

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
