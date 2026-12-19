"""``detr-trt`` command-line interface.

    detr-trt export --model rfdetr-n --out artifacts/
    detr-trt build  --onnx artifacts/inference_model.onnx --out artifacts/rfdetr_n_fp16.engine \\
                    --fp16 --pin-layernorm
    detr-trt verify --model rfdetr-n --onnx artifacts/inference_model.onnx --batches 1,4
    detr-trt bench  --engine artifacts/rfdetr_n_fp16.engine --batches 1,4,8
    detr-trt map    --model rfdetr-n --engine artifacts/rfdetr_n_fp16.engine --coco coco/

Heavy dependencies (torch / rfdetr / tensorrt / pycocotools) are imported lazily
inside each command, so ``detr-trt --help`` works on a bare CPU install.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from detr_trt.adapters import available_models, get_adapter

app = typer.Typer(
    help="Export, compile and benchmark Apache-2.0 DETR detectors (RF-DETR, D-FINE).",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


# --------------------------------------------------------------------------- helpers
def _fail(message: str) -> None:
    # escape(): rich would otherwise swallow "[rfdetr]" style substrings as markup.
    console.print(f"[bold red]error:[/bold red] {escape(message)}")
    raise typer.Exit(code=1)


def _load_adapter(model: str):
    try:
        return get_adapter(model)
    except (ImportError, ModuleNotFoundError) as exc:
        _fail(str(exc))
    except ValueError as exc:
        _fail(str(exc))


def _parse_batches(raw: str) -> list[int]:
    try:
        batches = [int(x) for x in raw.split(",") if x.strip()]
    except ValueError:
        _fail(f"--batches must be a comma-separated list of ints, got: {raw!r}")
    if not batches or any(b < 1 for b in batches):
        _fail(f"--batches must be positive integers, got: {raw!r}")
    return batches


def _make_predict_fn(engine: Path | None, onnx: Path | None, *, parity: bool = True):
    """Return ``(predict(batch_np) -> dict, reference_device)`` for one backend.

    ``reference_device`` is where the eager-PyTorch reference has to run to be
    compared fairly against this backend: ONNX parity goes CPU-vs-CPU (see
    :func:`detr_trt.eval.onnx_runner.cpu_parity_runner`), TensorRT engines
    only exist on CUDA so the reference runs there too. Pass ``parity=False``
    for pure-inference callers (``map``), which have no reference and prefer
    the fastest available ONNX execution provider.
    """
    if engine is not None and onnx is not None:
        _fail("Pass either --engine or --onnx, not both.")
    if engine is not None:
        from detr_trt.trt.runner import TRTRunner

        if not engine.is_file():
            _fail(f"Engine not found: {engine}")
        try:
            runner = TRTRunner(engine)
        except (ModuleNotFoundError, FileNotFoundError) as exc:
            _fail(str(exc))
        return runner.infer_numpy, "cuda"
    if onnx is not None:
        from detr_trt.eval.onnx_runner import OnnxRunner, cpu_parity_runner

        if not onnx.is_file():
            _fail(f"ONNX file not found: {onnx}")
        try:
            runner = cpu_parity_runner(onnx) if parity else OnnxRunner(onnx)
        except (ModuleNotFoundError, FileNotFoundError) as exc:
            _fail(str(exc))
        return runner.infer, "cpu"
    _fail("Provide the artifact to use: --engine <file.engine> or --onnx <file.onnx>")


def _print_parity(reports) -> None:
    gated = any(r.conf_max_abs is not None for r in reports)
    table = Table(title="Numerical parity (reference vs candidate)")
    table.add_column("output")
    table.add_column("max abs diff", justify="right")
    if gated:
        table.add_column("conf max diff", justify="right")
    table.add_column("mean abs diff", justify="right")
    table.add_column("cosine sim", justify="right")
    table.add_column("result", justify="right")
    for r in reports:
        status = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        row = [r.output_name, f"{r.max_abs_diff:.3e}"]
        if gated:
            row.append("—" if r.conf_max_abs is None else f"{r.conf_max_abs:.3e}")
        row += [f"{r.mean_abs_diff:.3e}", f"{r.cosine_sim:.6f}", status]
        table.add_row(*row)
    console.print(table)
    if gated:
        console.print(
            "[dim]conf max diff = max abs diff over confident queries "
            "(score >= gate); divergence confined to junk queries does not fail.[/dim]"
        )


# --------------------------------------------------------------------------- commands
@app.command("models")
def models_cmd() -> None:
    """List every detector id the CLI understands."""
    from detr_trt.adapters import extra_for

    table = Table(title="Supported models")
    table.add_column("model id")
    table.add_column("family")
    table.add_column("install extra")
    for model in available_models():
        table.add_row(model, model.split("-", 1)[0], escape(f"detr-trt[{extra_for(model)}]"))
    console.print(table)


@app.command()
def export(
    model: str = typer.Option("rfdetr-n", "--model", "-m", help="Model id, e.g. rfdetr-n"),
    out: Path = typer.Option(Path("artifacts"), "--out", "-o", help="Output directory"),
    dynamic_batch: bool = typer.Option(
        True, "--dynamic-batch/--static-batch", help="Export with a dynamic batch axis"
    ),
) -> None:
    """Export a detector to ONNX (dynamic batch by default)."""
    adapter = _load_adapter(model)
    try:
        path = adapter.export_onnx(out, dynamic_batch=dynamic_batch)
    except (ImportError, ModuleNotFoundError, FileNotFoundError, RuntimeError) as exc:
        _fail(str(exc))
    spec = adapter.spec()
    console.print(f"[green]exported[/green] {escape(str(path))}")
    console.print(
        f"  input : {spec.input_name} (N, 3, {spec.input_height}, {spec.input_width})"
        + ("  [dynamic batch]" if dynamic_batch else "  [static batch]")
    )
    console.print(f"  outputs: {', '.join(spec.output_names)}")


@app.command()
def build(
    onnx: Path = typer.Option(..., "--onnx", help="Path to the exported ONNX model"),
    out: Path = typer.Option(..., "--out", "-o", help="Destination .engine file"),
    input_name: str | None = typer.Option(None, "--input-name", help="Inferred from ONNX"),
    height: int | None = typer.Option(None, "--height", help="Inferred from ONNX"),
    width: int | None = typer.Option(None, "--width", help="Inferred from ONNX"),
    min_batch: int = typer.Option(1, "--min-batch"),
    opt_batch: int = typer.Option(4, "--opt-batch"),
    max_batch: int = typer.Option(8, "--max-batch"),
    fp16: bool = typer.Option(True, "--fp16/--fp32", help="Enable FP16 kernels"),
    pin_layernorm: bool = typer.Option(
        True,
        "--pin-layernorm/--no-pin-layernorm",
        help="Pin normalization layers to FP32 (fixes FP16 LayerNorm collapse)",
    ),
    workspace_gb: int = typer.Option(4, "--workspace-gb", help="Builder workspace in GiB"),
) -> None:
    """Compile ONNX -> TensorRT engine with a dynamic-batch profile."""
    from detr_trt.trt.builder import build_engine

    if not onnx.is_file():
        _fail(f"ONNX file not found: {onnx}")
    try:
        engine_path = build_engine(
            onnx_path=onnx,
            engine_path=out,
            input_name=input_name,
            height=height,
            width=width,
            min_batch=min_batch,
            opt_batch=opt_batch,
            max_batch=max_batch,
            fp16=fp16,
            pin_layernorm_fp32=pin_layernorm,
            workspace_gb=workspace_gb,
        )
    except (ModuleNotFoundError, ValueError, RuntimeError) as exc:
        _fail(str(exc))
    console.print(f"[green]built[/green] {escape(str(engine_path))}")
    console.print(
        f"  profile: batch {min_batch} (min) / {opt_batch} (opt) / {max_batch} (max), "
        f"fp16={fp16}, pin_layernorm={pin_layernorm}"
    )


@app.command()
def verify(
    model: str = typer.Option("rfdetr-n", "--model", "-m"),
    engine: Path | None = typer.Option(None, "--engine", help="TensorRT engine to check"),
    onnx: Path | None = typer.Option(None, "--onnx", help="ONNX model to check"),
    batches: str = typer.Option("1,4", "--batches", help="Comma-separated batch sizes"),
    atol: float = typer.Option(1e-3, "--atol", help="Absolute part of the tolerance"),
    rtol: float = typer.Option(
        1e-3, "--rtol", help="Relative part: an entry passes when diff <= atol + rtol*|reference|"
    ),
    conf_gate: float = typer.Option(
        0.05,
        "--conf-gate",
        help="Queries with score below this (in either run) are judged by cosine only",
    ),
    images: Path | None = typer.Option(
        None, "--images", help="Optional image dir for real inputs (default: seeded random)"
    ),
    seed: int = typer.Option(0, "--seed"),
) -> None:
    """Check a candidate artifact against eager PyTorch (max abs diff + cosine).

    ONNX candidates are checked CPU-vs-CPU and TensorRT candidates CUDA-vs-CUDA
    so the device itself cannot push the diff past --atol.
    """
    import numpy as np

    from detr_trt.eval.parity import compare_outputs

    if engine is None and onnx is None:
        _fail("Provide --engine or --onnx to verify.")
    adapter = _load_adapter(model)
    spec = adapter.spec()
    predict, ref_device = _make_predict_fn(engine, onnx)
    backend = "TensorRT (CUDA)" if engine else "ONNX Runtime (CPU)"
    console.print(f"[dim]parity: eager PyTorch on '{ref_device}' vs {backend}[/dim]")

    batch_sizes = _parse_batches(batches)
    try:
        rng = np.random.default_rng(seed)
        for n in batch_sizes:
            if images is not None:
                from PIL import Image

                files = sorted(Path(images).glob("*"))[:n]
                if len(files) < n:
                    _fail(f"--images dir {images} has fewer than {n} images")
                pil = [Image.open(f).convert("RGB") for f in files]
                batch = adapter.preprocess(pil)
            else:
                from detr_trt.adapters.base import synthetic_batch

                batch = synthetic_batch(spec, n, rng)

            reference = adapter.run_pytorch(batch, device=ref_device)
            candidate = predict(batch)
            reports = compare_outputs(
                reference, candidate, atol=atol, rtol=rtol, conf_gate=conf_gate
            )
            console.print(f"[bold]batch = {n}[/bold]")
            _print_parity(reports)
            if not all(r.passed for r in reports):
                _fail(f"Parity check failed at batch={n} (atol={atol}, rtol={rtol})")
    except (ModuleNotFoundError, ImportError) as exc:
        _fail(str(exc))
    console.print("[green]all parity checks passed[/green]")


@app.command()
def bench(
    engine: Path = typer.Option(..., "--engine", help="TensorRT engine to benchmark"),
    batches: str = typer.Option("1,4,8", "--batches"),
    runs: int = typer.Option(100, "--runs", help="Timed iterations per batch size"),
    warmup: int = typer.Option(30, "--warmup", help="Untimed warmup iterations"),
    height: int = typer.Option(0, "--height", help="Inferred from the engine"),
    width: int = typer.Option(0, "--width", help="Inferred from the engine"),
) -> None:
    """CUDA-event latency benchmark (mean / median / p95 / p99 / FPS)."""
    from detr_trt.trt.runner import TRTRunner

    if not engine.is_file():
        _fail(f"Engine not found: {engine}")
    try:
        runner = TRTRunner(engine)
    except (ModuleNotFoundError, FileNotFoundError) as exc:
        _fail(str(exc))

    rows = []
    try:
        for n in _parse_batches(batches):
            h, w = runner.infer_shape(n, height, width)
            rows.append(runner.benchmark(n, h, w, warmup=warmup, runs=runs))
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))

    table = Table(title=escape(f"TensorRT benchmark — {engine.name}"))
    for col in ("batch", "input", "mean ms", "median ms", "p95 ms", "p99 ms", "FPS"):
        table.add_column(col, justify="right")
    for r in rows:
        table.add_row(
            str(int(r["batch_size"])),
            f"{int(r['height'])}x{int(r['width'])}",
            f"{r['mean_ms']:.3f}",
            f"{r['median_ms']:.3f}",
            f"{r['p95_ms']:.3f}",
            f"{r['p99_ms']:.3f}",
            f"{r['fps']:.1f}",
        )
    console.print(table)


@app.command("map")
def map_cmd(
    model: str = typer.Option("rfdetr-n", "--model", "-m"),
    engine: Path | None = typer.Option(None, "--engine"),
    onnx: Path | None = typer.Option(None, "--onnx"),
    coco: Path = typer.Option(
        Path("coco"), "--coco", help="COCO root (val2017/ + annotations/instances_val2017.json)"
    ),
    batch_size: int = typer.Option(1, "--batch-size", help="Images per inference call"),
    max_images: int | None = typer.Option(None, "--max-images", help="Smoke-test cap"),
    topk: int = typer.Option(300, "--topk", help="Max detections per image"),
) -> None:
    """Single-artifact COCO mAP: accuracy measured on the exact .engine/.onnx you ship."""
    from detr_trt.eval.coco_map import evaluate_dataset, locate_coco

    if engine is None and onnx is None:
        _fail("Provide --engine or --onnx to evaluate.")
    adapter = _load_adapter(model)
    predict, _ = _make_predict_fn(engine, onnx, parity=False)
    try:
        image_dir, annotation_file = locate_coco(coco)
    except FileNotFoundError as exc:
        _fail(str(exc))

    def _progress(done: int, total: int) -> None:
        if done == total or done % 500 == 0:
            console.print(f"  [{done}/{total}] images scored", highlight=False)

    try:
        result = evaluate_dataset(
            adapter,
            predict,
            image_dir=image_dir,
            annotation_file=annotation_file,
            batch_size=batch_size,
            max_images=max_images,
            topk=topk,
            progress=_progress,
        )
    except (ModuleNotFoundError, ValueError, FileNotFoundError) as exc:
        _fail(str(exc))

    table = Table(
        title=escape(
            f"COCO mAP — {engine.name if engine else onnx.name} (batch={batch_size})"
        )
    )
    for col in ("images", "AP", "AP50", "AP75", "AR100", "seconds"):
        table.add_column(col, justify="right")
    table.add_row(
        str(result.num_images),
        f"{result.AP:.4f}",
        f"{result.AP50:.4f}",
        f"{result.AP75:.4f}",
        f"{result.AR100:.4f}",
        f"{result.seconds:.1f}",
    )
    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    model: str = typer.Option("rfdetr-n", "--model", "-m"),
    onnx: Path | None = typer.Option(None, "--onnx", help="ONNX model to serve"),
    engine: Path | None = typer.Option(None, "--engine", help="TensorRT engine to serve"),
    reload: bool = typer.Option(False, "--reload", help="Dev auto-reload"),
) -> None:
    """Run the FastAPI demo service (Swagger UI at /docs)."""
    try:
        import uvicorn
    except ModuleNotFoundError:
        _fail('Serving needs the server extra: pip install "detr-trt[server]"')
        return

    from detr_trt.server import create_app

    application = create_app(model=model, onnx_path=onnx, engine_path=engine)
    console.print(f"Serving on http://{host}:{port}/docs")
    uvicorn.run(application, host=host, port=port, reload=reload)


if __name__ == "__main__":  # pragma: no cover
    app()
