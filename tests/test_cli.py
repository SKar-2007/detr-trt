"""CLI smoke tests — every one of these runs in milliseconds on CPU."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from detr_trt.cli import _parse_batches, app

runner = CliRunner()
RFDETR_AVAILABLE = importlib.util.find_spec("rfdetr") is not None


def test_help_exits_zero():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "export" in result.stdout and "bench" in result.stdout


def test_no_args_shows_help():
    result = runner.invoke(app, [])
    # typer's no_args_is_help exits 0 (click-style) or 2 (argparse-style) by version.
    assert result.exit_code in (0, 2)
    assert "Usage" in result.stdout or "usage" in result.stdout.lower()


def test_models_lists_supported_ids():
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert "rfdetr-n" in result.stdout
    assert "dfine-s" in result.stdout
    assert "detr-trt[rfdetr]" in result.stdout


def test_build_missing_onnx_fails_cleanly(tmp_path: Path):
    result = runner.invoke(
        app, ["build", "--onnx", str(tmp_path / "nope.onnx"), "--out", str(tmp_path / "e.engine")]
    )
    assert result.exit_code == 1
    assert "ONNX file not found" in result.stdout


def test_verify_requires_artifact():
    result = runner.invoke(app, ["verify", "--model", "rfdetr-n"])
    assert result.exit_code == 1
    assert "--engine or --onnx" in result.stdout


def test_map_requires_artifact():
    result = runner.invoke(app, ["map", "--model", "rfdetr-n"])
    assert result.exit_code == 1
    assert "--engine or --onnx" in result.stdout


def test_bench_missing_engine_fails_cleanly(tmp_path: Path):
    result = runner.invoke(app, ["bench", "--engine", str(tmp_path / "nope.engine")])
    assert result.exit_code == 1
    assert "Engine not found" in result.stdout


@pytest.mark.skipif(RFDETR_AVAILABLE, reason="rfdetr installed; export would download weights")
def test_export_without_extra_fails_with_install_hint():
    result = runner.invoke(app, ["export", "--model", "rfdetr-n", "--out", "/tmp/unused"])
    assert result.exit_code == 1
    assert "detr-trt[rfdetr]" in result.stdout


def test_errors_never_leak_tracebacks():
    result = runner.invoke(app, ["build", "--onnx", "missing.onnx", "--out", "x.engine"])
    assert result.exit_code == 1
    assert "Traceback" not in result.stdout


@pytest.mark.parametrize("raw", ["one,two", "0", "-1,2", ""])
def test_parse_batches_rejects_garbage(raw: str):
    with pytest.raises(typer.Exit):
        _parse_batches(raw)


def test_parse_batches_accepts_typical_values():
    assert _parse_batches("1,4,8") == [1, 4, 8]
    assert _parse_batches("1") == [1]
