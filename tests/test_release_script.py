"""Lightweight checks for the one-command release verification script."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "verify_release.py"


def _load_release_script():
    spec = importlib.util.spec_from_file_location("verify_release_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verify_release_cli_help():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "--outdir" in proc.stdout
    assert "smoke-test" in proc.stdout


def test_find_artifacts_requires_exactly_one_wheel_and_sdist(tmp_path):
    module = _load_release_script()
    wheel = tmp_path / "spiking_lab-0.1.0-py3-none-any.whl"
    sdist = tmp_path / "spiking_lab-0.1.0.tar.gz"
    wheel.write_bytes(b"wheel")
    sdist.write_bytes(b"sdist")
    assert module._find_artifacts(tmp_path) == (wheel, sdist)

    (tmp_path / "spiking_lab-0.2.0-py3-none-any.whl").write_bytes(b"second wheel")
    with pytest.raises(RuntimeError, match="expected exactly one"):
        module._find_artifacts(tmp_path)
