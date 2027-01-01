#!/usr/bin/env python3
"""One-command release verification for spiking-lab.

Builds a wheel and sdist, runs the test suite from the extracted sdist, then
installs the wheel into a fresh venv and smoke-tests the public sparse STDP
entry point and its import provenance.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PASS_MARKER = "SPIKING_LAB_RELEASE_VERIFY: PASS"
REQUIRED_MODULES = ("build", "pytest", "numpy", "scipy")


def _safe_print(text: str) -> None:
    """Print captured child output without crashing on narrow console code pages."""
    if not text:
        return
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        sys.stdout.flush()
        sys.stdout.buffer.write((text + "\n").encode(encoding, errors="replace"))
        sys.stdout.buffer.flush()


def _run(
    cmd: list[str],
    cwd: Path,
    *,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    if proc.stdout:
        _safe_print(proc.stdout.rstrip())
    if proc.stderr:
        _safe_print(proc.stderr.rstrip())
    return proc


def _check(
    cmd: list[str],
    cwd: Path,
    *,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = _run(cmd, cwd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed with exit code {proc.returncode}: {' '.join(cmd)}"
        )
    return proc


def _find_artifacts(outdir: Path) -> tuple[Path, Path]:
    wheels = sorted(outdir.glob("spiking_lab-*.whl"))
    sdists = sorted(outdir.glob("spiking_lab-*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise RuntimeError(
            "expected exactly one spiking_lab wheel and one sdist in "
            f"{outdir}; found wheels={len(wheels)} sdists={len(sdists)}"
        )
    return wheels[0], sdists[0]


def _extract_sdist(sdist: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=False)
    with tarfile.open(sdist) as archive:
        try:
            archive.extractall(dest, filter="data")
        except TypeError:  # Python 3.10/3.11 without extraction filters
            archive.extractall(dest)
    roots = [
        path
        for path in dest.iterdir()
        if path.is_dir() and (path / "pyproject.toml").is_file()
    ]
    if len(roots) != 1:
        raise RuntimeError(f"expected one extracted sdist root in {dest}, got {roots}")
    return roots[0]


def _release_outdir(root: Path, explicit: str | None) -> Path:
    if explicit is not None:
        outdir = Path(explicit).resolve()
        if outdir.exists():
            raise RuntimeError(f"output directory already exists: {outdir}")
        outdir.mkdir(parents=True)
        return outdir
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    outdir = root / "tmp" / f"release-verify-{stamp}"
    counter = 1
    while outdir.exists():
        outdir = root / "tmp" / f"release-verify-{stamp}-{counter}"
        counter += 1
    outdir.mkdir(parents=True)
    return outdir


def _smoke_code() -> str:
    return "\n".join(
        [
            "import json, sys",
            "from importlib.metadata import version",
            "from pathlib import Path",
            "import spiking_lab",
            "from spiking_lab import plasticity as p",
            "venv_root = Path(sys.argv[1]).resolve()",
            "module_path = Path(p.__file__).resolve()",
            "assert module_path.is_relative_to(venv_root), module_path",
            "names = ('simulate_lif_network_stdp', 'simulate_lif_network_stdp_sparse', "
            "'simulate_lif_network_conductance_stdp', "
            "'simulate_lif_network_conductance_stdp_sparse', "
            "'_simulate_stdp_dynamics', '_simulate_conductance_stdp_dynamics')",
            "assert all(callable(getattr(p, name)) for name in names)",
            "res = p.simulate_lif_network_stdp_sparse(",
            "    n_exc=15, n_inh=15, p_connect=0.3, duration=50.0, seed=0,",
            "    a_plus=0.0, a_minus=0.0)",
            "expected = {'weights', 'initial_weights', 'weight_delta', 'weight_updates', "
            "'spike_times', 'spike_neurons', 'v_final', 'counts', 'rates', "
            "'homeostasis_events'}",
            "assert set(res) == expected, sorted(res)",
            "assert res['homeostasis_events'] == []",
            "weights = res['weights']",
            "assert getattr(weights, 'format', None) == 'csr'",
            "assert tuple(weights.shape) == (30, 30)",
            "assert float(res['weight_updates']) == 0.0",
            "assert len(res['counts']) == 30",
            "assert int(sum(res['counts'])) == len(res['spike_times']) == len(res['spike_neurons'])",
            "assert len(res['spike_times']) > 0",
            "cres = p.simulate_lif_network_conductance_stdp_sparse(",
            "    n_exc=15, n_inh=15, p_connect=0.3, duration=50.0, seed=0,",
            "    a_plus=0.0, a_minus=0.0, homeostasis_interval=25.0,",
            "    homeostasis_target_mean=0.02)",
            "cevents = cres['homeostasis_events']",
            "assert len(cevents) == 2, cevents",
            "assert abs(cevents[-1]['mean_after'] - 0.02) < 1e-9",
            "cweights = cres['weights']",
            "assert getattr(cweights, 'format', None) == 'csr'",
            "assert tuple(cweights.shape) == (30, 30)",
            "assert float(cres['weight_updates']) == 0.0",
            "cblock = cweights[:15, :15]",
            "cvalues = cblock.data[cblock.data > 0.0]",
            "assert abs(float(cvalues.mean()) - 0.02) < 1e-9",
            "print(json.dumps({",
            "    'version': version('spiking-lab'),",
            "    'module': str(module_path),",
            "    'keys': sorted(res),",
            "    'weights_format': weights.format,",
            "    'shape': list(weights.shape),",
            "    'weight_updates': float(res['weight_updates']),",
            "    'spikes': len(res['spike_times']),",
            "    'conductance_events': len(cevents),",
            "    'conductance_mean_after_uS': float(cvalues.mean()),",
            "}))",
        ]
    )


def verify(root: Path = ROOT, explicit_outdir: str | None = None) -> None:
    missing = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f"missing modules {', '.join(missing)}; launch with a Python that has "
            "build, pytest, numpy and scipy (for example `py -3 verify_release.py`)"
        )

    outdir = _release_outdir(root, explicit_outdir)
    print(f"release verify directory: {outdir}", flush=True)
    _check(
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--wheel",
            "--sdist",
            "--outdir",
            str(outdir),
        ],
        root,
    )
    wheel, sdist = _find_artifacts(outdir)

    sdist_root = _extract_sdist(sdist, outdir / "sdist")
    sdist_env = os.environ.copy()
    src_path = str(sdist_root / "src")
    old_pythonpath = sdist_env.get("PYTHONPATH")
    sdist_env["PYTHONPATH"] = src_path + (
        os.pathsep + old_pythonpath if old_pythonpath else ""
    )
    sdist_env["PYTHONDONTWRITEBYTECODE"] = "1"
    sdist_env["PYTHONIOENCODING"] = "utf-8"
    sdist_env["PYTHONUTF8"] = "1"
    tests = _check(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests",
            "-o",
            "addopts=",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        sdist_root,
        env=sdist_env,
    )

    clean_env = os.environ.copy()
    clean_env.pop("PYTHONPATH", None)
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
    clean_env["PYTHONIOENCODING"] = "utf-8"
    clean_env["PYTHONUTF8"] = "1"
    venv_dir = outdir / "venv"
    _check(
        [sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)],
        outdir,
        env=clean_env,
    )
    venv_python = (
        venv_dir / "Scripts" / "python.exe"
        if os.name == "nt"
        else venv_dir / "bin" / "python"
    )
    if not venv_python.is_file():
        raise RuntimeError(f"venv python not found: {venv_python}")
    _check(
        [str(venv_python), "-m", "pip", "install", "--no-deps", "--no-index", str(wheel)],
        outdir,
        env=clean_env,
    )
    smoke = _check(
        [str(venv_python), "-c", _smoke_code(), str(venv_dir)],
        outdir,
        env=clean_env,
    )
    smoke_lines = [line for line in smoke.stdout.splitlines() if line.startswith("{")]
    if not smoke_lines:
        raise RuntimeError("wheel smoke did not print a JSON summary")
    smoke_json = json.loads(smoke_lines[-1])
    passed_lines = [
        line.strip() for line in tests.stdout.splitlines() if " passed" in line
    ]
    if not passed_lines:
        raise RuntimeError("sdist pytest output did not contain a passed summary")

    print(f"wheel: {wheel.name} ({wheel.stat().st_size:,} B)")
    print(f"sdist: {sdist.name} ({sdist.stat().st_size:,} B)")
    print(f"sdist tests: {passed_lines[-1]}")
    print(f"wheel smoke: {json.dumps(smoke_json)}")
    print(PASS_MARKER)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build wheel/sdist, run tests from the extracted sdist, and smoke-test "
            "the wheel in a fresh venv."
        )
    )
    parser.add_argument(
        "--outdir",
        default=None,
        help="New directory for release artifacts (default: tmp/release-verify-<timestamp>)",
    )
    args = parser.parse_args(argv)
    try:
        verify(ROOT, args.outdir)
    except Exception as exc:  # noqa: BLE001 - CLI reports the actionable failure
        print(f"SPIKING_LAB_RELEASE_VERIFY: FAIL ({exc})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
