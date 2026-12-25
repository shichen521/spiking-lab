"""Deterministic numerical-stability checks (no optional dependencies)."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_bench():
    bench = Path(__file__).resolve().parents[1] / "benchmarks" / "dt_convergence.py"
    spec = importlib.util.spec_from_file_location("dt_convergence", bench)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hh_rk4_convergence_under_dt_refinement():
    mod = _load_bench()
    result = mod.run()
    rows = result["rows"]
    errors = [row["abs_error_mV"] for row in rows]
    # every halving of dt must reduce the error
    assert all(b < a for a, b in zip(errors, errors[1:]))
    # RK4 is fourth order: the observed convergence order should be ~4
    orders = [row["observed_order"] for row in rows[1:]]
    assert all(order > 3.5 for order in orders)
    assert 3.8 < orders[-1] < 4.2
