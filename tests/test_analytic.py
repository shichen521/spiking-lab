"""Analytic LIF f-I check against the closed-form inter-spike interval."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from spiking_lab.models import simulate_lif


def _load_bench():
    bench = Path(__file__).resolve().parents[1] / "benchmarks" / "lif_analytic.py"
    spec = importlib.util.spec_from_file_location("lif_analytic", bench)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lif_isi_matches_analytic_formula():
    result = _load_bench().run()
    for row in result["rows"]:
        assert row["rel_error"] < 0.01, row


def test_lif_silent_at_or_below_rheobase():
    dt = 0.1
    for i_amp in (0.0, 0.5, 1.0):
        result = simulate_lif(np.full(20000, i_amp), dt=dt)
        assert result["spike_count"] == 0
