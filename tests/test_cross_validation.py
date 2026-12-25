"""Cross-checks against an independent simulator (skipped if brian2 absent)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("brian2")

from spiking_lab.models import simulate_lif


def test_lif_matches_brian2_euler():
    bench = Path(__file__).resolve().parents[1] / "benchmarks" / "compare_brian2_lif.py"
    spec = importlib.util.spec_from_file_location("compare_brian2_lif", bench)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    n, dt, i_na = 2000, 0.1, 1.5
    ours = simulate_lif(np.full(n, i_na), dt=dt)
    v_ref, spikes_ref = mod.brian2_lif(n=n, dt_ms=dt, i_na=i_na)

    assert np.max(np.abs(np.asarray(ours["v"]) - v_ref)) < 1e-9
    assert len(ours["spike_times"]) == len(spikes_ref) == 7
    assert np.max(np.abs(ours["spike_times"] - spikes_ref)) < 1e-9
