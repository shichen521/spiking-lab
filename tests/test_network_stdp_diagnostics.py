"""Consistency checks for network STDP diagnostic arrays in benchmark JSON."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONDUCTANCE_FILES = (
    "network_conductance_stdp_demo.json",
    "network_conductance_stdp_sparse_demo.json",
)
CURRENT_FILES = (
    "network_stdp_demo.json",
    "network_stdp_sparse_demo.json",
)


def _assert_diagnostics_match_summaries(filename: str, weight_unit: str) -> None:
    payload = json.loads(
        (ROOT / "benchmarks" / "results" / filename).read_text(encoding="utf-8")
    )
    diag = payload["diagnostics"]
    baseline_count = payload["baseline"]["spike_count"]
    stdp_count = payload["stdp"]["spike_count"]
    assert len(diag["baseline_time_ms"]) == baseline_count
    assert len(diag["baseline_neurons"]) == baseline_count
    assert len(diag["stdp_time_ms"]) == stdp_count
    assert len(diag["stdp_neurons"]) == stdp_count
    for key in ("baseline_time_ms", "stdp_time_ms"):
        times = np.asarray(diag[key], dtype=float)
        assert np.all(np.diff(times) >= 0.0)
        assert np.all((times >= 0.0) & (times <= diag["duration_ms"]))
    for key in ("baseline_neurons", "stdp_neurons"):
        neurons = np.asarray(diag[key], dtype=int)
        assert np.all((neurons >= 0) & (neurons < diag["n_neurons"]))
    initial = np.asarray(diag[f"initial_exc_weights_{weight_unit}"], dtype=float)
    final = np.asarray(diag[f"final_exc_weights_{weight_unit}"], dtype=float)
    assert initial.size == final.size
    assert initial.size == payload["connectivity"]["plastic_excitatory_synapses"]
    changed = int(np.count_nonzero(final != initial))
    assert changed == payload["stdp"]["changed_synapses"]
    delta = final - initial
    assert np.isclose(
        float(np.max(np.abs(delta))),
        payload["stdp"][f"max_abs_delta_{weight_unit}"],
    )
    assert np.isclose(
        float(delta.sum()), payload["stdp"][f"sum_delta_{weight_unit}"]
    )
    assert np.isclose(
        float(final.max()), payload["stdp"][f"max_exc_weight_{weight_unit}"]
    )
    # 诊断数组只含已连接的兴奋性边，而汇总 min_exc_weight_*
    # 是在完整 n_exc x n_exc 兴奋性矩阵（含未连接零项）上取的最小值。
    n_exc = payload["params"]["n_exc"]
    connected = payload["connectivity"]["plastic_excitatory_synapses"]
    if connected < n_exc * n_exc:
        assert payload["stdp"][f"min_exc_weight_{weight_unit}"] == 0.0
        assert float(final.min()) >= 0.0
    else:
        assert np.isclose(
            float(final.min()),
            payload["stdp"][f"min_exc_weight_{weight_unit}"],
        )


def test_network_stdp_diagnostics_match_summaries():
    for filename in CONDUCTANCE_FILES:
        _assert_diagnostics_match_summaries(filename, "uS")


def test_current_network_stdp_diagnostics_match_summaries():
    for filename in CURRENT_FILES:
        _assert_diagnostics_match_summaries(filename, "nA")
