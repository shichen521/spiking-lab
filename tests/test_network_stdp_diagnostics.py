"""Consistency checks for network STDP diagnostic arrays in benchmark JSON."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "network_conductance_stdp_demo.json",
    "network_conductance_stdp_sparse_demo.json",
)


def test_network_stdp_diagnostics_match_summaries():
    for filename in FILES:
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
        initial = np.asarray(diag["initial_exc_weights_uS"], dtype=float)
        final = np.asarray(diag["final_exc_weights_uS"], dtype=float)
        assert initial.size == final.size
        assert initial.size == payload["connectivity"]["plastic_excitatory_synapses"]
        changed = int(np.count_nonzero(final != initial))
        assert changed == payload["stdp"]["changed_synapses"]
        delta = final - initial
        assert np.isclose(
            float(np.max(np.abs(delta))), payload["stdp"]["max_abs_delta_uS"]
        )
        assert np.isclose(float(delta.sum()), payload["stdp"]["sum_delta_uS"])
        assert np.isclose(float(final.max()), payload["stdp"]["max_exc_weight_uS"])
        # 诊断数组只含已连接的兴奋性边，而汇总 min_exc_weight_uS
        # 是在完整 n_exc x n_exc 兴奋性矩阵（含未连接零项）上取的最小值。
        n_exc = payload["params"]["n_exc"]
        connected = payload["connectivity"]["plastic_excitatory_synapses"]
        if connected < n_exc * n_exc:
            assert payload["stdp"]["min_exc_weight_uS"] == 0.0
            assert float(final.min()) >= 0.0
        else:
            assert np.isclose(
                float(final.min()), payload["stdp"]["min_exc_weight_uS"]
            )
