"""Demo: online pair-based STDP in the sparse CSR 800E+200I LIF network."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from spiking_lab.network import simulate_lif_network_sparse
from spiking_lab.plasticity import simulate_lif_network_stdp_sparse

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    params = dict(n_exc=800, n_inh=200, p_connect=0.1, duration=100.0, dt=0.1, seed=0)
    baseline = simulate_lif_network_sparse(**params)
    result = simulate_lif_network_stdp_sparse(
        **params,
        a_plus=0.01,
        a_minus=0.0105,
        tau_plus=20.0,
        tau_minus=20.0,
        w_min=0.0,
        w_max=1.0,
    )
    initial = result["initial_weights"].toarray()
    final = result["weights"].toarray()
    delta = result["weight_delta"].toarray()[: params["n_exc"], :]
    zero_mask = initial[: params["n_exc"], :] == 0.0
    connected_exc = initial[: params["n_exc"], :] > 0.0
    payload = {
        "params": {
            **params,
            "a_plus": 0.01,
            "a_minus": 0.0105,
            "tau_plus": 20.0,
            "tau_minus": 20.0,
            "w_min": 0.0,
            "w_max": 1.0,
        },
        "connectivity": {
            "matrix_format": "csr",
            "stored_synapses": int(result["initial_weights"].nnz),
            "plastic_excitatory_synapses": int(
                result["initial_weights"][: params["n_exc"], :].count_nonzero()
            ),
            "csr_format": bool(sparse.isspmatrix_csr(result["weights"])),
        },
        "baseline": {
            "spike_count": int(len(baseline["spike_times"])),
            "mean_rate_hz": float(baseline["rates"].mean()),
        },
        "stdp": {
            "spike_count": int(len(result["spike_times"])),
            "mean_rate_hz": float(result["rates"].mean()),
            "weight_updates": int(result["weight_updates"]),
            "changed_synapses": int(np.count_nonzero(delta)),
            "potentiated_synapses": int((delta > 0.0).sum()),
            "depressed_synapses": int((delta < 0.0).sum()),
            "max_abs_delta_nA": float(np.max(np.abs(delta))),
            "sum_delta_nA": float(delta.sum()),
            "min_exc_weight_nA": float(final[: params["n_exc"], :].min()),
            "max_exc_weight_nA": float(final[: params["n_exc"], :].max()),
        },
        "checks": {
            "inhibitory_weights_unchanged": bool(
                np.array_equal(final[params["n_exc"] :, :], initial[params["n_exc"] :, :])
            ),
            "no_new_connections": bool(np.all(final[: params["n_exc"], :][zero_mask] == 0.0)),
            "bounds_respected": bool(
                np.all(final[: params["n_exc"], :] >= 0.0)
                and np.all(final[: params["n_exc"], :] <= 1.0)
            ),
        },
        "diagnostics": {
            "bin_ms": 10.0,
            "n_neurons": int(params["n_exc"] + params["n_inh"]),
            "duration_ms": float(params["duration"]),
            "baseline_time_ms": baseline["spike_times"].astype(float).tolist(),
            "baseline_neurons": baseline["spike_neurons"].astype(int).tolist(),
            "stdp_time_ms": result["spike_times"].astype(float).tolist(),
            "stdp_neurons": result["spike_neurons"].astype(int).tolist(),
            "initial_exc_weights_nA": initial[: params["n_exc"], :][
                connected_exc
            ].tolist(),
            "final_exc_weights_nA": final[: params["n_exc"], :][
                connected_exc
            ].tolist(),
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "network_stdp_sparse_demo.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
