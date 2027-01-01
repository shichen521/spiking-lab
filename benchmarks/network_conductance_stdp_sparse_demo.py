"""Demo: STDP in the sparse CSR conductance-based 80E+20I LIF network."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from spiking_lab.network import simulate_lif_network_conductance_sparse
from spiking_lab.plasticity import simulate_lif_network_conductance_stdp_sparse

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    params = dict(n_exc=80, n_inh=20, p_connect=0.1, duration=300.0, dt=0.1, seed=0)
    conductance = dict(
        g_exc=0.01,
        g_inh=0.05,
        i_bg=1.2,
        tau_exc=5.0,
        tau_inh=10.0,
        e_exc=0.0,
        e_inh=-80.0,
    )
    stdp = dict(
        a_plus=0.001,
        a_minus=0.00105,
        tau_plus=20.0,
        tau_minus=20.0,
        w_min=0.0,
        w_max=0.1,
    )
    baseline = simulate_lif_network_conductance_sparse(**params, **conductance)
    result = simulate_lif_network_conductance_stdp_sparse(
        **params, **conductance, **stdp
    )
    initial_sparse = result["initial_weights"]
    final_sparse = result["weights"]
    delta_sparse = result["weight_delta"]
    initial = initial_sparse.toarray()
    final = final_sparse.toarray()
    delta = delta_sparse.toarray()
    n_exc = params["n_exc"]
    exc_delta = delta[:n_exc, :]
    zero_mask = initial[:n_exc, :] == 0.0
    connected_exc = initial[:n_exc, :] > 0.0
    payload = {
        "params": {**params, **conductance, **stdp},
        "connectivity": {
            "matrix_format": "csr",
            "stored_synapses": int(initial_sparse.count_nonzero()),
            "plastic_excitatory_synapses": int(
                initial_sparse[:n_exc, :].count_nonzero()
            ),
        },
        "baseline": {
            "spike_count": int(len(baseline["spike_times"])),
            "mean_rate_hz": float(baseline["rates"].mean()),
        },
        "stdp": {
            "spike_count": int(len(result["spike_times"])),
            "mean_rate_hz": float(result["rates"].mean()),
            "weight_updates": int(result["weight_updates"]),
            "changed_synapses": int(np.count_nonzero(exc_delta)),
            "potentiated_synapses": int((exc_delta > 0.0).sum()),
            "depressed_synapses": int((exc_delta < 0.0).sum()),
            "max_abs_delta_uS": float(np.max(np.abs(exc_delta))),
            "sum_delta_uS": float(exc_delta.sum()),
            "min_exc_weight_uS": float(final[:n_exc, :].min()),
            "max_exc_weight_uS": float(final[:n_exc, :].max()),
        },
        "checks": {
            "weights_are_csr": bool(
                sparse.isspmatrix_csr(initial_sparse)
                and sparse.isspmatrix_csr(final_sparse)
                and sparse.isspmatrix_csr(delta_sparse)
            ),
            "inhibitory_weights_unchanged": bool(
                np.array_equal(final[n_exc:, :], initial[n_exc:, :])
            ),
            "no_new_connections": bool(np.all(final[:n_exc, :][zero_mask] == 0.0)),
            "bounds_respected": bool(
                np.all(final[:n_exc, :] >= stdp["w_min"])
                and np.all(final[:n_exc, :] <= stdp["w_max"])
            ),
            "weight_delta_consistent": bool(
                np.allclose(delta, final - initial)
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
            "initial_exc_weights_uS": initial[:n_exc, :][connected_exc].tolist(),
            "final_exc_weights_uS": final[:n_exc, :][connected_exc].tolist(),
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "network_conductance_stdp_sparse_demo.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
