"""Demo: homeostatic synaptic scaling after online network STDP.

Runs the dense current-based 80E+20I network STDP benchmark and then rescales
existing positive excitatory weights back to their initial mean, leaving zeros
and inhibitory weights unchanged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spiking_lab.homeostasis import homeostatic_synaptic_scaling  # noqa: E402
from spiking_lab.network import simulate_lif_network  # noqa: E402
from spiking_lab.plasticity import simulate_lif_network_stdp  # noqa: E402

N_EXC, N_INH = 80, 20


def main() -> None:
    params = {"n_exc": N_EXC, "n_inh": N_INH, "p_connect": 0.1, "duration": 300.0, "seed": 0}
    baseline = simulate_lif_network(**params)
    res = simulate_lif_network_stdp(**params)
    initial = np.asarray(res["initial_weights"], dtype=float)
    final = np.asarray(res["weights"], dtype=float)
    conn = initial[:N_EXC, :N_EXC] > 0.0
    initial_values = initial[:N_EXC, :N_EXC][conn]
    final_values = final[:N_EXC, :N_EXC][conn]
    target_mean = float(initial_values.mean())
    before_mean = float(final_values.mean())

    scaled = homeostatic_synaptic_scaling(final, N_EXC, target_mean, weight_max=1.0)
    out = scaled["weights"]
    out_values = out[:N_EXC, :N_EXC][conn]

    payload = {
        "description": "Homeostatic synaptic scaling after dense current-based LIF network STDP",
        "config": {"n_exc": N_EXC, "n_inh": N_INH, "p_connect": 0.1, "duration_ms": 300.0, "seed": 0},
        "stdp_spikes": {
            "baseline": int(len(baseline["spike_times"])),
            "stdp": int(len(res["spike_times"])),
        },
        "excitatory_weights": {
            "n_connected_plastic": int(conn.sum()),
            "initial_mean_nA": target_mean,
            "stdp_mean_nA": before_mean,
            "stdp_drift_pct": 100.0 * (before_mean - target_mean) / target_mean,
            "scaled_mean_nA": float(out_values.mean()),
            "scale_factor": float(scaled["scale"]),
            "mean_after_nA": float(scaled["mean_after"]),
            "n_scaled": int(scaled["n_scaled"]),
            "n_clipped": int(scaled["n_clipped"]),
            "min_after_nA": float(out_values.min()),
            "max_after_nA": float(out_values.max()),
        },
        "checks": {
            "mean_restored": bool(abs(scaled["mean_after"] - target_mean) < 1e-12),
            "zeros_unchanged": bool(np.array_equal(out[:N_EXC, :N_EXC] == 0.0, final[:N_EXC, :N_EXC] == 0.0)),
            "inhibitory_weights_unchanged": bool(
                np.array_equal(out[N_EXC:, :], final[N_EXC:, :])
                and np.array_equal(out[:N_EXC, N_EXC:], final[:N_EXC, N_EXC:])
            ),
            "bounds_respected": bool(out_values.min() >= 0.0 and out_values.max() <= 1.0),
        },
    }

    out_path = ROOT / "benchmarks" / "results" / "homeostasis_demo.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
