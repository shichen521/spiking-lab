"""Demo: long-run stability of online STDP with intermittent homeostatic scaling.

Runs the dense current-based 80E+20I network STDP benchmark for 3000 ms with an
imbalanced STDP amplitude ratio (``a_plus=0.02``, ``a_minus=0.01``) that causes
runaway potentiation without control, and compares it with the same network
under periodic homeostatic synaptic scaling of the E->E weights every 100 ms.

Reference: Turrigiano GG (2008) The self-tuning neuron: synaptic scaling of
excitatory synapses. Cell 135(3):422-435. doi:10.1016/j.cell.2008.10.008
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spiking_lab.plasticity import simulate_lif_network_stdp  # noqa: E402

N_EXC, N_INH = 80, 20
CONFIG = {
    "n_exc": N_EXC,
    "n_inh": N_INH,
    "p_connect": 0.1,
    "weight_exc": 0.1,
    "weight_inh": 0.5,
    "i_bg": 1.2,
    "duration": 3000.0,
    "dt": 0.1,
    "seed": 0,
    "a_plus": 0.02,
    "a_minus": 0.01,
    "tau_plus": 20.0,
    "tau_minus": 20.0,
    "w_min": 0.0,
    "w_max": 1.0,
}
HOMEOSTASIS = {"homeostasis_interval": 100.0, "homeostasis_target_mean": 0.1}


def _e2e_metrics(result) -> dict:
    initial = np.asarray(result["initial_weights"], dtype=float)
    final = np.asarray(result["weights"], dtype=float)
    conn = initial[:N_EXC, :N_EXC] > 0.0
    values = final[:N_EXC, :N_EXC][conn]
    return {
        "final_mean_over_initial_connections_nA": float(values.mean()),
        "final_positive_mean_nA": float(values[values > 0.0].mean()),
        "final_min_nA": float(values.min()),
        "final_max_nA": float(values.max()),
        "fraction_at_w_max": float(np.mean(np.isclose(values, CONFIG["w_max"]))),
        "n_connections": int(conn.sum()),
        "spikes": int(len(result["spike_times"])),
        "mean_rate_hz": float(result["rates"].mean()),
        "weight_updates": int(result["weight_updates"]),
    }


def main() -> None:
    free = simulate_lif_network_stdp(**CONFIG)
    controlled = simulate_lif_network_stdp(**CONFIG, **HOMEOSTASIS)
    initial = np.asarray(free["initial_weights"], dtype=float)
    conn = initial[:N_EXC, :N_EXC] > 0.0
    initial_mean = float(initial[:N_EXC, :N_EXC][conn].mean())

    free_metrics = _e2e_metrics(free)
    ctrl_metrics = _e2e_metrics(controlled)
    events = controlled["homeostasis_events"]
    target = HOMEOSTASIS["homeostasis_target_mean"]
    free_drift_pct = 100.0 * (free_metrics["final_positive_mean_nA"] - target) / target
    ctrl_drift_pct = 100.0 * (ctrl_metrics["final_positive_mean_nA"] - target) / target
    final = np.asarray(controlled["weights"], dtype=float)
    initial_inh = initial[N_EXC:, :]
    final_inh = final[N_EXC:, :]
    init_conn = initial[:N_EXC, :] > 0.0
    zeros_preserved = bool(np.all(final[:N_EXC, :][~init_conn] == 0.0))

    payload = {
        "description": (
            "Online homeostatic synaptic scaling inside the current-based LIF network "
            "STDP loop (dense 80E+20I, imbalanced STDP amplitudes)"
        ),
        "reference": "Turrigiano GG (2008) Cell 135(3):422-435 doi:10.1016/j.cell.2008.10.008",
        "config": CONFIG,
        "homeostasis": HOMEOSTASIS,
        "initial_excitatory_mean_nA": initial_mean,
        "uncontrolled_stdp": free_metrics,
        "controlled_stdp": ctrl_metrics,
        "weights": {
            "uncontrolled_drift_pct": free_drift_pct,
            "controlled_drift_pct": ctrl_drift_pct,
            "n_homeostasis_events": len(events),
            "event_times_ms": [event["time_ms"] for event in events],
            "events": events,
        },
        "checks": {
            "controlled_positive_mean_restored": bool(
                abs(ctrl_metrics["final_positive_mean_nA"] - target) <= 1e-9
            ),
            "uncontrolled_drifts_more": bool(
                abs(free_metrics["final_positive_mean_nA"] - target)
                > abs(ctrl_metrics["final_positive_mean_nA"] - target)
            ),
            "controlled_weights_in_bounds": bool(
                final[:N_EXC, :N_EXC][conn].min() >= CONFIG["w_min"]
                and final[:N_EXC, :N_EXC][conn].max() <= CONFIG["w_max"]
            ),
            "structural_zeros_preserved": zeros_preserved,
            "inhibitory_rows_unchanged": bool(np.array_equal(final_inh, initial_inh)),
            "all_weights_finite": bool(np.all(np.isfinite(final))),
        },
    }

    out_path = ROOT / "benchmarks" / "results" / "homeostasis_online_demo.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {k: payload[k] for k in ("initial_excitatory_mean_nA", "uncontrolled_stdp", "controlled_stdp", "checks")}
    summary["homeostasis"] = {
        "n_events": len(events),
        "uncontrolled_drift_pct": free_drift_pct,
        "controlled_drift_pct": ctrl_drift_pct,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
