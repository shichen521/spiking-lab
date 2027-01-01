"""Cross-validate the conductance-based LIF network against Brian2 (Euler).

Both simulators use the same signed conductance weight matrix
(``weights[pre, post]`` in microsiemens), exponential conductance decay
``g <- g * exp(-dt / tau) + spikes @ weights`` and Euler integration of the
membrane potential.  Brian2 integrates ``dg/dt = -g / tau_eff`` with Euler;
using ``tau_eff = dt / (1 - exp(-dt / tau))`` makes its one-step decay equal
``exp(-dt / tau)`` exactly.

Requires an importable ``brian2`` (``pip install brian2``).  Run from the
repository root with ``python benchmarks/compare_brian2_conductance.py``.
Writes ``benchmarks/results/brian2_conductance_crosscheck.json`` and exits
non-zero if the spike trains disagree.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spiking_lab.network import simulate_lif_network_conductance


CONDUCTANCE_KW = dict(
    n_exc=80,
    n_inh=20,
    p_connect=0.1,
    g_exc=0.01,
    g_inh=0.05,
    i_bg=1.2,
    duration=300.0,
    dt=0.1,
    tau_m=20.0,
    tau_exc=5.0,
    tau_inh=10.0,
    v_rest=-65.0,
    v_reset=-70.0,
    v_th=-55.0,
    r_m=10.0,
    t_ref=2.0,
    e_exc=0.0,
    e_inh=-80.0,
    seed=0,
)


def brian2_lif_network_conductance(weights: np.ndarray, params: dict):
    """Run the same conductance LIF network in Brian2 and return spikes.

    ``weights[pre, post]`` is the signed conductance increment in microsiemens
    (positive for excitatory presynaptic rows, negative for inhibitory rows).
    Returns ``(spike_times_ms, spike_neurons)`` sorted in (neuron, time) order.
    """
    from brian2 import (
        Mohm,
        NeuronGroup,
        SpikeMonitor,
        Synapses,
        defaultclock,
        ms,
        mV,
        nA,
        run,
        siemens,
        start_scope,
    )

    dt_ms = params["dt"]
    tau_exc_eff_ms = dt_ms / (1.0 - np.exp(-dt_ms / params["tau_exc"]))
    tau_inh_eff_ms = dt_ms / (1.0 - np.exp(-dt_ms / params["tau_inh"]))
    n_exc = params["n_exc"]

    start_scope()
    n_total = weights.shape[0]
    eqs = (
        "dv/dt = (-(v - v_rest) - r_m * ge * (v - e_exc) "
        "- r_m * gi * (v - e_inh) + r_m * i_bg) / tau_m : volt "
        "(unless refractory)\n"
        "dge/dt = -ge / tau_exc_eff : siemens\n"
        "dgi/dt = -gi / tau_inh_eff : siemens"
    )
    group = NeuronGroup(
        n_total,
        eqs,
        threshold="v >= v_th",
        reset="v = v_reset",
        refractory="t_ref",
        method="euler",
        namespace={
            "v_rest": params["v_rest"] * mV,
            "v_reset": params["v_reset"] * mV,
            "v_th": params["v_th"] * mV,
            "tau_m": params["tau_m"] * ms,
            "tau_exc_eff": tau_exc_eff_ms * ms,
            "tau_inh_eff": tau_inh_eff_ms * ms,
            "r_m": params["r_m"] * Mohm,
            "i_bg": params["i_bg"] * nA,
            "t_ref": params["t_ref"] * ms,
            "e_exc": params["e_exc"] * mV,
            "e_inh": params["e_inh"] * mV,
        },
    )
    group.v = params["v_rest"] * mV
    group.ge = 0.0 * siemens
    group.gi = 0.0 * siemens

    pre, post = np.nonzero(weights)
    exc_mask = pre < n_exc
    inh_mask = ~exc_mask
    if np.any(exc_mask):
        syn_exc = Synapses(
            group, group, model="w : siemens", on_pre="ge_post += w"
        )
        syn_exc.connect(i=pre[exc_mask], j=post[exc_mask])
        syn_exc.w = weights[pre[exc_mask], post[exc_mask]] * 1e-6 * siemens
    if np.any(inh_mask):
        syn_inh = Synapses(
            group, group, model="w : siemens", on_pre="gi_post += w"
        )
        syn_inh.connect(i=pre[inh_mask], j=post[inh_mask])
        syn_inh.w = -weights[pre[inh_mask], post[inh_mask]] * 1e-6 * siemens

    monitor = SpikeMonitor(group)
    defaultclock.dt = dt_ms * ms
    run(params["duration"] * ms)

    times = np.asarray(monitor.t / ms, dtype=float)
    neurons = np.asarray(monitor.i, dtype=int)
    order = np.lexsort((times, neurons))
    return times[order], neurons[order]


def _sorted_spikes(times: np.ndarray, neurons: np.ndarray):
    order = np.lexsort((times, neurons))
    return times[order], neurons[order].astype(int)


def main() -> int:
    import brian2

    params = CONDUCTANCE_KW
    ours = simulate_lif_network_conductance(**params)
    t_ours, n_ours = _sorted_spikes(ours["spike_times"], ours["spike_neurons"])
    t_ref, n_ref = brian2_lif_network_conductance(ours["weights"], params)

    same_count = t_ours.size == t_ref.size
    pairs_match = bool(same_count and np.array_equal(n_ours, n_ref))
    max_time_diff = (
        float(np.max(np.abs(t_ours - t_ref))) if pairs_match and t_ours.size else None
    )
    counts_match = bool(
        np.array_equal(ours["counts"], np.bincount(n_ref, minlength=ours["counts"].size))
    )
    passed = bool(
        t_ours.size > 0
        and pairs_match
        and max_time_diff is not None
        and max_time_diff <= 1e-9
        and counts_match
    )

    result = {
        "passed": passed,
        "brian2_version": brian2.__version__,
        "params": {
            k: (float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else v)
            for k, v in params.items()
        },
        "tau_exc_eff_ms": float(
            params["dt"] / (1.0 - np.exp(-params["dt"] / params["tau_exc"]))
        ),
        "tau_inh_eff_ms": float(
            params["dt"] / (1.0 - np.exp(-params["dt"] / params["tau_inh"]))
        ),
        "ours_spike_count": int(t_ours.size),
        "brian2_spike_count": int(t_ref.size),
        "spike_pairs_match": pairs_match,
        "per_neuron_counts_match": counts_match,
        "max_abs_spike_time_diff_ms": max_time_diff,
    }
    out = Path(__file__).resolve().parent / "results" / "brian2_conductance_crosscheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"{'PASS' if passed else 'FAIL'}: conductance network spikes="
        f"{t_ours.size}/{t_ref.size} pairs_match={pairs_match} "
        f"counts_match={counts_match} max|dt|={max_time_diff} ms -> {out}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
