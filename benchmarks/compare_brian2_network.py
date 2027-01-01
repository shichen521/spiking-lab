"""Cross-validate the recurrent LIF network against Brian2 (Euler).

Both simulators use identical connectivity (drawn once by
``spiking_lab.network.simulate_lif_network`` from ``seed``), Euler
integration for the membrane potential and the same discrete synaptic
update: ``i_syn <- i_syn * exp(-dt / tau_syn) + spikes @ weights``.

Brian2 integrates ``dI_syn/dt = -I_syn / tau_syn_eff`` with Euler, where
``tau_syn_eff = dt / (1 - exp(-dt / tau_syn))``.  With this effective time
constant the one-step Euler decay factor ``1 - dt / tau_syn_eff`` equals
``exp(-dt / tau_syn)`` exactly, so the two simulators implement the same
discrete map and their spike trains should match neuron by neuron.

Requires an importable ``brian2`` (``pip install brian2``).  Run from the
repository root with ``python benchmarks/compare_brian2_network.py``.  Writes
``benchmarks/results/brian2_network_crosscheck.json`` and exits non-zero if
the spike trains disagree.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spiking_lab.network import simulate_lif_network

# Parameters matching the defaults of simulate_lif_network (80 exc + 20 inh).
NETWORK_KW = dict(
    n_exc=80,
    n_inh=20,
    p_connect=0.1,
    weight_exc=0.1,
    weight_inh=0.5,
    i_bg=1.2,
    duration=300.0,
    dt=0.1,
    tau_m=20.0,
    tau_syn=5.0,
    v_rest=-65.0,
    v_reset=-70.0,
    v_th=-55.0,
    r_m=10.0,
    t_ref=2.0,
    seed=0,
)


def brian2_lif_network(weights: np.ndarray, params: dict):
    """Run the same recurrent LIF network in Brian2 and return spikes.

    ``weights[pre, post]`` is the signed current jump (nA) delivered to the
    postsynaptic neuron when ``pre`` spikes.  Returns ``(spike_times_ms,
    spike_neurons)`` sorted in the same (neuron, time) order as
    ``simulate_lif_network``.
    """
    from brian2 import (
        Mohm,
        NeuronGroup,
        SpikeMonitor,
        Synapses,
        amp,
        defaultclock,
        ms,
        mV,
        nA,
        run,
        start_scope,
    )

    dt_ms = params["dt"]
    tau_syn_ms = params["tau_syn"]
    # Euler factor 1 - dt/tau_syn_eff == exp(-dt/tau_syn) exactly.
    tau_syn_eff_ms = dt_ms / (1.0 - np.exp(-dt_ms / tau_syn_ms))

    start_scope()
    n_total = weights.shape[0]
    eqs = (
        "dv/dt = (-(v - v_rest) + r_m * (i_bg + I_syn)) / tau_m : volt "
        "(unless refractory)\n"
        "dI_syn/dt = -I_syn / tau_syn_eff : amp"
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
            "tau_syn_eff": tau_syn_eff_ms * ms,
            "r_m": params["r_m"] * Mohm,
            "i_bg": params["i_bg"] * nA,
            "t_ref": params["t_ref"] * ms,
        },
    )
    group.v = params["v_rest"] * mV
    group.I_syn = 0.0 * amp
    pre, post = np.nonzero(weights)
    synapses = Synapses(group, group, model="w : amp", on_pre="I_syn_post += w")
    synapses.connect(i=pre, j=post)
    synapses.w = weights[pre, post] * nA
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

    params = NETWORK_KW
    ours = simulate_lif_network(**params)
    t_ours, n_ours = _sorted_spikes(ours["spike_times"], ours["spike_neurons"])
    t_ref, n_ref = brian2_lif_network(ours["weights"], params)

    same_count = t_ours.size == t_ref.size
    pairs_match = bool(same_count and np.array_equal(n_ours, n_ref))
    max_time_diff = (
        float(np.max(np.abs(t_ours - t_ref))) if pairs_match and t_ours.size else None
    )
    counts_match = bool(
        np.array_equal(ours["counts"], np.bincount(n_ref, minlength=ours["counts"].size))
    )
    passed = bool(pairs_match and max_time_diff is not None and max_time_diff <= 1e-9
                  and counts_match)

    result = {
        "passed": passed,
        "brian2_version": brian2.__version__,
        "params": {k: (float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else v)
                   for k, v in params.items()},
        "tau_syn_eff_ms": float(params["dt"] / (1.0 - np.exp(-params["dt"] / params["tau_syn"]))),
        "ours_spike_count": int(t_ours.size),
        "brian2_spike_count": int(t_ref.size),
        "spike_pairs_match": pairs_match,
        "per_neuron_counts_match": counts_match,
        "max_abs_spike_time_diff_ms": max_time_diff,
    }
    out = Path(__file__).resolve().parent / "results" / "brian2_network_crosscheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"{'PASS' if passed else 'FAIL'}: network spikes={t_ours.size}/{t_ref.size} "
        f"pairs_match={pairs_match} counts_match={counts_match} "
        f"max|dt|={max_time_diff} ms -> {out}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
