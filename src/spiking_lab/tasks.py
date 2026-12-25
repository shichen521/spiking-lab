"""Toy SNN task: associative cue learning with STDP.

Neuron: leaky membrane potential v (dimensionless, rest 0), threshold 0.7,
decay tau=20 ms. Two input synapses; a cue delivers one presynaptic spike at
t=10 ms on its synapse. During training, a teacher forces a postsynaptic spike
at t=15 ms after cue 0, so pair (pre 10 -> post 15, dt=+5 ms) is LTP. Cue 1 is
never paired. After training, cue 0 alone should evoke a spike while cue 1
(weight unchanged at 0.5) should not.
"""

from __future__ import annotations

import numpy as np

from .stdp import simulate_stdp_synapses


def run_neuron(weights, cue_index, *, threshold=0.7, tau=20.0, dt=0.1,
               t_end=60.0, pre_time=10.0, weight_override=None):
    """Simulate the leaky output neuron for one cue; return spike times."""
    w = weights[cue_index] if weight_override is None else weight_override
    n = int(round(t_end / dt))
    v = 0.0
    spikes = []
    decay = np.exp(-dt / tau)
    for i in range(n):
        t = i * dt
        v *= decay
        if abs(t - pre_time) < dt * 0.5:
            v += w
        if v >= threshold:
            spikes.append(round(t, 3))
            v = 0.0
    return spikes


def run_associative_task(trials: int = 60, *, w0: float = 0.5,
                         a_plus: float = 0.01, a_minus: float = 0.0105,
                         tau_plus: float = 20.0, tau_minus: float = 20.0):
    """Train on 60 cue-0 trials (teacher post at 15 ms); return weights + tests."""
    w = [w0, w0]
    history = [{"trial": 0, "w": list(w)}]
    for k in range(trials):
        # Cue 0: pre on synapse 0 at 10 ms; teacher post at 15 ms -> dt=+5 LTP
        pre = [[10.0], []]
        r = simulate_stdp_synapses(
            pre, [15.0], w0=w,
            a_plus=a_plus, a_minus=a_minus,
            tau_plus=tau_plus, tau_minus=tau_minus,
        )
        w = [float(x) for x in r["w"]]
        history.append({"trial": k + 1, "w": list(w)})
    cue_a_spikes = run_neuron(w, 0)
    cue_b_spikes = run_neuron(w, 1)
    return {
        "trials": trials,
        "initial_w": [w0, w0],
        "final_w": w,
        "cue_a_spikes": cue_a_spikes,
        "cue_b_spikes": cue_b_spikes,
        "history": history,
    }
