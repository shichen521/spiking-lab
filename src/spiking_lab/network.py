"""Deterministic small LIF network simulation (current-based synapses).

The network contains ``n_exc`` excitatory and ``n_inh`` inhibitory neurons.
Every neuron obeys the leaky integrate-and-fire equation used in
:func:`spiking_lab.models.simulate_lif`; recurrent connections are sampled
from a fixed seed and every presynaptic spike adds a current jump to each
connected postsynaptic neuron. The synaptic current decays exponentially
with ``tau_syn``.

Voltage is in mV, time in ms, current in nA (same convention as
``simulate_lif``).
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def _validate_network_params(
    n_exc,
    n_inh,
    p_connect,
    weight_exc,
    weight_inh,
    duration,
    dt,
    tau_m,
    tau_syn,
    t_ref,
):
    if n_exc < 0 or n_inh < 0:
        raise ValueError("n_exc and n_inh must be non-negative")
    if n_exc + n_inh == 0:
        raise ValueError("n_exc + n_inh must be positive")
    if dt <= 0 or duration <= 0:
        raise ValueError("duration and dt must be positive")
    if not 0.0 <= p_connect <= 1.0:
        raise ValueError("p_connect must be in [0, 1]")
    if tau_m <= 0 or tau_syn <= 0:
        raise ValueError("tau_m and tau_syn must be positive")
    if t_ref < 0:
        raise ValueError("t_ref must be non-negative")
    if weight_exc < 0 or weight_inh < 0:
        raise ValueError("weight_exc and weight_inh are magnitudes and must be non-negative")


def _simulate_network_dynamics(
    weights,
    n_total,
    *,
    i_bg,
    duration,
    dt,
    tau_m,
    tau_syn,
    v_rest,
    v_reset,
    v_th,
    r_m,
    t_ref,
):
    """Shared simulation loop for dense or scipy.sparse ``weights``."""
    n_steps = int(round(duration / dt))
    decay = np.exp(-dt / tau_syn)
    ref_steps = int(round(t_ref / dt))
    is_sparse = sparse.issparse(weights)

    v = np.full(n_total, float(v_rest))
    i_syn = np.zeros(n_total, dtype=float)
    ref = np.zeros(n_total, dtype=int)

    spike_neurons = []
    spike_times = []
    counts = np.zeros(n_total, dtype=int)

    for step in range(n_steps):
        active = ref == 0
        if np.any(active):
            dv = dt / tau_m * (
                -(v[active] - v_rest) + r_m * (i_bg + i_syn[active])
            )
            v[active] += dv
        spiked = active & (v >= v_th)
        if np.any(spiked):
            idx = np.nonzero(spiked)[0]
            spike_neurons.append(idx)
            spike_times.append(np.full(idx.size, step * dt))
            counts[idx] += 1
            v[idx] = v_reset
            ref[idx] = ref_steps
        if is_sparse:
            i_syn = i_syn * decay + weights.T @ spiked.astype(float)
        else:
            i_syn = i_syn * decay + spiked.astype(float) @ weights
        ref[ref > 0] -= 1

    if spike_neurons:
        spike_neurons_arr = np.concatenate(spike_neurons).astype(int)
        spike_times_arr = np.concatenate(spike_times).astype(float)
    else:
        spike_neurons_arr = np.array([], dtype=int)
        spike_times_arr = np.array([], dtype=float)

    rates = counts / (duration / 1000.0)
    return {
        "spike_times": spike_times_arr,
        "spike_neurons": spike_neurons_arr,
        "rates": rates,
        "counts": counts,
        "weights": weights,
        "v_final": v,
    }


def simulate_lif_network(
    n_exc: int = 80,
    n_inh: int = 20,
    p_connect: float = 0.1,
    weight_exc: float = 0.1,
    weight_inh: float = 0.5,
    i_bg: float = 1.2,
    duration: float = 300.0,
    dt: float = 0.1,
    tau_m: float = 20.0,
    tau_syn: float = 5.0,
    v_rest: float = -65.0,
    v_reset: float = -70.0,
    v_th: float = -55.0,
    r_m: float = 10.0,
    t_ref: float = 2.0,
    seed: int = 0,
):
    """Simulate a randomly connected LIF network.

    Parameters
    ----------
    n_exc, n_inh:
        Number of excitatory / inhibitory neurons.
    p_connect:
        Connection probability for every source-target pair (independent of
        source type and of self-connections).
    weight_exc, weight_inh:
        Magnitude (nA) of the synaptic current jump delivered to a postsynaptic
        neuron when an excitatory / inhibitory presynaptic neuron spikes.
        Excitatory inputs add current, inhibitory inputs subtract it.
    i_bg:
        Constant background current (nA) injected into every neuron.
    duration, dt:
        Total duration and integration step in ms.
    seed:
        Seed for the connectivity matrix.

    Returns
    -------
    dict
        ``spike_times`` (ms, sorted), ``spike_neurons`` (int indices),
        ``rates`` (Hz per neuron), ``counts`` (spikes per neuron),
        ``weights`` (``n_total x n_total`` matrix, ``weights[pre, post]``)
        and ``v_final``.
    """
    _validate_network_params(
        n_exc,
        n_inh,
        p_connect,
        weight_exc,
        weight_inh,
        duration,
        dt,
        tau_m,
        tau_syn,
        t_ref,
    )
    n_total = n_exc + n_inh
    rng = np.random.default_rng(seed)

    connect = rng.random((n_total, n_total)) < p_connect
    weights = np.zeros((n_total, n_total), dtype=float)
    weights[:n_exc, :] = np.where(
        connect[:n_exc, :], weight_exc, 0.0
    )
    weights[n_exc:, :] = np.where(
        connect[n_exc:, :], -weight_inh, 0.0
    )

    return _simulate_network_dynamics(
        weights,
        n_total,
        i_bg=i_bg,
        duration=duration,
        dt=dt,
        tau_m=tau_m,
        tau_syn=tau_syn,
        v_rest=v_rest,
        v_reset=v_reset,
        v_th=v_th,
        r_m=r_m,
        t_ref=t_ref,
    )


def simulate_lif_network_sparse(
    n_exc: int = 80,
    n_inh: int = 20,
    p_connect: float = 0.1,
    weight_exc: float = 0.1,
    weight_inh: float = 0.5,
    i_bg: float = 1.2,
    duration: float = 300.0,
    dt: float = 0.1,
    tau_m: float = 20.0,
    tau_syn: float = 5.0,
    v_rest: float = -65.0,
    v_reset: float = -70.0,
    v_th: float = -55.0,
    r_m: float = 10.0,
    t_ref: float = 2.0,
    seed: int = 0,
):
    """Sparse-connectivity LIF network for larger networks.

    Same dynamics and parameter semantics as :func:`simulate_lif_network`,
    but the connectivity is sampled directly as a sparse CSR matrix instead of
    materialising a dense ``n_total x n_total`` matrix. Each presynaptic row
    draws its out-degree from ``Binomial(n_total, p_connect)`` and then picks
    that many distinct postsynaptic targets uniformly, which is the same
    random-graph distribution as independent Bernoulli connections in
    :func:`simulate_lif_network`, while memory scales with the number of
    synapses instead of ``n_total ** 2``.

    Returns the same keys as :func:`simulate_lif_network`, except ``weights``
    is a ``scipy.sparse.csr_matrix`` (``weights[pre, post]``).
    """
    _validate_network_params(
        n_exc,
        n_inh,
        p_connect,
        weight_exc,
        weight_inh,
        duration,
        dt,
        tau_m,
        tau_syn,
        t_ref,
    )
    n_total = n_exc + n_inh
    rng = np.random.default_rng(seed)

    degrees = rng.binomial(n_total, p_connect, size=n_total)
    row_blocks = []
    col_blocks = []
    for pre in range(n_total):
        k = int(degrees[pre])
        if k == 0:
            continue
        cols = rng.choice(n_total, size=k, replace=False)
        col_blocks.append(cols)
        row_blocks.append(np.full(k, pre, dtype=int))
    if row_blocks:
        rows = np.concatenate(row_blocks)
        cols = np.concatenate(col_blocks)
    else:
        rows = np.array([], dtype=int)
        cols = np.array([], dtype=int)
    data = np.where(rows < n_exc, weight_exc, -weight_inh).astype(float)
    weights = sparse.csr_matrix((data, (rows, cols)), shape=(n_total, n_total))

    return _simulate_network_dynamics(
        weights,
        n_total,
        i_bg=i_bg,
        duration=duration,
        dt=dt,
        tau_m=tau_m,
        tau_syn=tau_syn,
        v_rest=v_rest,
        v_reset=v_reset,
        v_th=v_th,
        r_m=r_m,
        t_ref=t_ref,
    )
