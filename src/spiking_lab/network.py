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


def _sample_network_weights(
    n_exc,
    n_inh,
    p_connect,
    weight_exc,
    weight_inh,
    seed,
    *,
    sparse_weights,
):
    """Sample signed ``weights[pre, post]`` (positive exc, negative inh).

    The dense branch draws the full Bernoulli adjacency matrix at once. The
    sparse branch draws each row's out-degree from ``Binomial(n_total,
    p_connect)`` and then that many distinct targets uniformly, which has the
    same distribution as independent Bernoulli entries but avoids O(N^2)
    storage.
    """
    n_total = n_exc + n_inh
    rng = np.random.default_rng(seed)
    if sparse_weights:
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
        return sparse.csr_matrix((data, (rows, cols)), shape=(n_total, n_total))

    connect = rng.random((n_total, n_total)) < p_connect
    weights = np.zeros((n_total, n_total), dtype=float)
    weights[:n_exc, :] = np.where(connect[:n_exc, :], weight_exc, 0.0)
    weights[n_exc:, :] = np.where(connect[n_exc:, :], -weight_inh, 0.0)
    return weights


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
    weights = _sample_network_weights(
        n_exc,
        n_inh,
        p_connect,
        weight_exc,
        weight_inh,
        seed,
        sparse_weights=False,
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
    weights = _sample_network_weights(
        n_exc,
        n_inh,
        p_connect,
        weight_exc,
        weight_inh,
        seed,
        sparse_weights=True,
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


def _validate_conductance_params(
    n_exc,
    n_inh,
    p_connect,
    g_exc,
    g_inh,
    duration,
    dt,
    tau_m,
    tau_exc,
    tau_inh,
    t_ref,
    e_exc,
    e_inh,
):
    _validate_network_params(
        n_exc,
        n_inh,
        p_connect,
        g_exc,
        g_inh,
        duration,
        dt,
        tau_m,
        tau_exc,
        t_ref,
    )
    if tau_inh <= 0:
        raise ValueError("tau_inh must be positive")
    if not (np.isfinite(e_exc) and np.isfinite(e_inh)):
        raise ValueError("e_exc and e_inh must be finite")


def _simulate_conductance_dynamics(
    weights,
    n_exc,
    n_total,
    *,
    i_bg,
    duration,
    dt,
    tau_m,
    tau_exc,
    tau_inh,
    v_rest,
    v_reset,
    v_th,
    r_m,
    t_ref,
    e_exc,
    e_inh,
):
    """Shared simulation loop for conductance-based dense or sparse weights.

    ``weights`` stores peak conductance increments in microsiemens:
    positive on excitatory presynaptic rows, negative on inhibitory rows.
    With ``r_m`` in MOhm, ``r_m * g`` (MOhm * uS) is dimensionless, so
    ``r_m * g_e * (v - e_exc)`` has units of mV.
    """
    n_steps = int(round(duration / dt))
    decay_exc = np.exp(-dt / tau_exc)
    decay_inh = np.exp(-dt / tau_inh)
    ref_steps = int(round(t_ref / dt))

    w_exc = weights[:n_exc, :]
    w_inh_abs = -weights[n_exc:, :]

    v = np.full(n_total, float(v_rest))
    g_e = np.zeros(n_total, dtype=float)
    g_i = np.zeros(n_total, dtype=float)
    ref = np.zeros(n_total, dtype=int)

    spike_neurons = []
    spike_times = []
    counts = np.zeros(n_total, dtype=int)

    for step in range(n_steps):
        active = ref == 0
        if np.any(active):
            dv = dt / tau_m * (
                -(v[active] - v_rest)
                - r_m * g_e[active] * (v[active] - e_exc)
                - r_m * g_i[active] * (v[active] - e_inh)
                + r_m * i_bg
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

        g_e = g_e * decay_exc + spiked[:n_exc].astype(float) @ w_exc
        g_i = g_i * decay_inh + spiked[n_exc:].astype(float) @ w_inh_abs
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


def simulate_lif_network_conductance(
    n_exc: int = 80,
    n_inh: int = 20,
    p_connect: float = 0.1,
    g_exc: float = 0.01,
    g_inh: float = 0.05,
    i_bg: float = 1.2,
    duration: float = 300.0,
    dt: float = 0.1,
    tau_m: float = 20.0,
    tau_exc: float = 5.0,
    tau_inh: float = 10.0,
    v_rest: float = -65.0,
    v_reset: float = -70.0,
    v_th: float = -55.0,
    r_m: float = 10.0,
    t_ref: float = 2.0,
    e_exc: float = 0.0,
    e_inh: float = -80.0,
    seed: int = 0,
):
    """Simulate a randomly connected conductance-based LIF network.

    Unlike :func:`simulate_lif_network` (current jumps), each presynaptic
    spike increments a postsynaptic conductance (microsiemens) that decays
    exponentially and drives the membrane through its reversal potential:

    ``tau_m dv/dt = -(v - v_rest) - r_m g_e (v - e_exc) - r_m g_i (v - e_inh)
    + r_m i_bg``

    with ``r_m`` in MOhm and conductances in uS. Excitatory presynaptic
    neurons add ``g_exc``; inhibitory neurons add ``g_inh``. Conductance
    weights have the same dense sampled Bernoulli topology and random seed
    convention as :func:`simulate_lif_network`.

    Returns
    -------
    dict
        Same keys as :func:`simulate_lif_network`; ``weights`` is the signed
        conductance-increment matrix in uS (``weights[pre, post]``).
    """
    _validate_conductance_params(
        n_exc,
        n_inh,
        p_connect,
        g_exc,
        g_inh,
        duration,
        dt,
        tau_m,
        tau_exc,
        tau_inh,
        t_ref,
        e_exc,
        e_inh,
    )
    n_total = n_exc + n_inh
    weights = _sample_network_weights(
        n_exc,
        n_inh,
        p_connect,
        g_exc,
        g_inh,
        seed,
        sparse_weights=False,
    )
    return _simulate_conductance_dynamics(
        weights,
        n_exc,
        n_total,
        i_bg=i_bg,
        duration=duration,
        dt=dt,
        tau_m=tau_m,
        tau_exc=tau_exc,
        tau_inh=tau_inh,
        v_rest=v_rest,
        v_reset=v_reset,
        v_th=v_th,
        r_m=r_m,
        t_ref=t_ref,
        e_exc=e_exc,
        e_inh=e_inh,
    )


def simulate_lif_network_conductance_sparse(
    n_exc: int = 80,
    n_inh: int = 20,
    p_connect: float = 0.1,
    g_exc: float = 0.01,
    g_inh: float = 0.05,
    i_bg: float = 1.2,
    duration: float = 300.0,
    dt: float = 0.1,
    tau_m: float = 20.0,
    tau_exc: float = 5.0,
    tau_inh: float = 10.0,
    v_rest: float = -65.0,
    v_reset: float = -70.0,
    v_th: float = -55.0,
    r_m: float = 10.0,
    t_ref: float = 2.0,
    e_exc: float = 0.0,
    e_inh: float = -80.0,
    seed: int = 0,
):
    """Sparse CSR version of :func:`simulate_lif_network_conductance`.

    Connectivity is sampled as sparse CSR weights (memory O(synapses));
    dynamics are identical to the dense conductance network for the same
    weight matrix.
    """
    _validate_conductance_params(
        n_exc,
        n_inh,
        p_connect,
        g_exc,
        g_inh,
        duration,
        dt,
        tau_m,
        tau_exc,
        tau_inh,
        t_ref,
        e_exc,
        e_inh,
    )
    n_total = n_exc + n_inh
    weights = _sample_network_weights(
        n_exc,
        n_inh,
        p_connect,
        g_exc,
        g_inh,
        seed,
        sparse_weights=True,
    )
    return _simulate_conductance_dynamics(
        weights,
        n_exc,
        n_total,
        i_bg=i_bg,
        duration=duration,
        dt=dt,
        tau_m=tau_m,
        tau_exc=tau_exc,
        tau_inh=tau_inh,
        v_rest=v_rest,
        v_reset=v_reset,
        v_th=v_th,
        r_m=r_m,
        t_ref=t_ref,
        e_exc=e_exc,
        e_inh=e_inh,
    )
