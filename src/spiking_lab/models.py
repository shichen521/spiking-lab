"""Spiking neuron models: LIF, Izhikevich, and Hodgkin-Huxley.

All simulations are deterministic for a fixed ``seed`` (noise is the only
stochastic term). Units: voltage in mV, time in ms, current in nA (LIF) /
uA/cm^2 (Izhikevich, HH).
"""

from __future__ import annotations

import numpy as np


def simulate_lif(
    current,
    dt: float = 0.1,
    tau_m: float = 20.0,
    v_rest: float = -65.0,
    v_reset: float = -70.0,
    v_th: float = -55.0,
    r_m: float = 10.0,
    t_ref: float = 2.0,
    noise_std: float = 0.0,
    seed: int = 0,
):
    """Leaky integrate-and-fire neuron (Euler, refractory period supported).

    dv/dt = (-(v - v_rest) + r_m * I) / tau_m

    Returns a dict with ``v`` (membrane potential trace), ``spike_times`` (ms),
    and ``spike_count``.
    """
    current = np.asarray(current, dtype=float)
    n = current.shape[0]
    rng = np.random.default_rng(seed)
    v = np.empty(n)
    v[0] = v_rest
    ref_until = -np.inf
    spike_times = []
    for i in range(n - 1):
        if i < ref_until:
            v[i + 1] = v_reset
            continue
        i_in = current[i]
        if noise_std > 0:
            i_in = i_in + rng.normal(0.0, noise_std)
        dv = (-(v[i] - v_rest) + r_m * i_in) / tau_m
        v[i + 1] = v[i] + dt * dv
        if v[i + 1] >= v_th:
            # Spike timestamps and the refractory boundary follow Brian2's
            # convention: the spike is attributed to the start of the step in
            # which the threshold was crossed, and the neuron may integrate
            # again t_ref after that step.
            spike_times.append(i * dt)
            v[i + 1] = v_reset
            ref_until = i + t_ref / dt
    return {
        "v": v,
        "spike_times": np.asarray(spike_times, dtype=float),
        "spike_count": len(spike_times),
    }


def simulate_izhikevich(
    current,
    dt: float = 0.1,
    a: float = 0.02,
    b: float = 0.2,
    c: float = -65.0,
    d: float = 8.0,
    v0: float = -65.0,
    seed: int = 0,
):
    """Izhikevich neuron (regular spiking default parameters).

    dv/dt = 0.04 v^2 + 5 v + 140 - u + I
    du/dt = a (b v - u)
    """
    current = np.asarray(current, dtype=float)
    n = current.shape[0]
    v = np.empty(n)
    u = np.empty(n)
    v[0] = v0
    u[0] = b * v0
    spike_times = []
    for i in range(n - 1):
        if v[i] >= 30.0:
            # Brian2 convention: the spike time is the start of the step
            # whose update crossed the threshold, i.e. the step before the
            # reset is applied here.
            spike_times.append((i - 1) * dt)
            v[i] = c
            u[i] = u[i] + d
        dv = 0.04 * v[i] ** 2 + 5.0 * v[i] + 140.0 - u[i] + current[i]
        du = a * (b * v[i] - u[i])
        v[i + 1] = v[i] + dt * dv
        u[i + 1] = u[i] + dt * du
    if v[-1] >= 30.0:
        spike_times.append((n - 2) * dt)
    return {
        "v": v,
        "u": u,
        "spike_times": np.asarray(spike_times, dtype=float),
        "spike_count": len(spike_times),
    }


def _hh_rates(v: float):
    def alpha_m(v):
        x = v + 40.0
        return 0.1 * x / (-np.expm1(-x / 10.0)) if abs(x) > 1e-9 else 1.0

    def beta_m(v):
        return 4.0 * np.exp(-(v + 65.0) / 18.0)

    def alpha_h(v):
        return 0.07 * np.exp(-(v + 65.0) / 20.0)

    def beta_h(v):
        return 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))

    def alpha_n(v):
        x = v + 55.0
        return 0.01 * x / (-np.expm1(-x / 10.0)) if abs(x) > 1e-9 else 0.1

    def beta_n(v):
        return 0.125 * np.exp(-(v + 65.0) / 80.0)

    am, bm = alpha_m(v), beta_m(v)
    ah, bh = alpha_h(v), beta_h(v)
    an, bn = alpha_n(v), beta_n(v)
    return am, bm, ah, bh, an, bn


def simulate_hh(
    current,
    dt: float = 0.01,
    c_m: float = 1.0,
    g_na: float = 120.0,
    g_k: float = 36.0,
    g_l: float = 0.3,
    e_na: float = 50.0,
    e_k: float = -77.0,
    e_l: float = -54.3,
    v0: float = -65.0,
    m0: float = 0.0529,
    h0: float = 0.5961,
    n0: float = 0.3177,
    spike_threshold: float = 0.0,
):
    """Hodgkin-Huxley (classic squid axon parameters, RK4 integration).

    C_m dv/dt = I - g_na m^3 h (v - e_na) - g_k n^4 (v - e_k) - g_l (v - e_l)
    """
    current = np.asarray(current, dtype=float)
    n_steps = current.shape[0]
    v_trace = np.empty(n_steps)
    v, m, h, n = v0, m0, h0, n0
    v_trace[0] = v
    spike_times = []
    prev_v = v

    def deriv(state, i_ext):
        vv, mm, hh, nn = state
        am, bm, ah, bh, an, bn = _hh_rates(vv)
        dv = (
            i_ext
            - g_na * mm**3 * hh * (vv - e_na)
            - g_k * nn**4 * (vv - e_k)
            - g_l * (vv - e_l)
        ) / c_m
        dm = am * (1.0 - mm) - bm * mm
        dh = ah * (1.0 - hh) - bh * hh
        dn = an * (1.0 - nn) - bn * nn
        return dv, dm, dh, dn

    state = (v, m, h, n)
    for i in range(n_steps - 1):
        i_ext = current[i]
        k1 = deriv(state, i_ext)
        k2 = deriv(tuple(s + 0.5 * dt * k for s, k in zip(state, k1)), i_ext)
        k3 = deriv(tuple(s + 0.5 * dt * k for s, k in zip(state, k2)), i_ext)
        k4 = deriv(tuple(s + dt * k for s, k in zip(state, k3)), i_ext)
        state = tuple(
            s + (dt / 6.0) * (a + 2 * b + 2 * c + d)
            for s, a, b, c, d in zip(state, k1, k2, k3, k4)
        )
        v_new = state[0]
        if prev_v < spike_threshold <= v_new:
            # Same convention as the other models (and Brian2): the spike is
            # attributed to the start of the step that crossed the threshold.
            spike_times.append(i * dt)
        prev_v = v_new
        v_trace[i + 1] = v_new
    return {
        "v": v_trace,
        "spike_times": np.asarray(spike_times, dtype=float),
        "spike_count": len(spike_times),
    }


def simulate_adex(
    current,
    dt: float = 0.1,
    c: float = 281.0,
    g_l: float = 30.0,
    e_l: float = -70.6,
    v_t: float = -50.4,
    delta_t: float = 2.0,
    tau_w: float = 144.0,
    a: float = 4.0,
    b: float = 80.5,
    v_reset: float = -70.6,
    v_peak: float = 0.0,
    t_ref: float = 2.0,
    noise_std: float = 0.0,
    seed: int = 0,
):
    """Adaptive exponential integrate-and-fire neuron (Euler integration).

    C dv/dt = -g_l (v - e_l) + g_l delta_t exp((v - v_t) / delta_t) - w + I
    tau_w dw/dt = a (v - e_l) - w

    Units: voltage mV, time ms, current pA, capacitance pF, conductance nS.
    On a spike the membrane potential is reset to ``v_reset`` and the
    adaptation current is incremented by ``b``.

    Returns a dict with ``v``, ``w``, ``spike_times`` (ms) and ``spike_count``.
    """
    current = np.asarray(current, dtype=float)
    n = current.shape[0]
    rng = np.random.default_rng(seed)
    v = np.empty(n)
    w = np.empty(n)
    v[0] = e_l
    w[0] = 0.0
    ref_until = -np.inf
    spike_times = []
    for i in range(n - 1):
        if i < ref_until:
            v[i + 1] = v_reset
            w[i + 1] = w[i] - dt * w[i] / tau_w
            continue
        i_in = current[i]
        if noise_std > 0:
            i_in = i_in + rng.normal(0.0, noise_std)
        dv = (
            -g_l * (v[i] - e_l)
            + g_l * delta_t * np.exp(np.clip((v[i] - v_t) / delta_t, -50.0, 25.0))
            - w[i]
            + i_in
        ) / c
        dw = (a * (v[i] - e_l) - w[i]) / tau_w
        v[i + 1] = v[i] + dt * dv
        w[i + 1] = w[i] + dt * dw
        if v[i + 1] >= v_peak:
            spike_times.append(i * dt)
            v[i + 1] = v_reset
            w[i + 1] = w[i + 1] + b
            ref_until = i + t_ref / dt
    return {
        "v": v,
        "w": w,
        "spike_times": np.asarray(spike_times, dtype=float),
        "spike_count": len(spike_times),
    }
