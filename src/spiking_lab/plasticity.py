"""Online spike-timing-dependent plasticity in a LIF network.

The network is the dense current-based LIF network from
:mod:`spiking_lab.network`: ``n_exc`` excitatory and ``n_inh`` inhibitory
neurons, random connectivity sampled from a fixed seed. Only excitatory
corticocortical synapses (``pre < n_exc``, including connections onto
inhibitory neurons) are plastic; inhibitory weights are fixed and zero
connections do not become structural connections.

The plasticity rule is the classic pair-based exponential STDP expressed with
one pre-synaptic trace ``x`` and one post-synaptic trace ``y``:

* pre-synaptic spikes increment ``x``; it decays as ``exp(-dt / tau_plus)``;
* post-synaptic spikes increment ``y``; it decays as ``exp(-dt / tau_minus)``;
* when neuron ``i`` spikes, every connected excitatory afferent ``j`` receives
  ``+a_plus * x_j`` (causal pre->post pairs);
* when excitatory neuron ``j`` spikes, each connected target ``i`` receives
  ``-a_minus * y_i`` (anti-causal post->pre pairs);
* weights are clipped to ``[w_min, w_max]`` after every update.

Traces are decayed before a step's spike detection and incremented after the
weight update, so spikes in the same time step (zero-lag pairs) produce no
change. This is a minimal online realization of the pair rule in
:mod:`spiking_lab.stdp` for a recurrent network.

The current-based and conductance-based dense and sparse functions optionally
enable the all-to-all triplet rule of Pfister and Gerstner (2006): two slow
traces (pre ``r2`` with ``tau_plus_triplet``, post ``o2`` with
``tau_minus_triplet``) add the two-pre/one-post and one-pre/two-post
contributions ``a3_plus`` and ``a3_minus`` on top of the pair terms
``a_plus`` and ``a_minus``. With the triplet amplitudes left at ``None`` the
pair-only behaviour is unchanged.

The current-based and conductance-based dense and sparse functions optionally enable
dopamine-modulated (three-factor) STDP following the structure of Izhikevich
(2007): pair/triplet STDP increments accumulate in a per-edge eligibility
trace ``c`` that decays with ``eligibility_tau``; a global dopamine
concentration ``n`` jumps by ``dopamine_amount`` at each ``dopamine_times``
release (or by signed ``dopamine_deltas`` at each step) and decays with ``dopamine_tau``; weights integrate
``dw/dt = c * (n - dopamine_baseline)``. Structural plasticity is still not
implemented.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .homeostasis import homeostatic_synaptic_scaling
from .network import (
    _sample_network_weights,
    _validate_conductance_params,
    _validate_network_params,
)


def _validate_stdp_params(a_plus, a_minus, tau_plus, tau_minus, w_min, w_max):
    if a_plus < 0 or a_minus < 0:
        raise ValueError("a_plus and a_minus must be non-negative")
    if tau_plus <= 0 or tau_minus <= 0:
        raise ValueError("tau_plus and tau_minus must be positive")
    if w_min < 0 or w_min > w_max:
        raise ValueError("weights bounds must satisfy 0 <= w_min <= w_max")


def _validate_triplet_params(
    a3_plus, a3_minus, tau_plus_triplet, tau_minus_triplet
):
    """Validate optional all-to-all triplet STDP settings.

    Returns ``True`` when triplet terms are enabled (both ``a3_plus`` and
    ``a3_minus`` given) and ``False`` when both are ``None`` (pair-only mode).
    """
    if a3_plus is None and a3_minus is None:
        return False
    if (a3_plus is None) != (a3_minus is None):
        raise ValueError("a3_plus and a3_minus must be set together")
    a3p = float(a3_plus)
    a3m = float(a3_minus)
    if not np.isfinite(a3p) or not np.isfinite(a3m) or a3p < 0.0 or a3m < 0.0:
        raise ValueError("a3_plus and a3_minus must be finite and non-negative")
    if (
        not np.isfinite(tau_plus_triplet)
        or not np.isfinite(tau_minus_triplet)
        or tau_plus_triplet <= 0.0
        or tau_minus_triplet <= 0.0
    ):
        raise ValueError(
            "tau_plus_triplet and tau_minus_triplet must be finite and positive"
        )
    return True


def _validate_reward_params(
    dopamine_times,
    dopamine_amount,
    dopamine_baseline,
    dopamine_tau,
    eligibility_tau,
    duration,
    dt,
):
    """Validate optional dopamine-modulated (three-factor) STDP settings.

    Returns ``None`` when ``dopamine_times`` is ``None`` (direct STDP, reward
    modulation disabled). Otherwise returns
    ``(release_counts, amount, baseline, dopamine_tau, eligibility_tau)`` where
    ``release_counts`` is an integer array of length ``round(duration / dt)``
    counting how many release times snap to each simulation step.
    """
    if dopamine_times is None:
        return None
    try:
        times = np.asarray(list(dopamine_times), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "dopamine_times must be a sequence of finite numbers"
        ) from exc
    if times.ndim != 1:
        raise ValueError("dopamine_times must be a one-dimensional sequence")
    if not np.all(np.isfinite(times)):
        raise ValueError("dopamine_times must be finite")
    if np.any((times < 0.0) | (times >= duration)):
        raise ValueError("dopamine_times must lie in [0, duration)")
    if not np.isfinite(dopamine_amount) or dopamine_amount <= 0.0:
        raise ValueError("dopamine_amount must be finite and positive")
    if not np.isfinite(dopamine_baseline) or dopamine_baseline < 0.0:
        raise ValueError("dopamine_baseline must be finite and non-negative")
    if not np.isfinite(dopamine_tau) or dopamine_tau <= 0.0:
        raise ValueError("dopamine_tau must be finite and positive")
    if not np.isfinite(eligibility_tau) or eligibility_tau <= 0.0:
        raise ValueError("eligibility_tau must be finite and positive")
    n_steps = int(round(duration / dt))
    steps = np.clip(np.rint(times / dt).astype(int), 0, n_steps - 1)
    release_counts = np.bincount(steps, minlength=n_steps).astype(int)
    return (
        release_counts,
        float(dopamine_amount),
        float(dopamine_baseline),
        float(dopamine_tau),
        float(eligibility_tau),
    )


def _validate_dopamine_deltas(
    dopamine_deltas,
    dopamine_times,
    duration,
    dt,
):
    """Validate explicit signed per-step dopamine increments.

    Returns ``None`` when ``dopamine_deltas`` is ``None``; otherwise returns a
    float array of length ``round(duration / dt)``. ``dopamine_times`` and
    ``dopamine_deltas`` are mutually exclusive. Each entry is the signed
    dopamine concentration jump applied at that simulation step.
    """
    if dopamine_deltas is None:
        return None
    if dopamine_times is not None:
        raise ValueError(
            "dopamine_times and dopamine_deltas must not both be given"
        )
    try:
        deltas = np.asarray(list(dopamine_deltas), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "dopamine_deltas must be a sequence of finite numbers"
        ) from exc
    if deltas.ndim != 1:
        raise ValueError("dopamine_deltas must be a one-dimensional sequence")
    if not np.all(np.isfinite(deltas)):
        raise ValueError("dopamine_deltas must be finite")
    n_steps = int(round(duration / dt))
    if deltas.size != n_steps:
        raise ValueError(
            "dopamine_deltas must have length "
            f"{n_steps} (round(duration / dt))"
        )
    return deltas


def _prepare_reward(
    dopamine_times,
    dopamine_amount,
    dopamine_baseline,
    dopamine_tau,
    eligibility_tau,
    duration,
    dt,
    dopamine_deltas=None,
):
    """Normalise reward gating for the current-based STDP core.

    Returns ``None`` when reward modulation is disabled, otherwise a 5-tuple
    ``(step_amounts, per_step_scale, baseline, reward_tau, eligibility_tau)``
    where ``step_amounts`` is a float array of length ``round(duration / dt)``
    and the effective dopamine jump at step ``step`` equals
    ``step_amounts[step] * per_step_scale``. For ``dopamine_times`` inputs this
    reproduces ``_validate_reward_params`` exactly; for ``dopamine_deltas``
    inputs ``step_amounts`` already holds the signed deltas and the scale is 1.
    """
    if dopamine_deltas is None:
        reward = _validate_reward_params(
            dopamine_times,
            dopamine_amount,
            dopamine_baseline,
            dopamine_tau,
            eligibility_tau,
            duration,
            dt,
        )
        if reward is None:
            return None
        release_counts, amount, baseline, reward_tau, elig_tau = reward
        return (
            release_counts.astype(float) * amount,
            1.0,
            baseline,
            reward_tau,
            elig_tau,
        )
    deltas = _validate_dopamine_deltas(
        dopamine_deltas, dopamine_times, duration, dt
    )
    if not np.isfinite(dopamine_baseline) or dopamine_baseline < 0.0:
        raise ValueError("dopamine_baseline must be finite and non-negative")
    if not np.isfinite(dopamine_tau) or dopamine_tau <= 0.0:
        raise ValueError("dopamine_tau must be finite and positive")
    if not np.isfinite(eligibility_tau) or eligibility_tau <= 0.0:
        raise ValueError("eligibility_tau must be finite and positive")
    return (
        deltas,
        1.0,
        float(dopamine_baseline),
        float(dopamine_tau),
        float(eligibility_tau),
    )


def _validate_homeostasis_goal(
    homeostasis_interval,
    homeostasis_target_mean,
    dt,
    w_min,
    w_max,
):
    """Validate optional online homeostatic scaling settings.

    Returns ``(steps_per_interval, target_mean)`` or ``(None, None)`` when
    both settings are left as ``None`` (homeostasis disabled).
    """
    if homeostasis_interval is None and homeostasis_target_mean is None:
        return None, None
    if (homeostasis_interval is None) != (homeostasis_target_mean is None):
        raise ValueError(
            "homeostasis_interval and homeostasis_target_mean must be set together"
        )
    interval = float(homeostasis_interval)
    target = float(homeostasis_target_mean)
    if not np.isfinite(interval) or interval <= 0.0:
        raise ValueError("homeostasis_interval must be finite and positive")
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("homeostasis_target_mean must be finite and positive")
    if target < w_min or target > w_max:
        raise ValueError("homeostasis_target_mean must lie within [w_min, w_max]")
    steps = int(round(interval / dt))
    if steps < 1 or abs(steps * dt - interval) > 1e-9 * max(1.0, interval):
        raise ValueError("homeostasis_interval must be a positive multiple of dt")
    return steps, target


def _simulate_conductance_stdp_dynamics(
    weights,
    n_exc,
    n_inh,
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
    a_plus,
    a_minus,
    tau_plus,
    tau_minus,
    w_min,
    w_max,
    homeostasis_interval=None,
    homeostasis_target_mean=None,
    a3_plus=None,
    a3_minus=None,
    tau_plus_triplet=101.0,
    tau_minus_triplet=110.0,
    dopamine_times=None,
    dopamine_amount=0.01,
    dopamine_baseline=0.0,
    dopamine_tau=200.0,
    eligibility_tau=1000.0,
    dopamine_deltas=None,
):
    """Shared conductance-LIF dynamics for dense or scipy.sparse STDP weights.

    ``weights`` stores peak conductance increments in microsiemens
    (``weights[pre, post]``): positive excitatory, negative inhibitory. The
    dense and CSR paths below use the same state loop, trace decay, spike
    detection, transmission timing and pair-based update (plus the optional
    all-to-all triplet terms); only the storage and masking of plastic
    excitatory edges differ. Inputs are validated by the public wrappers. The
    dense path returns dense arrays; the sparse path returns the same keys
    with CSR weight matrices.

    When ``homeostasis_interval`` (ms) and ``homeostasis_target_mean`` (mean of
    the existing positive E->E conductances, in microsiemens) are both given,
    multiplicative homeostatic scaling is applied to the E->E block at the end
    of every interval boundary step (t = interval, 2*interval, ...), after that
    step's STDP update. Scaling affects synaptic transmission from the next
    step on; each event is recorded in the returned ``homeostasis_events``.

    With ``a3_plus`` and ``a3_minus`` both given (microsiemens), the all-to-all
    triplet terms are enabled: the pair traces use ``tau_plus`` / ``tau_minus``,
    the slow pre trace uses ``tau_plus_triplet`` and the slow post trace uses
    ``tau_minus_triplet``. Triplet traces are decayed before spike detection
    and incremented after the weight update, like the pair traces.

    With ``dopamine_times`` given (values in ``[0, duration)``, snapped to the
    nearest ``dt`` step), pair/triplet STDP increments accumulate in a
    per-edge eligibility trace ``c`` (decaying with ``eligibility_tau``)
    instead of directly changing weights. A global dopamine concentration
    ``n`` jumps by ``dopamine_amount`` at each release and decays with
    ``dopamine_tau``. Over each step interval ``dt``, conductances integrate
    ``dw/dt = c * (n - dopamine_baseline)`` analytically using the start-of-
    interval ``c`` and ``n`` (after events at that step), then ``c`` and ``n``
    decay; conductances are clipped to ``[w_min, w_max]`` (microsiemens).

    With ``dopamine_deltas`` given instead of ``dopamine_times``, each
    entry is a signed dopamine concentration increment applied at that
    simulation step (mutually exclusive with ``dopamine_times``); the
    rest of the gating rule is unchanged.
    """
    triplet = _validate_triplet_params(
        a3_plus, a3_minus, tau_plus_triplet, tau_minus_triplet
    )
    reward = _prepare_reward(
        dopamine_times,
        dopamine_amount,
        dopamine_baseline,
        dopamine_tau,
        eligibility_tau,
        duration,
        dt,
        dopamine_deltas=dopamine_deltas,
    )
    is_sparse = sparse.issparse(weights)
    if is_sparse:
        weights = sparse.csr_matrix(weights, dtype=float)
        weights.sum_duplicates()
        weights.sort_indices()
        n_total = weights.shape[0]
        row_of_data = np.repeat(np.arange(n_total), np.diff(weights.indptr))
        col_of_data = weights.indices.astype(int, copy=True)
        exc_edge = (row_of_data < n_exc) & (weights.data > 0.0)
        weights.data[exc_edge] = np.clip(weights.data[exc_edge], w_min, w_max)
        e_rows = row_of_data[exc_edge]
        e_cols = col_of_data[exc_edge]
        e_data_pos = np.nonzero(exc_edge)[0]
        initial_weights = weights.copy()
        ever_changed = np.zeros(e_rows.size, dtype=bool)
        w_inh_abs = -weights[n_exc:, :]
    else:
        weights = np.asarray(weights, dtype=float)
        n_total = weights.shape[0]
        exc_mask = weights[:n_exc, :] > 0.0
        weights[:n_exc, :][exc_mask] = np.clip(
            weights[:n_exc, :][exc_mask], w_min, w_max
        )
        initial_weights = weights.copy()
        ever_changed = np.zeros_like(exc_mask, dtype=bool)
        w_inh_abs = -weights[n_exc:, :]

    n_steps = int(round(duration / dt))
    homeo_steps, homeo_target = _validate_homeostasis_goal(
        homeostasis_interval,
        homeostasis_target_mean,
        dt,
        w_min,
        w_max,
    )
    homeostasis_events = []
    decay_exc = np.exp(-dt / tau_exc)
    decay_inh = np.exp(-dt / tau_inh)
    decay_pre = np.exp(-dt / tau_plus)
    decay_post = np.exp(-dt / tau_minus)
    if triplet:
        decay_pre_slow = np.exp(-dt / tau_plus_triplet)
        decay_post_slow = np.exp(-dt / tau_minus_triplet)
    ref_steps = int(round(t_ref / dt))

    v = np.full(n_total, float(v_rest))
    g_e = np.zeros(n_total, dtype=float)
    g_i = np.zeros(n_total, dtype=float)
    ref = np.zeros(n_total, dtype=int)
    pre_trace = np.zeros(n_exc, dtype=float)
    post_trace = np.zeros(n_total, dtype=float)
    if triplet:
        pre_trace_slow = np.zeros(n_exc, dtype=float)
        post_trace_slow = np.zeros(n_total, dtype=float)

    if reward is not None:
        (
            release_counts,
            reward_amount,
            reward_baseline,
            reward_tau,
            eligibility_tau_value,
        ) = reward
        decay_eligibility = np.exp(-dt / eligibility_tau_value)
        decay_dopamine = np.exp(-dt / reward_tau)
        tau_eff = (eligibility_tau_value * reward_tau) / (
            eligibility_tau_value + reward_tau
        )
        coef_n = tau_eff * (1.0 - np.exp(-dt / tau_eff))
        coef_b = eligibility_tau_value * (
            1.0 - np.exp(-dt / eligibility_tau_value)
        )
        dopamine = 0.0
        if is_sparse:
            eligibility = np.zeros(e_rows.size, dtype=float)
        else:
            eligibility = np.zeros((n_exc, n_total), dtype=float)

    spike_neurons = []
    spike_times = []
    counts = np.zeros(n_total, dtype=int)

    for step in range(n_steps):
        pre_trace *= decay_pre
        post_trace *= decay_post
        if triplet:
            pre_trace_slow *= decay_pre_slow
            post_trace_slow *= decay_post_slow

        if reward is not None and release_counts[step]:
            dopamine += float(release_counts[step]) * reward_amount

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

        # Conductance increments use the weights before this step's update.
        g_e = g_e * decay_exc + spiked[:n_exc].astype(float) @ weights[:n_exc, :]
        g_i = g_i * decay_inh + spiked[n_exc:].astype(float) @ w_inh_abs

        if np.any(spiked):
            post_spiked = spiked.astype(float)
            if is_sparse:
                if e_rows.size:
                    if triplet:
                        ltp = (
                            post_spiked[e_cols]
                            * pre_trace[e_rows]
                            * (a_plus + a3_plus * post_trace_slow[e_cols])
                        )
                        ltd = (
                            spiked[e_rows].astype(float)
                            * post_trace[e_cols]
                            * (a_minus + a3_minus * pre_trace_slow[e_rows])
                        )
                    else:
                        ltp = a_plus * pre_trace[e_rows] * post_spiked[e_cols]
                        ltd = (
                            a_minus
                            * spiked[e_rows].astype(float)
                            * post_trace[e_cols]
                        )
                    if reward is None:
                        old = weights.data[e_data_pos]
                        new = np.clip(old + (ltp - ltd), w_min, w_max)
                        changed = new != old
                        if np.any(changed):
                            ever_changed |= changed
                            weights.data[e_data_pos] = new
                    else:
                        eligibility += ltp - ltd
            else:
                if triplet:
                    ltp = np.outer(
                        pre_trace,
                        post_spiked * (a_plus + a3_plus * post_trace_slow),
                    )
                    ltd = np.outer(
                        spiked[:n_exc].astype(float)
                        * (a_minus + a3_minus * pre_trace_slow),
                        post_trace,
                    )
                else:
                    ltp = a_plus * pre_trace[:, None] * post_spiked[None, :]
                    ltd = (
                        a_minus
                        * spiked[:n_exc, None].astype(float)
                        * post_trace[None, :]
                    )
                delta = np.where(exc_mask, ltp - ltd, 0.0)
                if reward is None:
                    old_exc = weights[:n_exc, :][exc_mask]
                    new_exc = np.clip(
                        old_exc + delta[exc_mask], w_min, w_max
                    )
                    changed_exc = new_exc != old_exc
                    if np.any(changed_exc):
                        exc_view = weights[:n_exc, :]
                        exc_view[exc_mask] = new_exc
                        ever_changed[exc_mask] |= changed_exc
                else:
                    eligibility += delta
            pre_trace += spiked[:n_exc]
            post_trace += post_spiked
            if triplet:
                pre_trace_slow += spiked[:n_exc]
                post_trace_slow += post_spiked

        if reward is not None:
            factor = dopamine * coef_n - reward_baseline * coef_b
            if factor != 0.0:
                if is_sparse:
                    if e_rows.size:
                        old = weights.data[e_data_pos]
                        new = np.clip(old + eligibility * factor, w_min, w_max)
                        changed = new != old
                        if np.any(changed):
                            ever_changed |= changed
                            weights.data[e_data_pos] = new
                else:
                    updated = weights[:n_exc, :] + eligibility * factor
                    clipped = np.where(
                        exc_mask, np.clip(updated, w_min, w_max), 0.0
                    )
                    changed = exc_mask & (clipped != weights[:n_exc, :])
                    if np.any(changed):
                        ever_changed |= changed
                        weights[:n_exc, :] = clipped
            eligibility *= decay_eligibility
            dopamine *= decay_dopamine

        if homeo_steps is not None and (step + 1) % homeo_steps == 0:
            scaled = homeostatic_synaptic_scaling(
                weights,
                n_exc,
                homeo_target,
                weight_min=w_min,
                weight_max=w_max,
            )
            weights = scaled["weights"]
            homeostasis_events.append(
                {
                    "time_ms": float(round((step + 1) * dt, 9)),
                    "step": int(step + 1),
                    "mean_before": float(scaled["mean_before"]),
                    "mean_after": float(scaled["mean_after"]),
                    "scale": float(scaled["scale"]),
                    "n_scaled": int(scaled["n_scaled"]),
                    "n_clipped": int(scaled["n_clipped"]),
                }
            )

        ref[ref > 0] -= 1

    if spike_neurons:
        spike_neurons_arr = np.concatenate(spike_neurons).astype(int)
        spike_times_arr = np.concatenate(spike_times).astype(float)
    else:
        spike_neurons_arr = np.array([], dtype=int)
        spike_times_arr = np.array([], dtype=float)

    rates = counts / (duration / 1000.0)
    if is_sparse:
        weight_delta = (weights - initial_weights).tocsr()
    else:
        weight_delta = weights - initial_weights
    return {
        "spike_times": spike_times_arr,
        "spike_neurons": spike_neurons_arr,
        "rates": rates,
        "counts": counts,
        "weights": weights,
        "v_final": v,
        "initial_weights": initial_weights,
        "weight_delta": weight_delta,
        "weight_updates": int(ever_changed.sum()),
        "homeostasis_events": homeostasis_events,
    }


def _simulate_stdp_dynamics(
    weights,
    n_exc,
    n_inh,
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
    a_plus,
    a_minus,
    tau_plus,
    tau_minus,
    w_min,
    w_max,
    homeostasis_interval=None,
    homeostasis_target_mean=None,
    a3_plus=None,
    a3_minus=None,
    tau_plus_triplet=101.0,
    tau_minus_triplet=110.0,
    dopamine_times=None,
    dopamine_amount=0.01,
    dopamine_baseline=0.0,
    dopamine_tau=200.0,
    eligibility_tau=1000.0,
    dopamine_deltas=None,
):
    """Shared current-based LIF dynamics for dense or scipy.sparse STDP weights.

    Reward gating accepts either ``dopamine_times`` (release counts scaled by
    ``dopamine_amount``) or ``dopamine_deltas`` (signed per-step jumps, mutually
    exclusive with ``dopamine_times``).

    ``weights`` stores current weights (``weights[pre, post]``): positive
    excitatory, negative inhibitory. Dense and CSR inputs share the same state
    loop, trace decay, spike detection, transmission timing and pair-based
    update; only storage and masking of plastic excitatory edges differ.
    Inputs are validated by the public wrappers. Dense inputs return dense
    arrays; sparse inputs return CSR weight matrices.

    When ``homeostasis_interval`` (ms) and ``homeostasis_target_mean`` (mean of
    the existing positive E->E weights) are both given, multiplicative
    homeostatic scaling is applied to the E->E block at the end of every
    interval boundary step (t = interval, 2*interval, ...), after that step's
    STDP update. Scaling affects synaptic transmission from the next step on.
    Each scaling event is recorded in the returned ``homeostasis_events`` list.

    With ``a3_plus`` and ``a3_minus`` both given, the all-to-all triplet terms
    are enabled: the pair traces use ``tau_plus`` / ``tau_minus``, the slow
    pre trace uses ``tau_plus_triplet`` and the slow post trace uses
    ``tau_minus_triplet``. Triplet traces are decayed before spike detection
    and incremented after the weight update, like the pair traces.

    With ``dopamine_times`` given (values in ``[0, duration)``, snapped to the
    nearest ``dt`` step), pair/triplet STDP increments accumulate in a
    per-edge eligibility trace ``c`` (decaying with ``eligibility_tau``)
    instead of directly changing weights. A global dopamine concentration
    ``n`` jumps by dopamine_amount at each release and decays with
    ``dopamine_tau``. Over each step interval ``dt``, weights integrate
    ``dw/dt = c * (n - dopamine_baseline)`` analytically using the start-of-
    interval ``c`` and ``n`` (after events at that step), then ``c`` and
    ``n`` decay; weights are clipped to ``[w_min, w_max]``.
    Alternatively, signed per-step ``dopamine_deltas`` (mutually exclusive
    with ``dopamine_times``) supplies ``round(duration / dt)`` finite dopamine
    jumps directly, applied as signed concentration increments at each step.
    """
    triplet = _validate_triplet_params(
        a3_plus, a3_minus, tau_plus_triplet, tau_minus_triplet
    )
    reward = _prepare_reward(
        dopamine_times,
        dopamine_amount,
        dopamine_baseline,
        dopamine_tau,
        eligibility_tau,
        duration,
        dt,
        dopamine_deltas=dopamine_deltas,
    )
    is_sparse = sparse.issparse(weights)
    if is_sparse:
        weights = sparse.csr_matrix(weights, dtype=float)
        weights.sum_duplicates()
        weights.sort_indices()
        n_total = weights.shape[0]
        row_of_data = np.repeat(np.arange(n_total), np.diff(weights.indptr))
        col_of_data = weights.indices.astype(int, copy=True)
        exc_edge = (row_of_data < n_exc) & (weights.data > 0.0)
        weights.data[exc_edge] = np.clip(weights.data[exc_edge], w_min, w_max)
        e_rows = row_of_data[exc_edge]
        e_cols = col_of_data[exc_edge]
        e_data_pos = np.nonzero(exc_edge)[0]
        initial_weights = weights.copy()
        ever_changed = np.zeros(e_rows.size, dtype=bool)
    else:
        weights = np.asarray(weights, dtype=float)
        n_total = weights.shape[0]
        exc_mask = weights[:n_exc, :] > 0.0
        weights[:n_exc, :][exc_mask] = np.clip(
            weights[:n_exc, :][exc_mask], w_min, w_max
        )
        initial_weights = weights.copy()
        ever_changed = np.zeros_like(exc_mask, dtype=bool)

    n_steps = int(round(duration / dt))
    homeo_steps, homeo_target = _validate_homeostasis_goal(
        homeostasis_interval,
        homeostasis_target_mean,
        dt,
        w_min,
        w_max,
    )
    homeostasis_events = []
    decay = np.exp(-dt / tau_syn)
    decay_pre = np.exp(-dt / tau_plus)
    decay_post = np.exp(-dt / tau_minus)
    if triplet:
        decay_pre_slow = np.exp(-dt / tau_plus_triplet)
        decay_post_slow = np.exp(-dt / tau_minus_triplet)
    ref_steps = int(round(t_ref / dt))

    v = np.full(n_total, float(v_rest))
    i_syn = np.zeros(n_total, dtype=float)
    ref = np.zeros(n_total, dtype=int)
    pre_trace = np.zeros(n_exc, dtype=float)
    post_trace = np.zeros(n_total, dtype=float)
    if triplet:
        pre_trace_slow = np.zeros(n_exc, dtype=float)
        post_trace_slow = np.zeros(n_total, dtype=float)
    if reward is not None:
        (
            release_counts,
            reward_amount,
            reward_baseline,
            reward_tau,
            eligibility_tau_value,
        ) = reward
        decay_eligibility = np.exp(-dt / eligibility_tau_value)
        decay_dopamine = np.exp(-dt / reward_tau)
        tau_eff = (eligibility_tau_value * reward_tau) / (
            eligibility_tau_value + reward_tau
        )
        coef_n = tau_eff * (1.0 - np.exp(-dt / tau_eff))
        coef_b = eligibility_tau_value * (
            1.0 - np.exp(-dt / eligibility_tau_value)
        )
        dopamine = 0.0
        if is_sparse:
            eligibility = np.zeros(e_rows.size, dtype=float)
        else:
            eligibility = np.zeros((n_exc, n_total), dtype=float)

    spike_neurons = []
    spike_times = []
    counts = np.zeros(n_total, dtype=int)

    for step in range(n_steps):
        pre_trace *= decay_pre
        post_trace *= decay_post
        if triplet:
            pre_trace_slow *= decay_pre_slow
            post_trace_slow *= decay_post_slow
        if reward is not None and release_counts[step]:
            dopamine += float(release_counts[step]) * reward_amount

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

        # Synaptic transmission uses the weights as they were before this
        # step's plasticity update.
        i_syn = i_syn * decay + spiked.astype(float) @ weights

        if np.any(spiked):
            post_spiked = spiked.astype(float)
            if is_sparse:
                if e_rows.size:
                    if triplet:
                        ltp = (
                            post_spiked[e_cols]
                            * pre_trace[e_rows]
                            * (a_plus + a3_plus * post_trace_slow[e_cols])
                        )
                        ltd = (
                            spiked[e_rows].astype(float)
                            * post_trace[e_cols]
                            * (a_minus + a3_minus * pre_trace_slow[e_rows])
                        )
                    else:
                        ltp = a_plus * pre_trace[e_rows] * post_spiked[e_cols]
                        ltd = (
                            a_minus
                            * spiked[e_rows].astype(float)
                            * post_trace[e_cols]
                        )
                    if reward is None:
                        old = weights.data[e_data_pos]
                        new = np.clip(old + (ltp - ltd), w_min, w_max)
                        changed = new != old
                        if np.any(changed):
                            ever_changed |= changed
                            weights.data[e_data_pos] = new
                    else:
                        eligibility += ltp - ltd
            else:
                if triplet:
                    ltp = np.outer(
                        pre_trace,
                        post_spiked * (a_plus + a3_plus * post_trace_slow),
                    )
                    ltd = np.outer(
                        spiked[:n_exc].astype(float)
                        * (a_minus + a3_minus * pre_trace_slow),
                        post_trace,
                    )
                else:
                    ltp = a_plus * np.outer(pre_trace, post_spiked)
                    ltd = a_minus * np.outer(
                        spiked[:n_exc].astype(float), post_trace
                    )
                delta = np.where(exc_mask, ltp - ltd, 0.0)
                if reward is None:
                    updated = weights[:n_exc, :] + delta
                    clipped = np.where(
                        exc_mask, np.clip(updated, w_min, w_max), 0.0
                    )
                    changed = exc_mask & (clipped != weights[:n_exc, :])
                    if np.any(changed):
                        ever_changed |= changed
                        weights[:n_exc, :] = clipped
                else:
                    eligibility += delta
            pre_trace += spiked[:n_exc]
            post_trace += post_spiked
            if triplet:
                pre_trace_slow += spiked[:n_exc]
                post_trace_slow += post_spiked

        if reward is not None:
            factor = dopamine * coef_n - reward_baseline * coef_b
            if factor != 0.0:
                if is_sparse:
                    if e_rows.size:
                        old = weights.data[e_data_pos]
                        new = np.clip(old + eligibility * factor, w_min, w_max)
                        changed = new != old
                        if np.any(changed):
                            ever_changed |= changed
                            weights.data[e_data_pos] = new
                else:
                    updated = weights[:n_exc, :] + eligibility * factor
                    clipped = np.where(
                        exc_mask, np.clip(updated, w_min, w_max), 0.0
                    )
                    changed = exc_mask & (clipped != weights[:n_exc, :])
                    if np.any(changed):
                        ever_changed |= changed
                        weights[:n_exc, :] = clipped
            eligibility *= decay_eligibility
            dopamine *= decay_dopamine

        ref[ref > 0] -= 1

        if homeo_steps is not None and (step + 1) % homeo_steps == 0:
            scaled = homeostatic_synaptic_scaling(
                weights,
                n_exc,
                homeo_target,
                weight_min=w_min,
                weight_max=w_max,
            )
            weights = scaled["weights"]
            homeostasis_events.append(
                {
                    "time_ms": float(round((step + 1) * dt, 9)),
                    "step": int(step + 1),
                    "mean_before": float(scaled["mean_before"]),
                    "mean_after": float(scaled["mean_after"]),
                    "scale": float(scaled["scale"]),
                    "n_scaled": int(scaled["n_scaled"]),
                    "n_clipped": int(scaled["n_clipped"]),
                }
            )

    if spike_neurons:
        spike_neurons_arr = np.concatenate(spike_neurons).astype(int)
        spike_times_arr = np.concatenate(spike_times).astype(float)
    else:
        spike_neurons_arr = np.array([], dtype=int)
        spike_times_arr = np.array([], dtype=float)

    rates = counts / (duration / 1000.0)
    if is_sparse:
        weight_delta = (weights - initial_weights).tocsr()
    else:
        weight_delta = weights - initial_weights
    return {
        "spike_times": spike_times_arr,
        "spike_neurons": spike_neurons_arr,
        "rates": rates,
        "counts": counts,
        "weights": weights,
        "v_final": v,
        "initial_weights": initial_weights,
        "weight_delta": weight_delta,
        "weight_updates": int(ever_changed.sum()),
        "homeostasis_events": homeostasis_events,
    }


def simulate_lif_network_stdp(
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
    a_plus: float = 0.01,
    a_minus: float = 0.0105,
    tau_plus: float = 20.0,
    tau_minus: float = 20.0,
    w_min: float = 0.0,
    w_max: float = 1.0,
    homeostasis_interval: float | None = None,
    homeostasis_target_mean: float | None = None,
    a3_plus: float | None = None,
    a3_minus: float | None = None,
    tau_plus_triplet: float = 101.0,
    tau_minus_triplet: float = 110.0,
    dopamine_times=None,
    dopamine_amount: float = 0.01,
    dopamine_baseline: float = 0.0,
    dopamine_tau: float = 200.0,
    eligibility_tau: float = 1000.0,
    dopamine_deltas=None,
):
    """Simulate a dense LIF network with online pair-based STDP.

    Network parameters match :func:`spiking_lab.network.simulate_lif_network`
    (current-based synapses, mV/ms/nA units). ``a_plus`` / ``a_minus`` are the
    LTP / LTD per-pair amplitudes and ``tau_plus`` / ``tau_minus`` the trace
    time constants (ms). Initial positive excitatory weights are clipped to
    ``[w_min, w_max]`` before the simulation; connections with zero initial
    weight stay silent and are not created by plasticity.

    Optional online homeostatic scaling: when both ``homeostasis_interval``
    (ms) and ``homeostasis_target_mean`` are given, the positive E->E weights
    are multiplicatively rescaled to the target mean at the end of every
    interval boundary step, after that step's STDP update. ``homeostasis_interval``
    must be a positive multiple of ``dt`` and ``homeostasis_target_mean`` must
    lie within ``[w_min, w_max]`` and be positive. E->I and inhibitory weights
    are never scaled.

    Optional all-to-all triplet STDP: when both ``a3_plus`` and ``a3_minus``
    are given, a slow pre-synaptic trace (``tau_plus_triplet``) and a slow
    post-synaptic trace (``tau_minus_triplet``) are added, so a post spike
    gains ``pre_trace * (a_plus + a3_plus * post_trace_slow)`` and a pre spike
    loses ``post_trace * (a_minus + a3_minus * pre_trace_slow)`` on each
    plastic edge. Both amplitudes default to ``None`` (pair-only mode,
    bit-identical to the pair-based implementation).

    Optional dopamine-modulated (three-factor) STDP: when ``dopamine_times``
    is given (ms in ``[0, duration)``, snapped to the nearest ``dt`` step),
    pair/triplet STDP increments accumulate in a per-edge eligibility trace
    (decay ``eligibility_tau``, default 1000 ms) instead of directly changing
    weights. A global dopamine concentration jumps by ``dopamine_amount``
    (default 0.01) at each release and decays with ``dopamine_tau`` (default
    200 ms); weights integrate ``dw/dt = c * (n - dopamine_baseline)`` over
    each step, clipped to ``[w_min, w_max]``. With an empty
    ``dopamine_times`` and zero baseline weights never change.

    Returns the same keys as :func:`simulate_lif_network` plus
    ``initial_weights``, ``weight_delta`` and ``weight_updates`` (the number of
    synaptic weight values changed at least once) and ``homeostasis_events``
    (one dict per scaling event, empty when homeostasis is disabled).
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
    _validate_stdp_params(a_plus, a_minus, tau_plus, tau_minus, w_min, w_max)
    _validate_homeostasis_goal(
        homeostasis_interval, homeostasis_target_mean, dt, w_min, w_max
    )
    _validate_triplet_params(
        a3_plus, a3_minus, tau_plus_triplet, tau_minus_triplet
    )
    _validate_reward_params(
        dopamine_times,
        dopamine_amount,
        dopamine_baseline,
        dopamine_tau,
        eligibility_tau,
        duration,
        dt,
    )

    weights = _sample_network_weights(
        n_exc,
        n_inh,
        p_connect,
        weight_exc,
        weight_inh,
        seed,
        sparse_weights=False,
    )
    return _simulate_stdp_dynamics(
        weights,
        n_exc=n_exc,
        n_inh=n_inh,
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
        a_plus=a_plus,
        a_minus=a_minus,
        tau_plus=tau_plus,
        tau_minus=tau_minus,
        w_min=w_min,
        w_max=w_max,
        homeostasis_interval=homeostasis_interval,
        homeostasis_target_mean=homeostasis_target_mean,
        a3_plus=a3_plus,
        a3_minus=a3_minus,
        tau_plus_triplet=tau_plus_triplet,
        tau_minus_triplet=tau_minus_triplet,
        dopamine_times=dopamine_times,
        dopamine_amount=dopamine_amount,
        dopamine_baseline=dopamine_baseline,
        dopamine_tau=dopamine_tau,
        eligibility_tau=eligibility_tau,
        dopamine_deltas=dopamine_deltas,
    )


def simulate_lif_network_conductance_stdp_sparse(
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
    a_plus: float = 0.001,
    a_minus: float = 0.00105,
    tau_plus: float = 20.0,
    tau_minus: float = 20.0,
    w_min: float = 0.0,
    w_max: float = 0.1,
    homeostasis_interval: float | None = None,
    homeostasis_target_mean: float | None = None,
    a3_plus: float | None = None,
    a3_minus: float | None = None,
    tau_plus_triplet: float = 101.0,
    tau_minus_triplet: float = 110.0,
    dopamine_times=None,
    dopamine_amount: float = 0.01,
    dopamine_baseline: float = 0.0,
    dopamine_tau: float = 200.0,
    eligibility_tau: float = 1000.0,
    dopamine_deltas=None,
):
    """Sparse CSR conductance-based LIF network with online pair/triplet STDP.

    Same conductance dynamics and STDP rule as
    :func:`simulate_lif_network_conductance_stdp`, with sparse CSR weights
    sampled by :func:`spiking_lab.network.simulate_lif_network_conductance_sparse`.
    ``weights``, ``initial_weights`` and ``weight_delta`` are CSR matrices;
    only originally stored positive excitatory edges are plastic. With zero
    learning amplitudes the result matches the sparse conductance baseline
    spike-for-spike and weight-for-weight. Synaptic transmission uses the
    weights from before the current step's STDP update.

    Optional all-to-all triplet STDP: when both ``a3_plus`` and ``a3_minus``
    (microsiemens) are given, slow pre/post traces (``tau_plus_triplet`` /
    ``tau_minus_triplet``) add the triplet terms on top of the pair rule.
    Defaults leave the pair-only behaviour unchanged.

    Optional dopamine-modulated (three-factor) STDP: with
    ``dopamine_times`` (ms, in ``[0, duration)``), pair/triplet STDP
    increments accumulate in a per-edge eligibility trace decaying with
    ``eligibility_tau`` (ms) instead of directly changing conductances;
    a global dopamine trace decaying with ``dopamine_tau`` (ms) jumps by
    ``dopamine_amount`` at each release. Conductances integrate
    ``dw/dt = c * (n - dopamine_baseline)`` analytically each step and
    are clipped to ``[w_min, w_max]`` (microsiemens).
    ``dopamine_times=None`` leaves the direct STDP behaviour unchanged.
    With ``dopamine_deltas`` given instead of ``dopamine_times``, each entry
    is a signed dopamine concentration increment applied at that simulation
    step (mutually exclusive with ``dopamine_times``).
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
    _validate_stdp_params(a_plus, a_minus, tau_plus, tau_minus, w_min, w_max)
    _validate_triplet_params(
        a3_plus, a3_minus, tau_plus_triplet, tau_minus_triplet
    )
    _validate_reward_params(
        dopamine_times,
        dopamine_amount,
        dopamine_baseline,
        dopamine_tau,
        eligibility_tau,
        duration,
        dt,
    )

    weights = _sample_network_weights(
        n_exc,
        n_inh,
        p_connect,
        g_exc,
        g_inh,
        seed,
        sparse_weights=True,
    )
    return _simulate_conductance_stdp_dynamics(
        sparse.csr_matrix(weights, dtype=float),
        n_exc=n_exc,
        n_inh=n_inh,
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
        a_plus=a_plus,
        a_minus=a_minus,
        tau_plus=tau_plus,
        tau_minus=tau_minus,
        w_min=w_min,
        w_max=w_max,
        homeostasis_interval=homeostasis_interval,
        homeostasis_target_mean=homeostasis_target_mean,
        a3_plus=a3_plus,
        a3_minus=a3_minus,
        tau_plus_triplet=tau_plus_triplet,
        tau_minus_triplet=tau_minus_triplet,
        dopamine_times=dopamine_times,
        dopamine_amount=dopamine_amount,
        dopamine_baseline=dopamine_baseline,
        dopamine_tau=dopamine_tau,
        eligibility_tau=eligibility_tau,
        dopamine_deltas=dopamine_deltas,
    )


def simulate_lif_network_stdp_sparse(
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
    a_plus: float = 0.01,
    a_minus: float = 0.0105,
    tau_plus: float = 20.0,
    tau_minus: float = 20.0,
    w_min: float = 0.0,
    w_max: float = 1.0,
    homeostasis_interval: float | None = None,
    homeostasis_target_mean: float | None = None,
    a3_plus: float | None = None,
    a3_minus: float | None = None,
    tau_plus_triplet: float = 101.0,
    tau_minus_triplet: float = 110.0,
    dopamine_times=None,
    dopamine_amount: float = 0.01,
    dopamine_baseline: float = 0.0,
    dopamine_tau: float = 200.0,
    eligibility_tau: float = 1000.0,
    dopamine_deltas=None,
):
    """Sparse-connectivity LIF network with online pair-based STDP.

    Same dynamics and STDP rule as :func:`simulate_lif_network_stdp` and the
    same CSR sampling as
    :func:`spiking_lab.network.simulate_lif_network_sparse`. Connectivity is
    stored as a CSR matrix (``weights[pre, post]``); only originally existing
    excitatory edges (``pre < n_exc`` with positive initial weight) are
    plastic. ``weights``, ``initial_weights`` and ``weight_delta`` are CSR
    matrices, and ``weight_updates`` counts distinct plastic edges whose value
    changed at least once.

    Optional online homeostatic scaling follows
    :func:`simulate_lif_network_stdp`: when both ``homeostasis_interval`` (ms)
    and ``homeostasis_target_mean`` are given, existing positive E->E weights
    are multiplicatively rescaled to the target mean at the end of every
    interval boundary step; CSR sparsity is preserved. Scaling events are
    returned in ``homeostasis_events``.

    Optional all-to-all triplet STDP is enabled by passing both ``a3_plus``
    and ``a3_minus`` with optional slow time constants ``tau_plus_triplet`` /
    ``tau_minus_triplet``, using the same rule as
    :func:`simulate_lif_network_stdp`; CSR structure is preserved.

    Optional dopamine-modulated (three-factor) STDP follows
    :func:`simulate_lif_network_stdp` (``dopamine_times``,
    ``dopamine_amount``, ``dopamine_baseline``, ``dopamine_tau``,
    Signed per-step ``dopamine_deltas`` (mutually exclusive with
    ``dopamine_times``) is also supported with the same eligibility dynamics.
    ``eligibility_tau``); eligibility is stored per existing CSR edge and CSR
    structure is preserved.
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
    _validate_stdp_params(a_plus, a_minus, tau_plus, tau_minus, w_min, w_max)
    _validate_homeostasis_goal(
        homeostasis_interval, homeostasis_target_mean, dt, w_min, w_max
    )
    _validate_triplet_params(
        a3_plus, a3_minus, tau_plus_triplet, tau_minus_triplet
    )
    _validate_reward_params(
        dopamine_times,
        dopamine_amount,
        dopamine_baseline,
        dopamine_tau,
        eligibility_tau,
        duration,
        dt,
    )

    weights = _sample_network_weights(
        n_exc,
        n_inh,
        p_connect,
        weight_exc,
        weight_inh,
        seed,
        sparse_weights=True,
    )
    return _simulate_stdp_dynamics(
        weights,
        n_exc=n_exc,
        n_inh=n_inh,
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
        a_plus=a_plus,
        a_minus=a_minus,
        tau_plus=tau_plus,
        tau_minus=tau_minus,
        w_min=w_min,
        w_max=w_max,
        homeostasis_interval=homeostasis_interval,
        homeostasis_target_mean=homeostasis_target_mean,
        a3_plus=a3_plus,
        a3_minus=a3_minus,
        tau_plus_triplet=tau_plus_triplet,
        tau_minus_triplet=tau_minus_triplet,
        dopamine_times=dopamine_times,
        dopamine_amount=dopamine_amount,
        dopamine_baseline=dopamine_baseline,
        dopamine_tau=dopamine_tau,
        eligibility_tau=eligibility_tau,
        dopamine_deltas=dopamine_deltas,
    )


def simulate_lif_network_conductance_stdp(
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
    a_plus: float = 0.001,
    a_minus: float = 0.00105,
    tau_plus: float = 20.0,
    tau_minus: float = 20.0,
    w_min: float = 0.0,
    w_max: float = 0.1,
    homeostasis_interval: float | None = None,
    homeostasis_target_mean: float | None = None,
    a3_plus: float | None = None,
    a3_minus: float | None = None,
    tau_plus_triplet: float = 101.0,
    tau_minus_triplet: float = 110.0,
    dopamine_times=None,
    dopamine_amount: float = 0.01,
    dopamine_baseline: float = 0.0,
    dopamine_tau: float = 200.0,
    eligibility_tau: float = 1000.0,
    dopamine_deltas=None,
):
    """Conductance-based LIF network with online pair/triplet STDP.

    Same conductance dynamics as :func:`simulate_lif_network_conductance`
    (exponential conductances in microsiemens with reversal potentials) and
    the same trace-based STDP rule as :func:`simulate_lif_network_stdp`.
    Excitatory weights are peak conductance increments ``g_exc`` (uS);
    inhibitory weights are negative and fixed. Only existing positive
    excitatory connections (``weights[:n_exc, :] > 0``) are plastic and are
    clipped to ``[w_min, w_max]`` (defaults ``[0, 0.1]`` uS); zero-weight
    pairs never become new connections. ``a_plus`` and ``a_minus`` are in
    microsiemens. With zero learning amplitudes the result matches
    :func:`simulate_lif_network_conductance` spike-for-spike and
    weight-for-weight. Synaptic transmission uses the weights from before
    the current step's STDP update.

    Optional all-to-all triplet STDP: when both ``a3_plus`` and ``a3_minus``
    (microsiemens) are given, slow pre/post traces (``tau_plus_triplet`` /
    ``tau_minus_triplet``) add the triplet terms on top of the pair rule.
    Defaults leave the pair-only behaviour unchanged.

    Optional dopamine-modulated (three-factor) STDP: with
    ``dopamine_times`` (ms, in ``[0, duration)``), pair/triplet STDP
    increments accumulate in a per-edge eligibility trace decaying with
    ``eligibility_tau`` (ms) instead of directly changing conductances;
    a global dopamine trace decaying with ``dopamine_tau`` (ms) jumps by
    ``dopamine_amount`` at each release. Conductances integrate
    ``dw/dt = c * (n - dopamine_baseline)`` analytically each step and
    are clipped to ``[w_min, w_max]`` (microsiemens).
    ``dopamine_times=None`` leaves the direct STDP behaviour unchanged.
    With ``dopamine_deltas`` given instead of ``dopamine_times``, each entry
    is a signed dopamine concentration increment applied at that simulation
    step (mutually exclusive with ``dopamine_times``).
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
    _validate_stdp_params(a_plus, a_minus, tau_plus, tau_minus, w_min, w_max)
    _validate_triplet_params(
        a3_plus, a3_minus, tau_plus_triplet, tau_minus_triplet
    )
    _validate_reward_params(
        dopamine_times,
        dopamine_amount,
        dopamine_baseline,
        dopamine_tau,
        eligibility_tau,
        duration,
        dt,
    )

    weights = _sample_network_weights(
        n_exc,
        n_inh,
        p_connect,
        g_exc,
        g_inh,
        seed,
        sparse_weights=False,
    )
    return _simulate_conductance_stdp_dynamics(
        weights,
        n_exc=n_exc,
        n_inh=n_inh,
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
        a_plus=a_plus,
        a_minus=a_minus,
        tau_plus=tau_plus,
        tau_minus=tau_minus,
        w_min=w_min,
        w_max=w_max,
        homeostasis_interval=homeostasis_interval,
        homeostasis_target_mean=homeostasis_target_mean,
        a3_plus=a3_plus,
        a3_minus=a3_minus,
        tau_plus_triplet=tau_plus_triplet,
        tau_minus_triplet=tau_minus_triplet,
        dopamine_times=dopamine_times,
        dopamine_amount=dopamine_amount,
        dopamine_baseline=dopamine_baseline,
        dopamine_tau=dopamine_tau,
        eligibility_tau=eligibility_tau,
        dopamine_deltas=dopamine_deltas,
    )
