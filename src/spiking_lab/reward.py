"""Reward-prediction-error (RPE) signal for reward-modulated three-factor STDP.

This module turns a sequence of reward events into the explicit per-step signed
dopamine increments accepted by the current-based dense and sparse network STDP
simulators (``dopamine_deltas`` in
:func:`spiking_lab.plasticity.simulate_lif_network_stdp` /
:func:`spiking_lab.plasticity.simulate_lif_network_stdp_sparse`).

A Rescorla-Wagner value critic predicts the reward: at each reward event, in
time order,

* ``delta = reward - value`` is the reward prediction error (RPE);
* ``value <- value + value_lr * delta`` updates the predicted reward;
* ``delta`` is added to the dopamine increment of the simulation step nearest
  the event time (events sharing a step are summed).

A positive ``delta`` therefore produces a positive dopamine jump and, through
the per-edge eligibility trace, LTP on eligible synapses; a negative ``delta``
(an omitted reward after a learned prediction, i.e. extinction) produces a
negative dopamine jump and LTD; a zero RPE produces no dopamine jump at all.
This is the simplest temporal-difference-style critic; there is no state
representation or bootstrapping, only one predicted value shared by all events.

References
----------
Rescorla RA, Wagner AR (1972). A theory of Pavlovian conditioning: variations
in the effectiveness of reinforcement and nonreinforcement. In: Black AH,
Prokasy WF (eds), Classical Conditioning II, Appleton-Century-Crofts, 64-99.
Schultz W, Dayan P, Montague PR (1997). A neural substrate of prediction and
reward. Science 275(5306):1593-1599. doi:10.1126/science.275.5306.1593
Frémaux N, Gerstner W (2016). Neuromodulated spike-timing-dependent
plasticity, and theory of three-factor learning rules. Frontiers in Neural
Circuits 9:85. doi:10.3389/fncir.2015.00085
"""

from __future__ import annotations

import numpy as np


def rescorla_wagner_rpe(
    reward_times,
    reward_amounts,
    duration,
    dt,
    *,
    value_lr=0.1,
    value_initial=0.0,
):
    """Rescorla-Wagner reward prediction error over reward events.

    Parameters
    ----------
    reward_times : sequence of float
        Reward event times in ms, each in ``[0, duration)``. Events may be
        unsorted; they are processed in time order (stable for equal times).
    reward_amounts : sequence of float
        Reward magnitude at each event, finite and the same length as
        ``reward_times``. A magnitude of ``0.0`` is a "no reward" event and
        yields a negative prediction error once a reward is predicted.
    duration : float
        Simulation duration in ms (finite, positive).
    dt : float
        Simulation time step in ms (finite, positive). The number of steps is
        ``round(duration / dt)``; event times are snapped to the nearest step
        with the same rounding rule as ``dopamine_times``.
    value_lr : float, default 0.1
        Value learning rate, finite and in ``[0, 1]``.
    value_initial : float, default 0.0
        Initial reward prediction (the critic's value before any event).

    Returns
    -------
    dict
        ``event_times``, ``event_steps``, ``rewards``, ``deltas``,
        ``values_before``, ``values_after`` (per event, time-sorted),
        ``value_final``, ``dopamine_deltas`` (float array of length
        ``round(duration / dt)`` of signed per-step dopamine increments),
        ``duration``, ``dt``, ``value_lr`` and ``value_initial``.
    """
    for name, value in (("duration", duration), ("dt", dt)):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    n_steps = int(round(duration / dt))
    if n_steps < 1:
        raise ValueError("duration / dt must cover at least one step")

    try:
        times = np.asarray(list(reward_times), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "reward_times must be a sequence of finite numbers"
        ) from exc
    if times.ndim != 1:
        raise ValueError("reward_times must be a one-dimensional sequence")
    if not np.all(np.isfinite(times)):
        raise ValueError("reward_times must be finite")
    if np.any((times < 0.0) | (times >= duration)):
        raise ValueError("reward_times must lie in [0, duration)")

    try:
        rewards = np.asarray(list(reward_amounts), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "reward_amounts must be a sequence of finite numbers"
        ) from exc
    if rewards.ndim != 1:
        raise ValueError("reward_amounts must be a one-dimensional sequence")
    if not np.all(np.isfinite(rewards)):
        raise ValueError("reward_amounts must be finite")
    if rewards.size != times.size:
        raise ValueError(
            "reward_amounts must have the same length as reward_times"
        )

    if not np.isfinite(value_lr) or value_lr < 0.0 or value_lr > 1.0:
        raise ValueError("value_lr must be finite and lie in [0, 1]")
    if not np.isfinite(value_initial):
        raise ValueError("value_initial must be finite")

    order = np.argsort(times, kind="stable")
    times = times[order]
    rewards = rewards[order]
    steps = np.clip(np.rint(times / dt).astype(int), 0, n_steps - 1)

    value = float(value_initial)
    n_events = times.size
    deltas = np.zeros(n_events, dtype=float)
    values_before = np.zeros(n_events, dtype=float)
    values_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        values_before[index] = value
        delta = float(rewards[index]) - value
        deltas[index] = delta
        value = value + float(value_lr) * delta
        values_after[index] = value
        dopamine_deltas[steps[index]] += delta

    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "rewards": [float(r) for r in rewards],
        "deltas": [float(d) for d in deltas],
        "values_before": [float(v) for v in values_before],
        "values_after": [float(v) for v in values_after],
        "value_final": float(value),
        "dopamine_deltas": dopamine_deltas,
        "duration": float(duration),
        "dt": float(dt),
        "value_lr": float(value_lr),
        "value_initial": float(value_initial),
    }
