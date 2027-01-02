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

``td0_rpe`` extends the same idea to a tabular state-value critic: each event
carries a state (and an optional next state), the critic predicts
``V(s)`` from a learned table, and the one-step temporal-difference error
``delta = reward + gamma * V(s_next) - V(s)`` (with ``V(terminal) = 0``)
drives the same step-level dopamine increments.

``td_lambda_rpe`` adds accumulating state eligibility traces to the tabular
critic: at every event the trace is decayed by ``gamma * lamda`` and
incremented at the current state, the TD error is computed exactly as in
``td0_rpe``, and the value table is updated by ``value_lr * delta * e``.
``lamda = 0`` reproduces ``td0_rpe``; ``lamda = 1`` keeps traces undecayed and
is the Monte-Carlo-like end of the spectrum.

``n_step_rpe`` generalises the tabular critic to n-step returns
``G = reward_0 + gamma*reward_1 + ... + gamma^(n-1)*reward_(n-1) +
gamma^n * V(s'_last)``: every event's error is ``G - V(s)`` against the value
table at the time the event is processed, the value of the event's own state
is updated by ``value_lr * delta``, and ``delta`` feeds the same step-level
dopamine increments. ``n_step = 1`` reproduces ``td0_rpe``; ``gamma = 0``
reproduces the Rescorla-Wagner critic (one shared value) regardless of n.

``actor_critic_rpe`` adds a tabular softmax actor on top of the one-step TD
critic (Sutton & Barto 2018, Section 13.5): the TD error drives both the
critic value update and the policy-gradient update of the state's action
preferences, and still feeds the same step-level dopamine increments.

``q_learning_rpe`` is the off-policy tabular action-value control critic
(Sutton & Barto 2018, Section 6.5): each event's error is
``delta = reward + gamma * max_a' Q(s', a') - Q(s, a)`` (``Q(terminal) = 0``),
``Q(s, a)`` is updated by ``learning_rate * delta``, and ``delta`` feeds the
same step-level dopamine increments.

``sarsa_rpe`` is the on-policy tabular action-value control critic
(Sutton & Barto 2018, Section 6.4): each event's error is
``delta = reward + gamma * Q(s', next_action) - Q(s, a)`` (``Q(terminal) = 0``),
where ``next_action`` is the action actually taken in the next event;
``Q(s, a)`` is updated by ``learning_rate * delta``, and ``delta`` feeds the
same step-level dopamine increments.

``expected_sarsa_rpe`` is the on-policy tabular expected SARSA critic
(Sutton & Barto 2018, Section 6.6): the bootstrap target is the expected
next-state action value under the behaviour policy,
``delta = reward + gamma * sum_a' pi(a'|s') * Q(s', a') - Q(s, a)``
(``Q(terminal) = 0``), which removes the sample variance of the SARSA
next-action bootstrap. ``pi`` is supplied as an ``n_states x n_actions``
probability table (default uniform); a deterministic one-hot policy on the
next taken action reproduces ``sarsa_rpe`` and a greedy policy reproduces
``q_learning_rpe``.

``n_step_sarsa_rpe`` generalises the on-policy action-value critic to n-step
returns (Sutton & Barto 2018, Section 7.1 and Section 7.3): for each event the
target is the discounted sum of the next ``n_step`` rewards (in event-list
order) plus the discounted action value ``Q(s'_last, next_action_last)`` of
the state reached after the last reward used (with ``Q(terminal) = 0``;
``next_action_last`` is the action actually taken in the next event), the
error is ``delta = G - Q(s, a)``, ``Q(s, a)`` is updated by
``learning_rate * delta``, and ``delta`` feeds the same step-level dopamine
increments. ``n_step = 1`` reproduces ``sarsa_rpe`` exactly; ``gamma = 0``
ignores all bootstrapping and action values regardless of ``n_step``.

``watkins_q_lambda_rpe`` adds action-value eligibility traces to the off-policy
Q-learning critic (Sutton & Barto 2018, Section 7.6, eq. 7.11-7.14):
each event computes the Q-learning error
``delta = reward + gamma * max_a' Q(s', a') - Q(s, a)`` (``Q(terminal) = 0``),
increases the accumulating trace at the visited state-action pair, updates the
whole action-value table by ``learning_rate * delta * E`` and then keeps the
traces only if the behaviour policy's next action is greedy in the next state
(``E <- gamma * lamda * E``); otherwise (or after a terminal next state) all
traces are reset to zero. ``delta`` feeds the same step-level dopamine
increments as the other critics. ``lamda = 0`` reduces to one-step Q-learning
and ``gamma = 0`` ignores the traces completely.

``sarsa_lambda_rpe`` is the on-policy SARSA(lambda) critic with accumulating
state-action eligibility traces (Sutton & Barto 2018, Section 12.7): each
event computes ``delta = reward + gamma * Q(s', next_action) - Q(s, a)`` from
the pre-update table, increments ``E(s, a)``, updates
``Q += learning_rate * delta * E`` and then decays ``E <- gamma * lamda * E``
(all traces are reset at a terminal next state). ``lamda = 0`` reproduces
``sarsa_rpe`` exactly; ``gamma = 0`` ignores traces and bootstrapping.

``double_q_learning_rpe`` tabular Double Q-learning critic with two
action-value tables ``Q_A`` and ``Q_B`` (Sutton & Barto 2018, Section 6.7):
each event updates one table ``U`` using ``A* = argmax_a' U(s', a')`` and
bootstraps from the other table ``O``,
``delta = r + gamma O(s', A*) - U(s, a)``; the per-event choice of ``U``
follows ``update_rule`` (``"alternating"`` starts at table A for event index
0 of every call). The element-wise mean of both tables is returned as
``q_table``.

``expected_sarsa_lambda_rpe`` is the on-policy tabular Expected SARSA(lambda)
critic with accumulating state-action eligibility traces (Sutton & Barto 2018,
Section 12.7 backward view with the expectation-based target of Section 6.6):
each event computes
``delta = reward + gamma * sum_a' pi(a'|s') * Q(s', a') - Q(s, a)`` from the
pre-update table, increments ``E(s, a)``, updates
``Q += learning_rate * delta * E`` and then decays ``E <- gamma * lamda * E``
(all traces are reset at a terminal next state). ``lamda = 0`` reproduces
``expected_sarsa_rpe``; a deterministic one-hot policy on the next taken action
reproduces ``sarsa_lambda_rpe``; the default uniform policy averages the
next-state action values.

``n_step_tree_backup_rpe`` is the off-policy tabular n-step Tree Backup
critic (Sutton & Barto 2018, Section 7.5): an n-step action-value critic that
backs up through the full tree of non-taken actions using the target policy
probabilities, without importance-sampling ratios. For an event the return
over up to ``n_step`` events is built backwards: the deepest value is the
policy expectation ``sum_a' pi(a'|s_leaf) * Q(s_leaf, a')`` at the leaf state
(zero for a terminal state), and at every intermediate next state ``x`` the
taken branch (the action of the following event) is weighted by
``pi(a_next|x)`` while all other branches contribute their policy-weighted
action values. ``delta = G - Q(s, a)`` feeds the same step-level dopamine
increments as the other critics; ``n_step = 1`` reproduces
``expected_sarsa_rpe`` and ``gamma = 0`` reduces every return to the event's
own reward.

``n_step_q_sigma_rpe`` is the on-policy unification of ``n_step_sarsa_rpe``
and ``n_step_tree_backup_rpe`` (Sutton & Barto 2018, Section 7.6, Q(sigma)):
each event carries a mixing weight ``sigma`` in ``[0, 1]``; ``sigma = 1``
samples the taken branch and reproduces n-step SARSA, ``sigma = 0`` averages
over the non-taken branches weighted by the target policy (tree backup), and
intermediate values blend the two continuations. ``sigma`` may be one float
applied to every event or a per-event sequence.


``n_step_expected_sarsa_rpe`` is the on-policy tabular n-step Expected SARSA
critic: the n-step return (Sutton & Barto 2018, Section 7.1) with the
expectation-based bootstrap of Expected SARSA (Section 6.6). For each event
the target is the discounted sum of the next ``n_step`` rewards in event-list
order plus the discounted policy expectation
``sum_a' pi(a'|s_leaf) * Q(s_leaf, a')`` at the state reached after the last
reward used; terminal next states truncate the return with no bootstrap.
``n_step = 1`` reproduces ``expected_sarsa_rpe`` exactly; a one-hot ``pi`` on
the taken next action reproduces ``n_step_sarsa_rpe``; the default uniform
policy averages the leaf action values. ``delta = target - Q(s, a)`` feeds the
same step-level dopamine increments as the other tabular critics.


``retrace_lambda_rpe`` is the off-policy tabular Retrace(lambda) critic
(Munos, Stepleton, Harutyunyan & Bellemare 2016; Sutton & Barto 2018,
Section 12.9): for each event the target is the coefficient-weighted
multi-step return
``G_t = Q(s_t, a_t) + delta_t + sum_{k>=1} gamma^k (prod_{i=1..k} c_{t+i}) delta_{t+k}``
with ``delta_j = r_j + gamma * sum_a' pi(a'|s_{j+1}) Q(s_{j+1}, a') - Q(s_j, a_j)``
and trace coefficients ``c_j = lamda * min(1, pi(a_j|s_j) / mu(a_j|s_j))``
(``lamda``-bounded, low-variance, safe for any behaviour policy ``mu``).
Episodes are delimited by terminal next states; ``delta = G_t - Q(s_t, a_t)``
feeds the same step-level dopamine increments as the other tabular critics.

``actor_critic_lambda_rpe`` is the tabular episodic actor-critic with
eligibility traces (Sutton & Barto 2018, Section 13.5, boxed algorithm
"Actor-Critic with Eligibility Traces (episodic)"): a softmax preference
table and a state-value critic, each with its own accumulating eligibility
trace. For an event at state ``s`` with chosen action ``a`` the critic error
is ``delta = reward + gamma * V(s') - V(s)`` (``V(terminal) = 0``); the
critic trace adds ``1`` at ``s``, the actor trace adds the policy-gradient
``1_a - pi(.|s)`` at ``(s, :)``; preferences are updated with
``actor_lr * delta * actor_trace`` and values with
``critic_lr * delta * value_trace``; afterwards both traces are reset at a
terminal next state or decayed by ``gamma * lamda``. ``lamda = 0`` reproduces
``actor_critic_rpe`` exactly.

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


def _prepare_td_inputs(
    event_times,
    states,
    rewards,
    next_states,
    n_states,
    duration,
    dt,
    gamma,
    value_lr,
    value_initial,
):
    """Validate and normalise the shared inputs of the tabular TD critics."""
    for name, value in (("duration", duration), ("dt", dt)):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    n_steps = int(round(duration / dt))
    if n_steps < 1:
        raise ValueError("duration / dt must cover at least one step")
    if isinstance(n_states, (bool, np.bool_)) or not isinstance(
        n_states, (int, np.integer)
    ):
        raise ValueError("n_states must be an integer >= 1")
    if int(n_states) < 1:
        raise ValueError("n_states must be an integer >= 1")
    n_states = int(n_states)
    if not np.isfinite(gamma) or gamma < 0.0 or gamma > 1.0:
        raise ValueError("gamma must be finite and lie in [0, 1]")
    if not np.isfinite(value_lr) or value_lr < 0.0 or value_lr > 1.0:
        raise ValueError("value_lr must be finite and lie in [0, 1]")
    try:
        initial_array = np.asarray(value_initial, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "value_initial must be finite or a sequence of n_states "
            "finite numbers"
        ) from exc
    if initial_array.ndim == 0:
        if not np.isfinite(initial_array):
            raise ValueError("value_initial must be finite")
        values = np.full(n_states, float(initial_array), dtype=float)
        value_initial_out = float(initial_array)
    elif initial_array.ndim == 1:
        if initial_array.size != n_states:
            raise ValueError(
                "value_initial must be a scalar or a sequence of length "
                "n_states"
            )
        if not np.all(np.isfinite(initial_array)):
            raise ValueError("value_initial must be finite")
        values = initial_array.astype(float).copy()
        value_initial_out = [float(v) for v in initial_array]
    else:
        raise ValueError(
            "value_initial must be a scalar or a one-dimensional sequence"
        )

    try:
        times = np.asarray(list(event_times), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "event_times must be a sequence of finite numbers"
        ) from exc
    if times.ndim != 1:
        raise ValueError("event_times must be a one-dimensional sequence")
    if not np.all(np.isfinite(times)):
        raise ValueError("event_times must be finite")
    if np.any((times < 0.0) | (times >= duration)):
        raise ValueError("event_times must lie in [0, duration)")

    try:
        reward_values = np.asarray(list(rewards), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "rewards must be a sequence of finite numbers"
        ) from exc
    if reward_values.ndim != 1:
        raise ValueError("rewards must be a one-dimensional sequence")
    if not np.all(np.isfinite(reward_values)):
        raise ValueError("rewards must be finite")
    if reward_values.size != times.size:
        raise ValueError("rewards must have the same length as event_times")

    try:
        state_list = list(states)
    except TypeError as exc:
        raise ValueError("states must be a sequence of integers") from exc
    try:
        next_list = list(next_states)
    except TypeError as exc:
        raise ValueError(
            "next_states must be a sequence of integers or None"
        ) from exc
    if len(state_list) != times.size:
        raise ValueError("states must have the same length as event_times")
    if len(next_list) != times.size:
        raise ValueError("next_states must have the same length as event_times")
    parsed_states = []
    parsed_next = []
    for index, raw in enumerate(state_list):
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"states[{index}] must be an integer in [0, {n_states})"
            )
        try:
            idx = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"states[{index}] must be an integer in [0, {n_states})"
            ) from exc
        if idx != raw or idx < 0 or idx >= n_states:
            raise ValueError(
                f"states[{index}] must be an integer in [0, {n_states})"
            )
        parsed_states.append(idx)
    for index, raw in enumerate(next_list):
        if raw is None:
            parsed_next.append(None)
            continue
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"next_states[{index}] must be None or an integer in "
                f"[0, {n_states})"
            )
        try:
            idx = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"next_states[{index}] must be None or an integer in "
                f"[0, {n_states})"
            ) from exc
        if idx != raw or idx < 0 or idx >= n_states:
            raise ValueError(
                f"next_states[{index}] must be None or an integer in "
                f"[0, {n_states})"
            )
        parsed_next.append(idx)
    steps = np.clip(np.rint(times / dt).astype(int), 0, n_steps - 1)
    return (
        n_states,
        values,
        value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    )


def td0_rpe(
    event_times,
    states,
    rewards,
    next_states,
    n_states,
    duration,
    dt,
    *,
    gamma=0.9,
    value_lr=0.1,
    value_initial=0.0,
):
    """Tabular one-step temporal-difference (TD(0)) reward prediction error.

    Parameters
    ----------
    event_times : sequence of float
        Event times in ms, each in ``[0, duration)``. Events are processed in
        the given list order (no sorting); each event's error is accumulated
        into the nearest simulation step.
    states : sequence of int
        State index ``s`` of each event, an integer in ``[0, n_states)``.
    rewards : sequence of float
        Reward at each event, finite and the same length as ``event_times``.
    next_states : sequence of int or None
        State index ``s'`` reached after each event, in ``[0, n_states)``; a
        ``None`` entry marks a terminal transition, so ``V(s') = 0`` and the
        bootstrap term vanishes for that event.
    n_states : int
        Number of states in the tabular value function (>= 1).
    duration : float
        Simulation duration in ms (finite, positive).
    dt : float
        Simulation time step in ms (finite, positive); ``n_steps =
        round(duration / dt)`` with the same nearest-step rounding as
        ``dopamine_times``.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    value_lr : float, default 0.1
        Value learning rate, finite and in ``[0, 1]``.
    value_initial : float or sequence of float, default 0.0
        Initial value of every state before any event. Either one finite
        scalar applied to all states, or a finite one-dimensional sequence of
        length ``n_states`` giving each state's initial value (useful to
        continue learning from a previously returned ``value_table``).

    Returns
    -------
    dict
        ``event_times``, ``event_steps``, ``states``, ``next_states``,
        ``rewards``, ``deltas``, ``td_targets``, ``values_before``,
        ``values_after`` (per event, in the given order), ``value_table``
        (final tabular values, length ``n_states``), ``dopamine_deltas``
        (float array of length ``round(duration / dt)`` of signed per-step
        dopamine increments), ``n_states``, ``duration``, ``dt``, ``gamma``,
        ``value_lr`` and ``value_initial``.

    Notes
    -----
    The TD(0) update follows Sutton & Barto (2018), Section 6.1:
    ``delta = r + gamma * V(s_next) - V(s)`` and
    ``V(s) <- V(s) + value_lr * delta``. With ``gamma = 0`` and a terminal
    next state every event, the rule reduces to the Rescorla-Wagner critic of
    :func:`rescorla_wagner_rpe` (one value shared by all events), which makes
    it a direct drop-in for the ``dopamine_deltas`` input of the network STDP
    simulators.
    """
    (
        n_states,
        values,
        value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        value_lr,
        value_initial,
    )
    steps = np.clip(np.rint(times / dt).astype(int), 0, n_steps - 1)
    n_events = times.size
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    values_before = np.zeros(n_events, dtype=float)
    values_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        s_next = parsed_next[index]
        values_before[index] = values[s]
        bootstrap = 0.0 if s_next is None else float(gamma) * values[s_next]
        target = float(reward_values[index]) + bootstrap
        td_targets[index] = target
        delta = target - values[s]
        deltas[index] = delta
        values[s] = values[s] + float(value_lr) * delta
        values_after[index] = values[s]
        dopamine_deltas[steps[index]] += delta

    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "values_before": [float(v) for v in values_before],
        "values_after": [float(v) for v in values_after],
        "value_table": [float(v) for v in values],
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "value_lr": float(value_lr),
        "value_initial": value_initial_out,
    }


def actor_critic_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    gamma=0.9,
    actor_lr=0.1,
    critic_lr=0.1,
    value_initial=0.0,
    preference_initial=0.0,
):
    """Tabular one-step actor-critic with a softmax policy.

    Implements the one-step actor-critic algorithm of Sutton & Barto (2018,
    Section 13.5) with a tabular softmax policy: each state ``s`` has
    preferences ``theta[s, :]`` with ``pi(a|s) = softmax(theta[s])`` and
    ``grad log pi(a|s) = 1_a - pi(.|s)``. Events are processed in the given
    list order. For an event at state ``s`` with action ``a``, reward ``r``
    and next state ``s'`` (``None`` = terminal):

    ``delta = r + gamma * V(s') - V(s)`` (``V(terminal) = 0``, values taken
    before this event's updates);
    ``theta[s, :] += actor_lr * delta * (one_hot(a) - pi(.|s))``;
    ``V(s) += critic_lr * delta``; and ``delta`` is added to the dopamine
    increment of the nearest simulation step (the same step-level path as
    :func:`td0_rpe`).

    With ``actor_lr = 0`` the deltas, targets and value table reproduce
    :func:`td0_rpe` with ``value_lr = critic_lr``, and the resulting
    ``dopamine_deltas`` can drive the reward-modulated STDP pathway directly.

    Parameters
    ----------
    event_times, states, rewards, next_states, n_states, duration, dt
        Same as :func:`td0_rpe`.
    actions : sequence of int
        Chosen action index of each event, an integer in ``[0, n_actions)``.
    n_actions : int
        Number of actions (>= 1).
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    actor_lr : float, default 0.1
        Actor (policy preference) learning rate, finite and in ``[0, 1]``.
    critic_lr : float, default 0.1
        Critic (value) learning rate, finite and in ``[0, 1]``.
    value_initial : float or sequence of float, default 0.0
        Same as :func:`td0_rpe` (used for the critic value table).
    preference_initial : float, sequence of float, or 2-D array-like, default 0.0
        Initial action preferences: a scalar applied to every ``(s, a)``
        entry, a flat sequence of length ``n_states * n_actions`` in
        row-major order, or an ``n_states x n_actions`` nested sequence.

    Returns
    -------
    dict
        ``event_times``, ``event_steps``, ``states``, ``actions``,
        ``rewards``, ``next_states``, ``deltas``, ``td_targets``,
        ``values_before``, ``values_after``, ``value_table``,
        ``dopamine_deltas``, ``policy_before`` (softmax row of the event's
        state before its update, per event), ``policy_after`` (same row
        after the update), ``action_probs`` (probability of the chosen
        action before the update, per event), ``policy_table`` (final
        ``n_states x n_actions`` probabilities), ``preference_table``
        (final ``n_states x n_actions`` action preferences, usable as the
        next call's ``preference_initial``), ``n_states``, ``n_actions``,
        ``duration``, ``dt``, ``gamma``, ``actor_lr``, ``critic_lr``,
        ``value_initial``, ``preference_initial``.
    """
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    for name, value in (
        ("actor_lr", actor_lr),
        ("critic_lr", critic_lr),
    ):
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"{name} must be finite and lie in [0, 1]")
    (
        n_states,
        values,
        value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        critic_lr,
        value_initial,
    )

    try:
        pref_array = np.asarray(preference_initial, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "preference_initial must be finite or a sequence of "
            "n_states * n_actions finite numbers"
        ) from exc
    if pref_array.ndim == 0:
        if not np.isfinite(pref_array):
            raise ValueError("preference_initial must be finite")
        prefs = np.full((n_states, n_actions), float(pref_array), dtype=float)
        preference_initial_out = float(pref_array)
    elif pref_array.ndim == 1:
        if pref_array.size != n_states * n_actions:
            raise ValueError(
                "preference_initial must be a scalar or a sequence of "
                "length n_states * n_actions"
            )
        if not np.all(np.isfinite(pref_array)):
            raise ValueError("preference_initial must be finite")
        prefs = pref_array.astype(float).reshape(n_states, n_actions).copy()
        preference_initial_out = [float(v) for v in pref_array]
    elif pref_array.ndim == 2:
        if pref_array.shape != (n_states, n_actions):
            raise ValueError(
                "preference_initial must have shape (n_states, n_actions)"
            )
        if not np.all(np.isfinite(pref_array)):
            raise ValueError("preference_initial must be finite")
        prefs = pref_array.astype(float).copy()
        preference_initial_out = [
            [float(v) for v in row] for row in pref_array
        ]
    else:
        raise ValueError(
            "preference_initial must be a scalar or a 1-D or 2-D sequence"
        )

    try:
        action_list = list(actions)
    except TypeError as exc:
        raise ValueError("actions must be a sequence of integers") from exc
    if len(action_list) != times.size:
        raise ValueError("actions must have the same length as event_times")
    parsed_actions = []
    for index, raw in enumerate(action_list):
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            )
        try:
            a_idx = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            ) from exc
        if a_idx != raw or a_idx < 0 or a_idx >= n_actions:
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            )
        parsed_actions.append(a_idx)

    def _softmax(row):
        shifted = row - np.max(row)
        exp = np.exp(shifted)
        return exp / np.sum(exp)

    n_events = times.size
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    values_before = np.zeros(n_events, dtype=float)
    values_after = np.zeros(n_events, dtype=float)
    action_probs = np.zeros(n_events, dtype=float)
    policy_before = []
    policy_after = []
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        values_before[index] = values[s]
        prob_row = _softmax(prefs[s])
        policy_before.append([float(p) for p in prob_row])
        action_probs[index] = float(prob_row[a])
        next_state = parsed_next[index]
        target = float(reward_values[index])
        if next_state is not None:
            target += float(gamma) * float(values[next_state])
        td_targets[index] = target
        delta = target - float(values[s])
        deltas[index] = delta
        grad = -prob_row
        grad[a] += 1.0
        prefs[s] = prefs[s] + float(actor_lr) * delta * grad
        values[s] = values[s] + float(critic_lr) * delta
        values_after[index] = values[s]
        policy_after.append([float(p) for p in _softmax(prefs[s])])
        dopamine_deltas[steps[index]] += delta

    policy_table = [
        [float(p) for p in _softmax(prefs[s])] for s in range(n_states)
    ]
    preference_table = [[float(t) for t in row] for row in prefs]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "values_before": [float(v) for v in values_before],
        "values_after": [float(v) for v in values_after],
        "value_table": [float(v) for v in values],
        "dopamine_deltas": dopamine_deltas,
        "action_probs": [float(p) for p in action_probs],
        "policy_before": policy_before,
        "policy_after": policy_after,
        "policy_table": policy_table,
        "preference_table": preference_table,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "actor_lr": float(actor_lr),
        "critic_lr": float(critic_lr),
        "value_initial": value_initial_out,
        "preference_initial": preference_initial_out,
    }


def td_lambda_rpe(
    event_times,
    states,
    rewards,
    next_states,
    n_states,
    duration,
    dt,
    *,
    gamma=0.9,
    lamda=0.9,
    value_lr=0.1,
    value_initial=0.0,
):
    """Tabular TD(lambda) reward prediction error with state eligibility traces.

    The critic is the one-step TD critic of :func:`td0_rpe` extended with
    accumulating state eligibility traces (Sutton & Barto, 2018, Section 12.7,
    eq. 12.5). Events are processed in the given list order, exactly like
    ``td0_rpe``. At event ``t`` with state ``s``:

    * every trace is decayed by ``gamma * lamda`` and ``e[s] += 1``;
    * ``delta = reward + gamma * V(s_next) - V(s)`` (``V(terminal) = 0``);
    * every state is updated by ``V += value_lr * delta * e``;
    * ``delta`` is added to the dopamine increment of the nearest simulation
      step, exactly as in ``td0_rpe`` (events sharing a step are summed).

    Parameters
    ----------
    event_times, states, rewards, next_states, n_states, duration, dt
        Same as :func:`td0_rpe`.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    lamda : float, default 0.9
        Trace-decay parameter, finite and in ``[0, 1]``. With ``lamda = 0``
        the traces collapse to ``e[s] = 1`` at the current state only and the
        rule reduces exactly to :func:`td0_rpe`. With ``gamma = 0`` the trace
        decay ``gamma * lamda`` is zero, so every ``lamda`` reproduces
        ``td0_rpe``.
    value_lr : float, default 0.1
        Value learning rate, finite and in ``[0, 1]``.
    value_initial : float or sequence of float, default 0.0
        Same as :func:`td0_rpe`.

    Returns
    -------
    dict
        The keys of :func:`td0_rpe` (``event_times``, ``event_steps``,
        ``states``, ``next_states``, ``rewards``, ``deltas``, ``td_targets``,
        ``values_before``, ``values_after``, ``value_table``,
        ``dopamine_deltas``, ``n_states``, ``duration``, ``dt``, ``gamma``,
        ``value_lr``, ``value_initial``) plus ``lamda``. ``values_after``
        reports ``V(s)`` of the event's own state after the full trace update.
    """
    if not np.isfinite(lamda) or lamda < 0.0 or lamda > 1.0:
        raise ValueError("lamda must be finite and lie in [0, 1]")
    lamda = float(lamda)
    (
        n_states,
        values,
        value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        value_lr,
        value_initial,
    )

    decay = float(gamma) * lamda
    traces = np.zeros(n_states, dtype=float)
    n_events = times.size
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    values_before = np.zeros(n_events, dtype=float)
    values_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        s_next = parsed_next[index]
        traces *= decay
        traces[s] += 1.0
        values_before[index] = values[s]
        bootstrap = 0.0 if s_next is None else float(gamma) * values[s_next]
        target = float(reward_values[index]) + bootstrap
        td_targets[index] = target
        delta = target - values[s]
        deltas[index] = delta
        values += float(value_lr) * delta * traces
        values_after[index] = values[s]
        dopamine_deltas[steps[index]] += delta

    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "values_before": [float(v) for v in values_before],
        "values_after": [float(v) for v in values_after],
        "value_table": [float(v) for v in values],
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "lamda": lamda,
        "value_lr": float(value_lr),
        "value_initial": value_initial_out,
    }

def n_step_rpe(
    event_times,
    states,
    rewards,
    next_states,
    n_states,
    duration,
    dt,
    *,
    n_step=3,
    gamma=0.9,
    value_lr=0.1,
    value_initial=0.0,
):
    """Tabular on-policy n-step reward prediction error.

    The critic is the one-step TD critic of :func:`td0_rpe` generalised to
    n-step returns (Sutton & Barto, 2018, Section 7.1, eq. 7.1). Events are
    processed in the given list order. For event ``i`` with state ``s`` the
    return is the discounted sum of rewards of the next ``n_step`` events
    (starting at event ``i``) plus the discounted value of the state reached
    after the last reward used:

    ``G = r_i + gamma*r_(i+1) + ... + gamma^(n-1)*r_(i+n-1) + gamma^n*V(s'_(i+n-1))``

    with ``V(terminal) = 0``. The episode ends early when an event's next
    state is ``None``: the return is then truncated at that event's reward
    with no bootstrap. When the event list ends before ``n_step`` rewards
    have been collected, the return is truncated at the last available reward
    and, if its next state is not terminal, bootstrapped from that state's
    current value. The error ``delta = G - V(s)`` is computed against the
    value table at the time the event is processed, then
    ``V(s) <- V(s) + value_lr * delta`` and ``delta`` is added to the
    dopamine increment of the nearest simulation step.

    Parameters
    ----------
    event_times, states, rewards, next_states, n_states, duration, dt
        Same as :func:`td0_rpe`.
    n_step : int, default 3
        Number of reward events in the return, an integer >= 1. ``n_step = 1``
        reproduces :func:`td0_rpe` exactly.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``. With ``gamma = 0`` the
        return is just the event's own reward, so every ``n_step`` reproduces
        :func:`td0_rpe` with ``gamma = 0``.
    value_lr : float, default 0.1
        Value learning rate, finite and in ``[0, 1]``.
    value_initial : float or sequence of float, default 0.0
        Same as :func:`td0_rpe`.

    Returns
    -------
    dict
        The keys of :func:`td0_rpe` (``event_times``, ``event_steps``,
        ``states``, ``next_states``, ``rewards``, ``deltas``, ``td_targets``,
        ``values_before``, ``values_after``, ``value_table``,
        ``dopamine_deltas``, ``n_states``, ``duration``, ``dt``, ``gamma``,
        ``value_lr``, ``value_initial``) plus ``n_step``.
    """
    if isinstance(n_step, (bool, np.bool_)) or not isinstance(
        n_step, (int, np.integer)
    ):
        raise ValueError("n_step must be an integer >= 1")
    if int(n_step) < 1:
        raise ValueError("n_step must be an integer >= 1")
    n_step = int(n_step)
    (
        n_states,
        values,
        value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        value_lr,
        value_initial,
    )

    n_events = times.size
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    values_before = np.zeros(n_events, dtype=float)
    values_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        values_before[index] = values[s]
        total = 0.0
        discount = 1.0
        last = index
        for offset in range(n_step):
            j = index + offset
            if j >= n_events:
                break
            total += discount * float(reward_values[j])
            last = j
            if parsed_next[j] is None:
                discount = 0.0
                break
            discount *= float(gamma)
        if discount != 0.0:
            # Non-terminal after the last reward used: bootstrap from the
            # state reached there (gamma^n after n_step rewards, or the
            # remaining discount when the event list ended early).
            s_boot = parsed_next[last]
            if s_boot is not None:
                total += discount * values[s_boot]
        target = total
        td_targets[index] = target
        delta = target - values[s]
        deltas[index] = delta
        values[s] = values[s] + float(value_lr) * delta
        values_after[index] = values[s]
        dopamine_deltas[steps[index]] += delta

    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "values_before": [float(v) for v in values_before],
        "values_after": [float(v) for v in values_after],
        "value_table": [float(v) for v in values],
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "duration": float(duration),
        "dt": float(dt),
        "n_step": n_step,
        "gamma": float(gamma),
        "value_lr": float(value_lr),
        "value_initial": value_initial_out,
    }


def q_learning_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
):
    """Tabular off-policy Q-learning with step-level dopamine deltas.

    Implements the tabular Q-learning algorithm of Sutton & Barto (2018,
    Section 6.5): each state-action pair has an action value
    ``Q[s, a]``. Events are processed in the given list order. For an event
    at state ``s`` with action ``a``, reward ``r`` and next state ``s'``
    (``None`` = terminal):

    ``delta = r + gamma * max_a' Q(s', a') - Q(s, a)`` (``Q(terminal, .) = 0``,
    values taken before this event's update);
    ``Q(s, a) += learning_rate * delta``; and ``delta`` is added to the
    dopamine increment of the nearest simulation step (the same step-level
    path as :func:`td0_rpe`).

    This is an off-policy update: the bootstrap target maximises over the
    next state's actions, independent of the behaviour action emitted for the
    next event. Ties in ``max`` are broken by the first action index. The
    resulting ``dopamine_deltas`` drive the reward-modulated STDP pathway
    directly.

    Parameters
    ----------
    event_times, states, rewards, next_states, n_states, duration, dt
        Same as :func:`td0_rpe`.
    actions : sequence of int
        Behaviour action index of each event, an integer in ``[0, n_actions)``.
    n_actions : int
        Number of actions (>= 1).
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    learning_rate : float, default 0.1
        Q-learning rate, finite and in ``[0, 1]``.
    q_initial : float, sequence of float, or 2-D array-like, default 0.0
        Initial action values: a scalar applied to every ``(s, a)`` entry, a
        flat sequence of length ``n_states * n_actions`` in row-major order,
        or an ``n_states x n_actions`` nested sequence.

    Returns
    -------
    dict
        ``event_times``, ``event_steps``, ``states``, ``actions``,
        ``rewards``, ``next_states``, ``deltas``, ``td_targets``,
        ``q_values_before`` (Q(s, a) before the event's update, per event),
        ``q_values_after`` (Q(s, a) after the update, per event),
        ``q_table`` (final ``n_states x n_actions`` Q values, usable as the
        next call's ``q_initial``), ``dopamine_deltas``, ``n_states``,
        ``n_actions``, ``duration``, ``dt``, ``gamma``, ``learning_rate``,
        ``q_initial``.
    """
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    try:
        q_array = np.asarray(q_initial, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "q_initial must be finite or a sequence of "
            "n_states * n_actions finite numbers"
        ) from exc
    if q_array.ndim == 0:
        if not np.isfinite(q_array):
            raise ValueError("q_initial must be finite")
        q_values = np.full((n_states, n_actions), float(q_array), dtype=float)
        q_initial_out = float(q_array)
    elif q_array.ndim == 1:
        if q_array.size != n_states * n_actions:
            raise ValueError(
                "q_initial must be a scalar or a sequence of "
                "length n_states * n_actions"
            )
        if not np.all(np.isfinite(q_array)):
            raise ValueError("q_initial must be finite")
        q_values = q_array.astype(float).reshape(n_states, n_actions).copy()
        q_initial_out = [float(v) for v in q_array]
    elif q_array.ndim == 2:
        if q_array.shape != (n_states, n_actions):
            raise ValueError("q_initial must have shape (n_states, n_actions)")
        if not np.all(np.isfinite(q_array)):
            raise ValueError("q_initial must be finite")
        q_values = q_array.astype(float).copy()
        q_initial_out = [[float(v) for v in row] for row in q_array]
    else:
        raise ValueError(
            "q_initial must be a scalar or a 1-D or 2-D sequence"
        )

    try:
        action_list = list(actions)
    except TypeError as exc:
        raise ValueError("actions must be a sequence of integers") from exc
    if len(action_list) != times.size:
        raise ValueError("actions must have the same length as event_times")
    parsed_actions = []
    for index, raw in enumerate(action_list):
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            )
        try:
            a_idx = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            ) from exc
        if a_idx != raw or a_idx < 0 or a_idx >= n_actions:
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            )
        parsed_actions.append(a_idx)

    n_events = times.size
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = q_values[s, a]
        next_state = parsed_next[index]
        target = float(reward_values[index])
        if next_state is not None:
            target += float(gamma) * float(np.max(q_values[next_state]))
        td_targets[index] = target
        delta = target - float(q_values[s, a])
        deltas[index] = delta
        q_values[s, a] = q_values[s, a] + float(learning_rate) * delta
        q_after[index] = q_values[s, a]
        dopamine_deltas[steps[index]] += delta

    q_table = [[float(v) for v in row] for row in q_values]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "q_table": q_table,
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "learning_rate": float(learning_rate),
        "q_initial": q_initial_out,
    }


def _parse_policy_action_sequence(values, n_events, n_actions, name):
    """Parse a per-event action sequence (ints in [0, n_actions))."""
    try:
        items = list(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of integers") from exc
    if len(items) != n_events:
        raise ValueError(f"{name} must have the same length as event_times")
    parsed = []
    for index, raw in enumerate(items):
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"{name}[{index}] must be an integer in [0, {n_actions})"
            )
        try:
            a_idx = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name}[{index}] must be an integer in [0, {n_actions})"
            ) from exc
        if a_idx != raw or a_idx < 0 or a_idx >= n_actions:
            raise ValueError(
                f"{name}[{index}] must be an integer in [0, {n_actions})"
            )
        parsed.append(a_idx)
    return parsed


def _parse_q_initial_array(q_initial, n_states, n_actions):
    """Parse a scalar / flat / nested initial Q table."""
    try:
        q_array = np.asarray(q_initial, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "q_initial must be finite or a sequence of "
            "n_states * n_actions finite numbers"
        ) from exc
    if q_array.ndim == 0:
        if not np.isfinite(q_array):
            raise ValueError("q_initial must be finite")
        q_values = np.full((n_states, n_actions), float(q_array), dtype=float)
        q_initial_out = float(q_array)
    elif q_array.ndim == 1:
        if q_array.size != n_states * n_actions:
            raise ValueError(
                "q_initial must be a scalar or a sequence of "
                "length n_states * n_actions"
            )
        if not np.all(np.isfinite(q_array)):
            raise ValueError("q_initial must be finite")
        q_values = q_array.astype(float).reshape(n_states, n_actions).copy()
        q_initial_out = [float(v) for v in q_array]
    elif q_array.ndim == 2:
        if q_array.shape != (n_states, n_actions):
            raise ValueError("q_initial must have shape (n_states, n_actions)")
        if not np.all(np.isfinite(q_array)):
            raise ValueError("q_initial must be finite")
        q_values = q_array.astype(float).copy()
        q_initial_out = [[float(v) for v in row] for row in q_array]
    else:
        raise ValueError(
            "q_initial must be a scalar or a 1-D or a 2-D sequence"
        )
    return q_values, q_initial_out


def _parse_next_action_sequence(next_actions, n_events, parsed_next, n_actions):
    """Parse per-event next actions: ints in [0, n_actions) or None (terminal)."""
    try:
        next_action_list = list(next_actions)
    except TypeError as exc:
        raise ValueError(
            "next_actions must be a sequence of integers or None"
        ) from exc
    if len(next_action_list) != n_events:
        raise ValueError(
            "next_actions must have the same length as event_times"
        )
    parsed = []
    for index, raw in enumerate(next_action_list):
        if parsed_next[index] is None:
            if raw is not None:
                raise ValueError(
                    f"next_actions[{index}] must be None when "
                    f"next_states[{index}] is None"
                )
            parsed.append(None)
            continue
        if raw is None:
            raise ValueError(
                f"next_actions[{index}] must be an integer in "
                f"[0, {n_actions}) for a non-terminal next state"
            )
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            )
        try:
            a_idx = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            ) from exc
        if a_idx != raw or a_idx < 0 or a_idx >= n_actions:
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            )
        parsed.append(a_idx)
    return parsed


def sarsa_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    next_actions,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
):
    """Tabular on-policy SARSA with step-level dopamine deltas.

    Implements the tabular SARSA algorithm of Sutton & Barto (2018,
    Section 6.4): each state-action pair has an action value
    ``Q[s, a]``. Events are processed in the given list order. For an event
    at state ``s`` with action ``a``, reward ``r``, next state ``s'`` and
    next action ``next_action`` (``None`` = terminal):

    ``delta = r + gamma * Q(s', next_action) - Q(s, a)``
    (``Q(terminal, .) = 0``, values taken before this event's update);
    ``Q(s, a) += learning_rate * delta``; and ``delta`` is added to the
    dopamine increment of the nearest simulation step (the same step-level
    path as :func:`td0_rpe`).

    This is an on-policy update: the bootstrap target uses the action
    actually taken in the next event rather than the greedy maximum.
    Non-terminal next states require an integer ``next_action`` in
    ``[0, n_actions)``; terminal next states require ``next_action=None``.
    The resulting ``dopamine_deltas`` drive the reward-modulated STDP
    pathway directly.

    Parameters
    ----------
    event_times, states, actions, rewards, next_states, n_states, n_actions, duration, dt
        Same as :func:`q_learning_rpe`.
    next_actions : sequence of int or None
        Action taken in the next event for each event; an integer in
        ``[0, n_actions)`` when ``next_states[i]`` is not ``None``, and
        ``None`` when ``next_states[i]`` is ``None``.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    learning_rate : float, default 0.1
        SARSA learning rate, finite and in ``[0, 1]``.
    q_initial : float, sequence of float, or 2-D array-like, default 0.0
        Initial action values: a scalar applied to every ``(s, a)`` entry, a
        flat sequence of length ``n_states * n_actions`` in row-major order,
        or an ``n_states x n_actions`` nested sequence.

    Returns
    -------
    dict
        ``event_times``, ``event_steps``, ``states``, ``actions``,
        ``next_states``, ``next_actions``, ``rewards``, ``deltas``,
        ``td_targets``, ``q_values_before`` (Q(s, a) before the event's
        update, per event), ``q_values_after`` (Q(s, a) after the update,
        per event), ``q_table`` (final ``n_states x n_actions`` Q values,
        usable as the next call's ``q_initial``), ``dopamine_deltas``,
        ``n_states``, ``n_actions``, ``duration``, ``dt``, ``gamma``,
        ``learning_rate``, ``q_initial``.
    """
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not np.isfinite(float(gamma))
        or float(gamma) < 0.0
        or float(gamma) > 1.0
    ):
        raise ValueError("gamma must be finite and lie in [0, 1]")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    q_values, q_initial_out = _parse_q_initial_array(
        q_initial, n_states, n_actions
    )
    n_events = times.size
    parsed_actions = _parse_policy_action_sequence(
        actions, n_events, n_actions, "actions"
    )

    try:
        next_action_list = list(next_actions)
    except TypeError as exc:
        raise ValueError(
            "next_actions must be a sequence of integers or None"
        ) from exc
    if len(next_action_list) != n_events:
        raise ValueError(
            "next_actions must have the same length as event_times"
        )
    parsed_next_actions = []
    for index, raw in enumerate(next_action_list):
        if parsed_next[index] is None:
            if raw is not None:
                raise ValueError(
                    f"next_actions[{index}] must be None when "
                    f"next_states[{index}] is None"
                )
            parsed_next_actions.append(None)
            continue
        if raw is None:
            raise ValueError(
                f"next_actions[{index}] must be an integer in "
                f"[0, {n_actions}) for a non-terminal next state"
            )
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            )
        try:
            a_idx = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            ) from exc
        if a_idx != raw or a_idx < 0 or a_idx >= n_actions:
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            )
        parsed_next_actions.append(a_idx)

    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = q_values[s, a]
        next_state = parsed_next[index]
        target = float(reward_values[index])
        if next_state is not None:
            next_action = parsed_next_actions[index]
            target += float(gamma) * float(q_values[next_state, next_action])
        td_targets[index] = target
        delta = target - float(q_values[s, a])
        deltas[index] = delta
        q_values[s, a] = q_values[s, a] + float(learning_rate) * delta
        q_after[index] = q_values[s, a]
        dopamine_deltas[steps[index]] += delta

    q_table = [[float(v) for v in row] for row in q_values]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "next_actions": parsed_next_actions,
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "q_table": q_table,
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "learning_rate": float(learning_rate),
        "q_initial": q_initial_out,
    }


def expected_sarsa_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
    policy=None,
):
    """Tabular expected SARSA step-level dopamine deltas.

    Implements tabular expected SARSA (Sutton & Barto 2018, Section 6.6):
    state-action pair action values ``Q[s, a]``. Events are processed in
    list order. For event state ``s``, action ``a``, reward ``r`` and next
    state ``s'`` (``None`` terminal):

    ``delta = r + gamma * sum_a' pi(a'|s') * Q(s', a') - Q(s, a)``
    (``Q(terminal, .) = 0``, the whole next-state row is taken before this
    event's update); ``Q(s, a) += learning_rate * delta``; and ``delta`` is
    added to the dopamine increment of the nearest simulation step (the
    step-level path of :func:`td0_rpe`).

    The bootstrap target is the expectation of the next action value under
    the behaviour policy ``pi`` instead of the single sampled action value
    of SARSA. With a one-hot ``pi`` on the next taken action the result
    matches :func:`sarsa_rpe`; with a greedy ``pi`` it matches
    :func:`q_learning_rpe`; the default uniform ``pi`` is the unweighted
    mean of the next-state action values.

    Parameters
    ----------
    event_times, states, actions, rewards, next_states, n_states, n_actions, duration, dt
    Same :func:`q_learning_rpe`.
    gamma : float, default 0.9
    Discount factor, finite and in ``[0, 1]``.
    learning_rate : float, default 0.1
    Expected SARSA learning rate, finite and in ``[0, 1]``.
    q_initial : float, sequence float, or 2-D array-like, default 0.0
    Initial action values: scalar applied to every ``(s, a)`` entry, sequence
    of ``n_states * n_actions`` values in row-major order, or an
    ``n_states x n_actions`` nested sequence.
    policy : sequence of sequences of float, optional
    Behaviour policy table of shape ``(n_states, n_actions)``: each row
    holds non-negative, finite action probabilities summing to 1. When
    omitted, the uniform policy ``1 / n_actions`` is used.

    Returns
    -------
    dict
    ``event_times``, ``event_steps``, ``states``, ``actions``,
    ``next_states``, ``rewards``, ``deltas``, ``td_targets``,
    ``expected_next_values`` (``sum_a' pi(a'|s') Q(s', a')`` per event
    before the update, 0.0 at terminal), ``q_values_before`` (Q(s, a)
    before the event's update), ``q_values_after`` (Q(s, a) after the
    update), ``q_table`` (final ``n_states x n_actions`` table, usable as a
    later call's ``q_initial``), ``policy_table`` (the normalised policy
    actually used), ``dopamine_deltas``, ``n_states``, ``n_actions``,
    ``duration``, ``dt``, ``gamma``, ``learning_rate``, ``q_initial``.
    """
    if (
        isinstance(n_actions, (bool, np.bool_))
        or not isinstance(n_actions, (int, np.integer))
        or int(n_actions) < 1
    ):
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not np.isfinite(float(gamma))
        or float(gamma) < 0.0
        or float(gamma) > 1.0
    ):
        raise ValueError("gamma must be finite and lie in [0, 1]")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    q_values, q_initial_out = _parse_q_initial_array(
        q_initial, n_states, n_actions
    )
    n_events = times.size
    parsed_actions = _parse_policy_action_sequence(
        actions, n_events, n_actions, "actions"
    )

    if policy is None:
        policy_table = np.full(
            (n_states, n_actions), 1.0 / float(n_actions), dtype=float
        )
    else:
        try:
            policy_array = np.asarray(policy)
            if policy_array.dtype == np.bool_:
                raise ValueError(
                    "policy must be a (n_states, n_actions) table of probabilities"
                )
            policy_table = np.asarray(policy, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "policy must be a (n_states, n_actions) table of probabilities"
            ) from exc
        if policy_table.shape != (n_states, n_actions):
            raise ValueError(
                f"policy must have shape ({n_states}, {n_actions})"
            )
        if not np.all(np.isfinite(policy_table)):
            raise ValueError("policy entries must be finite")
        if np.any(policy_table < 0.0):
            raise ValueError("policy entries must be non-negative")
        if not np.allclose(
            policy_table.sum(axis=1), 1.0, rtol=0.0, atol=1e-9
        ):
            raise ValueError("policy rows must sum to 1")
        policy_table = np.array(policy_table, dtype=float, copy=True)

    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    expected_next = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = q_values[s, a]
        next_state = parsed_next[index]
        target = float(reward_values[index])
        if next_state is not None:
            expected = float(
                np.dot(policy_table[next_state], q_values[next_state])
            )
            expected_next[index] = expected
            target += float(gamma) * expected
        td_targets[index] = target
        delta = target - float(q_values[s, a])
        deltas[index] = delta
        q_values[s, a] = q_values[s, a] + float(learning_rate) * delta
        q_after[index] = q_values[s, a]
        dopamine_deltas[steps[index]] += delta

    q_table = [[float(v) for v in row] for row in q_values]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "expected_next_values": [float(v) for v in expected_next],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "q_table": q_table,
        "policy_table": [[float(v) for v in row] for row in policy_table],
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "learning_rate": float(learning_rate),
        "q_initial": q_initial_out,
    }


def n_step_sarsa_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    next_actions,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    n_step=3,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
):
    """Tabular on-policy n-step SARSA with step-level dopamine deltas.

    Implements n-step SARSA of Sutton & Barto (2018, Section 7.1 and
    Section 7.3): the one-step on-policy action-value critic of
    :func:`sarsa_rpe` generalised to n-step returns. Events are processed in
    the given list order. For event ``i`` with state ``s`` and action ``a``
    the return is the discounted sum of the rewards of the next ``n_step``
    events (starting at event ``i``) plus the discounted action value of the
    state reached after the last reward used:

    ``G = r_i + gamma*r_(i+1) + ... + gamma^(n-1)*r_(i+n-1)
    + gamma^n * Q(s'_(i+n-1), next_action_(i+n-1))``

    with ``Q(terminal, .) = 0`` and the values taken before this event's
    update. The episode ends early when an event's next state is ``None``:
    the return is then truncated at that event's reward with no bootstrap.
    When the event list ends before ``n_step`` rewards have been collected,
    the return is truncated at the last available reward and, if its next
    state is not terminal, bootstrapped from that state's current value with
    the remaining discount. The error ``delta = G - Q(s, a)`` is computed
    against the action-value table at the time the event is processed, then
    ``Q(s, a) <- Q(s, a) + learning_rate * delta`` and ``delta`` is added to
    the dopamine increment of the nearest simulation step (the same
    step-level path as :func:`sarsa_rpe`).

    Parameters
    ----------
    event_times, states, actions, rewards, next_states, n_states, n_actions, duration, dt
        Same as :func:`sarsa_rpe`.
    next_actions : sequence of int or None
        Action taken in the next event for each event; an integer in
        ``[0, n_actions)`` when ``next_states[i]`` is not ``None``, and
        ``None`` when ``next_states[i]`` is ``None``.
    n_step : int, default 3
        Number of reward events in the return, an integer >= 1.
        ``n_step = 1`` reproduces :func:`sarsa_rpe` exactly.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``. With ``gamma = 0`` the
        return is just the event's own reward, so every ``n_step`` reproduces
        :func:`sarsa_rpe` with ``gamma = 0``.
    learning_rate : float, default 0.1
        SARSA learning rate, finite and in ``[0, 1]``.
    q_initial : float, sequence of float, or 2-D array-like, default 0.0
        Initial action values: a scalar applied to every ``(s, a)`` entry, a
        flat sequence of length ``n_states * n_actions`` in row-major order,
        or an ``n_states x n_actions`` nested sequence.

    Returns
    -------
    dict
        The keys of :func:`sarsa_rpe` (``event_times``, ``event_steps``,
        ``states``, ``actions``, ``next_states``, ``next_actions``,
        ``rewards``, ``deltas``, ``td_targets``, ``q_values_before``,
        ``q_values_after``, ``q_table``, ``dopamine_deltas``, ``n_states``,
        ``n_actions``, ``duration``, ``dt``, ``gamma``, ``learning_rate``,
        ``q_initial``) plus ``n_step``.
    """
    if isinstance(n_step, (bool, np.bool_)) or not isinstance(
        n_step, (int, np.integer)
    ):
        raise ValueError("n_step must be an integer >= 1")
    if int(n_step) < 1:
        raise ValueError("n_step must be an integer >= 1")
    n_step = int(n_step)
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not np.isfinite(float(gamma))
        or float(gamma) < 0.0
        or float(gamma) > 1.0
    ):
        raise ValueError("gamma must be finite and lie in [0, 1]")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    q_values, q_initial_out = _parse_q_initial_array(
        q_initial, n_states, n_actions
    )
    n_events = times.size
    parsed_actions = _parse_policy_action_sequence(
        actions, n_events, n_actions, "actions"
    )

    try:
        next_action_list = list(next_actions)
    except TypeError as exc:
        raise ValueError(
            "next_actions must be a sequence of integers or None"
        ) from exc
    if len(next_action_list) != n_events:
        raise ValueError(
            "next_actions must have the same length as event_times"
        )
    parsed_next_actions = []
    for index, raw in enumerate(next_action_list):
        if parsed_next[index] is None:
            if raw is not None:
                raise ValueError(
                    f"next_actions[{index}] must be None when "
                    f"next_states[{index}] is None"
                )
            parsed_next_actions.append(None)
            continue
        if raw is None:
            raise ValueError(
                f"next_actions[{index}] must be an integer in "
                f"[0, {n_actions}) for a non-terminal next state"
            )
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            )
        try:
            a_idx = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            ) from exc
        if a_idx != raw or a_idx < 0 or a_idx >= n_actions:
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            )
        parsed_next_actions.append(a_idx)

    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = q_values[s, a]
        total = 0.0
        discount = 1.0
        last = index
        for offset in range(n_step):
            j = index + offset
            if j >= n_events:
                break
            total += discount * float(reward_values[j])
            last = j
            if parsed_next[j] is None:
                discount = 0.0
                break
            discount *= float(gamma)
        if discount != 0.0:
            # Non-terminal after the last reward used: bootstrap from the
            # action value of the state reached there and the action taken
            # next (gamma^n after n_step rewards, or the remaining discount
            # when the event list ended early).
            s_boot = parsed_next[last]
            if s_boot is not None:
                a_boot = parsed_next_actions[last]
                total += discount * float(q_values[s_boot, a_boot])
        target = total
        td_targets[index] = target
        delta = target - float(q_values[s, a])
        deltas[index] = delta
        q_values[s, a] = q_values[s, a] + float(learning_rate) * delta
        q_after[index] = q_values[s, a]
        dopamine_deltas[steps[index]] += delta

    q_table = [[float(v) for v in row] for row in q_values]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "next_actions": parsed_next_actions,
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "q_table": q_table,
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "n_step": n_step,
        "gamma": float(gamma),
        "learning_rate": float(learning_rate),
        "q_initial": q_initial_out,
    }


def watkins_q_lambda_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    next_actions,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    lamda=0.9,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
):
    """Tabular Watkins's Q(lambda) with step-level dopamine deltas.

    Implements Watkins's Q(lambda) of Sutton & Barto (2018, Section 7.6,
    eq. 7.11-7.14): the off-policy Q-learning action-value critic of
    :func:`q_learning_rpe` extended with accumulating state-action
    eligibility traces ``E[s, a]``. Events are processed in the given list
    order. For an event at state ``s`` with action ``a``, reward ``r`` and
    next state ``s'`` (``None`` = terminal):

    * ``delta = r + gamma * max_a' Q(s', a') - Q(s, a)`` with
      ``Q(terminal, .) = 0`` and the values taken before this event's update;
    * the accumulating trace of the visited pair is incremented:
      ``E(s, a) += 1``;
    * every entry is updated by ``Q += learning_rate * delta * E``;
    * if ``s'`` is terminal, or the behaviour policy's next action
      ``next_actions[i]`` is not greedy in ``s'`` with respect to the
      updated Q table, all traces are reset to zero (the off-policy cutoff);
      otherwise every trace is scaled by ``gamma * lamda``;
    * ``delta`` is added to the dopamine increment of the nearest simulation
      step (the same step-level path as :func:`q_learning_rpe`).

    ``lamda = 0`` reproduces :func:`q_learning_rpe`; ``gamma = 0`` ignores
    traces and bootstrapping entirely. ``next_actions[i]`` is an integer in
    ``[0, n_actions)`` when ``next_states[i]`` is not ``None`` and ``None``
    when ``next_states[i]`` is ``None``.

    Parameters
    ----------
    event_times, states, actions, rewards, next_states, n_states, n_actions, duration, dt
        Same as :func:`q_learning_rpe`.
    next_actions : sequence of int or None
        Action taken in the next event for each event; an integer in
        ``[0, n_actions)`` when ``next_states[i]`` is not ``None``, and
        ``None`` when ``next_states[i]`` is ``None``.
    lamda : float, default 0.9
        Trace-decay parameter, finite and in ``[0, 1]``.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    learning_rate : float, default 0.1
        Q-learning rate, finite and in ``[0, 1]``.
    q_initial : float, sequence of float, or 2-D array-like, default 0.0
        Same as :func:`q_learning_rpe`.

    Returns
    -------
    dict
        The keys of :func:`sarsa_rpe` (``event_times``, ``event_steps``,
        ``states``, ``actions``, ``next_states``, ``next_actions``,
        ``rewards``, ``deltas``, ``td_targets``, ``q_values_before``,
        ``q_values_after``, ``q_table``, ``dopamine_deltas``, ``n_states``,
        ``n_actions``, ``duration``, ``dt``, ``gamma``, ``learning_rate``,
        ``q_initial``) plus ``lamda`` and ``eligibility_table`` (the final
        ``n_states x n_actions`` traces).
    """
    if (
        isinstance(lamda, (bool, np.bool_))
        or not isinstance(lamda, (int, float, np.integer, np.floating))
        or not np.isfinite(float(lamda))
        or float(lamda) < 0.0
        or float(lamda) > 1.0
    ):
        raise ValueError("lamda must be finite and lie in [0, 1]")
    lamda = float(lamda)
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not np.isfinite(float(gamma))
        or float(gamma) < 0.0
        or float(gamma) > 1.0
    ):
        raise ValueError("gamma must be finite and lie in [0, 1]")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    q_values, q_initial_out = _parse_q_initial_array(
        q_initial, n_states, n_actions
    )
    n_events = times.size
    parsed_actions = _parse_policy_action_sequence(
        actions, n_events, n_actions, "actions"
    )

    parsed_next_actions = _parse_next_action_sequence(
        next_actions, n_events, parsed_next, n_actions
    )

    traces = np.zeros((n_states, n_actions), dtype=float)
    decay = float(gamma) * lamda
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = q_values[s, a]
        next_state = parsed_next[index]
        target = float(reward_values[index])
        if next_state is not None:
            target += float(gamma) * float(np.max(q_values[next_state]))
        td_targets[index] = target
        delta = target - float(q_values[s, a])
        deltas[index] = delta
        traces[s, a] += 1.0
        q_values = q_values + float(learning_rate) * delta * traces
        q_after[index] = q_values[s, a]
        dopamine_deltas[steps[index]] += delta
        if next_state is None:
            traces[:] = 0.0
        else:
            next_action = parsed_next_actions[index]
            greedy = float(q_values[next_state, next_action]) >= float(
                np.max(q_values[next_state])
            ) - 1e-12
            if greedy:
                traces *= decay
            else:
                traces[:] = 0.0

    q_table = [[float(v) for v in row] for row in q_values]
    eligibility_table = [[float(v) for v in row] for row in traces]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "next_actions": parsed_next_actions,
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "q_table": q_table,
        "eligibility_table": eligibility_table,
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "lamda": lamda,
        "learning_rate": float(learning_rate),
        "q_initial": q_initial_out,
    }



def sarsa_lambda_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    next_actions,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    lamda=0.9,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
):
    """Tabular SARSA(lambda) with accumulating traces and step-level dopamine deltas.

    Implements tabular SARSA(lambda) with accumulating state-action
    eligibility traces (Sutton & Barto 2018, Section 12.7, backward view).
    Events are processed in the given list order. For an event at state ``s``
    with action ``a``, reward ``r``, next state ``s'`` (``None`` = terminal)
    and next action ``a'`` (``next_actions[i]``):

    * ``delta = r + gamma * Q(s', a') - Q(s, a)`` with ``Q(terminal, .) = 0``
      and the values taken before this event's update;
    * the accumulating trace of the visited pair is incremented:
      ``E(s, a) += 1``;
    * every entry is updated by ``Q += learning_rate * delta * E``;
    * if ``s'`` is terminal, all traces are reset to zero; otherwise every
      trace is scaled by ``gamma * lamda``;
    * ``delta`` is added to the dopamine increment of the nearest simulation
      step (the same step-level path as :func:`sarsa_rpe`).

    ``lamda = 0`` reproduces :func:`sarsa_rpe`; ``gamma = 0`` ignores traces
    and bootstrapping entirely. ``next_actions[i]`` is an integer in
    ``[0, n_actions)`` when ``next_states[i]`` is not ``None`` and ``None``
    when ``next_states[i]`` is ``None``.

    Parameters
    ----------
    event_times, states, actions, rewards, next_states, n_states, n_actions, duration, dt
        Same as :func:`sarsa_rpe`.
    next_actions : sequence of int or None
        Action taken in the next event for each event; an integer in
        ``[0, n_actions)`` when ``next_states[i]`` is not ``None``, and
        ``None`` when ``next_states[i]`` is ``None``.
    lamda : float, default 0.9
        Trace-decay parameter, finite and in ``[0, 1]``.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    learning_rate : float, default 0.1
        SARSA learning rate, finite and in ``[0, 1]``.
    q_initial : float, sequence of float, or 2-D array-like, default 0.0
        Same as :func:`sarsa_rpe`.

    Returns
    -------
    dict
        The keys of :func:`sarsa_rpe` (``event_times``, ``event_steps``,
        ``states``, ``actions``, ``next_states``, ``next_actions``,
        ``rewards``, ``deltas``, ``td_targets``, ``q_values_before``,
        ``q_values_after``, ``q_table``, ``dopamine_deltas``, ``n_states``,
        ``n_actions``, ``duration``, ``dt``, ``gamma``, ``learning_rate``,
        ``q_initial``) plus ``lamda`` and ``eligibility_table`` (the final
        ``n_states x n_actions`` traces).
    """
    if (
        isinstance(lamda, (bool, np.bool_))
        or not isinstance(lamda, (int, float, np.integer, np.floating))
        or not np.isfinite(float(lamda))
        or float(lamda) < 0.0
        or float(lamda) > 1.0
    ):
        raise ValueError("lamda must be finite and lie in [0, 1]")
    lamda = float(lamda)
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not np.isfinite(float(gamma))
        or float(gamma) < 0.0
        or float(gamma) > 1.0
    ):
        raise ValueError("gamma must be finite and lie in [0, 1]")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    q_values, q_initial_out = _parse_q_initial_array(
        q_initial, n_states, n_actions
    )
    n_events = times.size
    parsed_actions = _parse_policy_action_sequence(
        actions, n_events, n_actions, "actions"
    )
    parsed_next_actions = _parse_next_action_sequence(
        next_actions, n_events, parsed_next, n_actions
    )

    traces = np.zeros((n_states, n_actions), dtype=float)
    decay = float(gamma) * lamda
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = q_values[s, a]
        next_state = parsed_next[index]
        target = float(reward_values[index])
        if next_state is not None:
            target += float(gamma) * float(
                q_values[next_state, parsed_next_actions[index]]
            )
        td_targets[index] = target
        delta = target - float(q_values[s, a])
        deltas[index] = delta
        traces[s, a] += 1.0
        q_values = q_values + float(learning_rate) * delta * traces
        q_after[index] = q_values[s, a]
        dopamine_deltas[steps[index]] += delta
        if next_state is None:
            traces[:] = 0.0
        else:
            traces *= decay

    q_table = [[float(v) for v in row] for row in q_values]
    eligibility_table = [[float(v) for v in row] for row in traces]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "next_actions": parsed_next_actions,
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "q_table": q_table,
        "eligibility_table": eligibility_table,
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "lamda": lamda,
        "learning_rate": float(learning_rate),
        "q_initial": q_initial_out,
    }


def double_q_learning_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
    q_initial_b=None,
    update_rule="alternating",
):
    """Tabular Double Q-learning with step-level dopamine deltas.

    Implements the Double Q-learning algorithm of Sutton & Barto (2018,
    Section 6.7, Maximization Bias and Double Learning): two action-value
    tables ``Q_A`` and ``Q_B`` are maintained. Each event updates one table
    ``U`` and bootstraps from the other table ``O``:

    ``A* = argmax_a' U(s', a')`` (first action index breaks ties);
    ``delta = r + gamma * O(s', A*) - U(s, a)`` (``U(terminal, .) = 0``,
    values taken before this event's update);
    ``U(s, a) += learning_rate * delta``; and ``delta`` is added to the
    dopamine increment of the nearest simulation step (the same step-level
    path as :func:`td0_rpe`).

    Selecting the next action with one table and estimating its value with
    the other decouples selection from evaluation, which reduces the
    maximization bias of single-table Q-learning. ``update_rule`` picks the
    updated table per event: ``"alternating"`` (event index 0 updates A,
    index 1 updates B, ...), ``"a"`` (always A) or ``"b"`` (always B).
    ``"alternating"`` restarts at table A for event index 0 of every call,
    so continuing from a previous result requires an explicit rule or an
    even-length split. The resulting ``dopamine_deltas`` drive the
    reward-modulated STDP pathway directly.

    Parameters
    ----------
    event_times, states, actions, rewards, next_states, n_states, duration, dt
        Same as :func:`q_learning_rpe`.
    n_actions : int
        Number of actions (>= 1).
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    learning_rate : float, default 0.1
        Step size, finite and in ``[0, 1]``.
    q_initial : float, sequence of float, or 2-D array-like, default 0.0
        Initial values of table ``Q_A``: a scalar applied to every
        ``(s, a)`` entry, a flat sequence of length ``n_states * n_actions``
        in row-major order, or an ``n_states x n_actions`` nested sequence.
    q_initial_b : same forms as ``q_initial`` or None, default None
        Initial values of table ``Q_B``; ``None`` reuses ``q_initial``.
    update_rule : {"alternating", "a", "b"}, default "alternating"
        Which table each event updates.

    Returns
    -------
    dict
        ``event_times``, ``event_steps``, ``states``, ``actions``,
        ``rewards``, ``next_states``, ``deltas``, ``td_targets``,
        ``q_values_before`` and ``q_values_after`` (the updated table's
        Q(s, a) before/after the event's update, per event),
        ``updated_tables`` (per-event ``"a"`` or ``"b"``), ``q_table_a``,
        ``q_table_b`` (final tables), ``q_table`` (their element-wise mean,
        usable as the next call's ``q_initial`` together with
        ``q_table_b`` for ``q_initial_b``), ``dopamine_deltas``,
        ``n_states``, ``n_actions``, ``duration``, ``dt``, ``gamma``,
        ``learning_rate``, ``q_initial``, ``q_initial_b``, ``update_rule``.
    """
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    if not isinstance(update_rule, str) or update_rule not in (
        "alternating",
        "a",
        "b",
    ):
        raise ValueError("update_rule must be 'alternating', 'a' or 'b'")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    def _parse_q_array(value, name):
        try:
            array = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must be finite or a sequence of "
                "n_states * n_actions finite numbers"
            ) from exc
        if array.ndim == 0:
            if not np.isfinite(array):
                raise ValueError(f"{name} must be finite")
            return (
                np.full((n_states, n_actions), float(array), dtype=float),
                float(array),
            )
        if array.ndim == 1:
            if array.size != n_states * n_actions:
                raise ValueError(
                    f"{name} must be a scalar or a sequence of "
                    "length n_states * n_actions"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be finite")
            return (
                array.astype(float).reshape(n_states, n_actions).copy(),
                [float(v) for v in array],
            )
        if array.ndim == 2:
            if array.shape != (n_states, n_actions):
                raise ValueError(
                    f"{name} must have shape (n_states, n_actions)"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be finite")
            return (
                array.astype(float).copy(),
                [[float(v) for v in row] for row in array],
            )
        raise ValueError(f"{name} must be a scalar or a 1-D or 2-D sequence")

    q_a, q_initial_out = _parse_q_array(q_initial, "q_initial")
    if q_initial_b is None:
        q_b = q_a.copy()
        q_initial_b_out = q_initial_out
    else:
        q_b, q_initial_b_out = _parse_q_array(q_initial_b, "q_initial_b")

    try:
        action_list = list(actions)
    except TypeError as exc:
        raise ValueError("actions must be a sequence of integers") from exc
    if len(action_list) != times.size:
        raise ValueError("actions must have the same length as event_times")
    parsed_actions = []
    for index, raw in enumerate(action_list):
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            )
        try:
            a_idx = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            ) from exc
        if a_idx != raw or a_idx < 0 or a_idx >= n_actions:
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            )
        parsed_actions.append(a_idx)

    n_events = times.size
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    updated_tables = []
    for index in range(n_events):
        if update_rule == "alternating":
            which = "a" if index % 2 == 0 else "b"
        else:
            which = update_rule
        updated_tables.append(which)
        if which == "a":
            update_table, other_table = q_a, q_b
        else:
            update_table, other_table = q_b, q_a
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = update_table[s, a]
        next_state = parsed_next[index]
        target = float(reward_values[index])
        if next_state is not None:
            best_next = int(np.argmax(update_table[next_state]))
            target += float(gamma) * float(other_table[next_state, best_next])
        td_targets[index] = target
        delta = target - float(update_table[s, a])
        deltas[index] = delta
        update_table[s, a] = update_table[s, a] + float(learning_rate) * delta
        q_after[index] = update_table[s, a]
        dopamine_deltas[steps[index]] += delta

    q_table_a = [[float(v) for v in row] for row in q_a]
    q_table_b = [[float(v) for v in row] for row in q_b]
    q_table = [
        [0.5 * (float(x) + float(y)) for x, y in zip(row_a, row_b)]
        for row_a, row_b in zip(q_a, q_b)
    ]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "updated_tables": updated_tables,
        "q_table_a": q_table_a,
        "q_table_b": q_table_b,
        "q_table": q_table,
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "learning_rate": float(learning_rate),
        "q_initial": q_initial_out,
        "q_initial_b": q_initial_b_out,
        "update_rule": update_rule,
    }

def expected_sarsa_lambda_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    lamda=0.9,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
    policy=None,
):
    """Tabular Expected SARSA(lambda) with accumulating traces and step-level dopamine deltas.

    Implements tabular Expected SARSA(lambda): the backward view of
    Sarsa(lambda) (Sutton & Barto 2018, Section 12.7) with the
    expectation-based target of Expected Sarsa (Section 6.6). Events are
    processed in the given list order. For an event at state ``s`` with action
    ``a``, reward ``r`` and next state ``s'`` (``None`` = terminal):

    ``delta = r + gamma * sum_a' pi(a'|s') * Q(s', a') - Q(s, a)``

    with ``Q(terminal, .) = 0`` and the whole next-state row taken before this
    event's update; the accumulating trace of the visited pair is incremented
    (``E(s, a) += 1``); every entry is updated by
    ``Q += learning_rate * delta * E``; if ``s'`` is terminal, all traces are
    reset to zero, otherwise every trace is scaled by ``gamma * lamda``; and
    ``delta`` is added to the dopamine increment of the nearest simulation
    step.

    ``lamda = 0`` reproduces :func:`expected_sarsa_rpe`; a deterministic
    one-hot policy on the next taken action reproduces
    :func:`sarsa_lambda_rpe`; the default uniform policy is the unweighted
    mean of the next-state action values. ``gamma = 0`` ignores traces and
    bootstrapping entirely.

    Parameters
    ----------
    event_times, states, actions, rewards, next_states, n_states, n_actions, duration, dt
        Same as :func:`expected_sarsa_rpe`.
    lamda : float, default 0.9
        Trace-decay parameter, finite and in ``[0, 1]``.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    learning_rate : float, default 0.1
        Learning rate, finite and in ``[0, 1]``.
    q_initial : float, sequence of float, or 2-D array-like, default 0.0
        Same as :func:`expected_sarsa_rpe`.
    policy : sequence of sequences of float, optional
        Behaviour policy table of shape ``(n_states, n_actions)``: each row
        holds non-negative, finite action probabilities summing to 1. When
        omitted, the uniform policy ``1 / n_actions`` is used.

    Returns
    -------
    dict
    The keys of :func:`expected_sarsa_rpe` (``event_times``,
    ``event_steps``, ``states``, ``actions``, ``next_states``, ``rewards``,
    ``deltas``, ``td_targets``, ``expected_next_values``,
    ``q_values_before``, ``q_values_after``, ``q_table``, ``policy_table``,
    ``dopamine_deltas``, ``n_states``, ``n_actions``, ``duration``, ``dt``,
    ``gamma``, ``learning_rate``, ``q_initial``) plus ``lamda`` and
    ``eligibility_table`` (the final ``n_states x n_actions`` traces).
    """
    if (
        isinstance(lamda, (bool, np.bool_))
        or not isinstance(lamda, (int, float, np.integer, np.floating))
        or not np.isfinite(float(lamda))
        or float(lamda) < 0.0
        or float(lamda) > 1.0
    ):
        raise ValueError("lamda must be finite and lie in [0, 1]")
    lamda = float(lamda)
    if (
        isinstance(n_actions, (bool, np.bool_))
        or not isinstance(n_actions, (int, np.integer))
        or int(n_actions) < 1
    ):
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not np.isfinite(float(gamma))
        or float(gamma) < 0.0
        or float(gamma) > 1.0
    ):
        raise ValueError("gamma must be finite and lie in [0, 1]")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    q_values, q_initial_out = _parse_q_initial_array(
        q_initial, n_states, n_actions
    )
    n_events = times.size
    parsed_actions = _parse_policy_action_sequence(
        actions, n_events, n_actions, "actions"
    )

    if policy is None:
        policy_table = np.full(
            (n_states, n_actions), 1.0 / float(n_actions), dtype=float
        )
    else:
        try:
            policy_array = np.asarray(policy)
            if policy_array.dtype == np.bool_:
                raise ValueError(
                    "policy must be a (n_states, n_actions) table of probabilities"
                )
            policy_table = np.asarray(policy, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "policy must be a (n_states, n_actions) table of probabilities"
            ) from exc
        if policy_table.shape != (n_states, n_actions):
            raise ValueError(
                f"policy must have shape ({n_states}, {n_actions})"
            )
        if not np.all(np.isfinite(policy_table)):
            raise ValueError("policy entries must be finite")
        if np.any(policy_table < 0.0):
            raise ValueError("policy entries must be non-negative")
        if not np.allclose(
            policy_table.sum(axis=1), 1.0, rtol=0.0, atol=1e-9
        ):
            raise ValueError("policy rows must sum to 1")
        policy_table = np.array(policy_table, dtype=float, copy=True)

    traces = np.zeros((n_states, n_actions), dtype=float)
    decay = float(gamma) * lamda
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    expected_next = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = q_values[s, a]
        next_state = parsed_next[index]
        target = float(reward_values[index])
        if next_state is not None:
            expected = float(
                np.dot(policy_table[next_state], q_values[next_state])
            )
            expected_next[index] = expected
            target += float(gamma) * expected
        td_targets[index] = target
        delta = target - float(q_values[s, a])
        deltas[index] = delta
        traces[s, a] += 1.0
        q_values = q_values + float(learning_rate) * delta * traces
        q_after[index] = q_values[s, a]
        dopamine_deltas[steps[index]] += delta
        if next_state is None:
            traces[:] = 0.0
        else:
            traces *= decay

    q_table = [[float(v) for v in row] for row in q_values]
    eligibility_table = [[float(v) for v in row] for row in traces]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "expected_next_values": [float(v) for v in expected_next],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "q_table": q_table,
        "policy_table": [[float(v) for v in row] for row in policy_table],
        "eligibility_table": eligibility_table,
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "lamda": lamda,
        "learning_rate": float(learning_rate),
        "q_initial": q_initial_out,
    }


def n_step_tree_backup_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    n_step=3,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
    policy=None,
):
    """Tabular n-step Tree Backup with step-level dopamine deltas.

    Implements the n-step Tree Backup algorithm of Sutton & Barto (2018,
    Section 7.5): an off-policy n-step action-value critic that backs up
    through the full tree of non-taken actions using the target policy
    probabilities, without importance-sampling ratios. Events are processed
    in the given list order. For event ``i`` (state ``s``, action ``a``,
    reward ``r``, next state ``s'``) the return covers up to ``n_step``
    events and ends at the first terminal next state inside that window. The
    deepest leaf value is the policy expectation
    ``sum_a' pi(a'|s_leaf) * Q(s_leaf, a')`` of the state reached after the
    last reward used (zero for a terminal state). Moving back up the tree,
    for each intermediate next state ``x`` with taken action ``a_next`` (the
    action of the following event), the taken branch is weighted by
    ``pi(a_next|x)`` while all other branches contribute their policy-weighted
    action values:

    ``G <- r_j + gamma * (sum_a' pi(a'|x) * Q(x, a')
    + pi(a_next|x) * (G - Q(x, a_next)))``

    ``delta = G - Q(s, a)`` is computed against the action-value table at the
    time the event is processed (before this event's update), then
    ``Q(s, a) <- Q(s, a) + learning_rate * delta`` and ``delta`` is added to
    the dopamine increment of the nearest simulation step (the same
    step-level path as the other critics).

    ``n_step = 1`` reproduces :func:`expected_sarsa_rpe`; a one-hot target
    policy on the actions of the trajectory reproduces
    :func:`n_step_sarsa_rpe`; ``gamma = 0`` reduces every return to the
    event's own reward.

    Parameters
    ----------
    event_times, states, actions, rewards, next_states, n_states, n_actions, duration, dt
        Same as :func:`expected_sarsa_rpe`.
    n_step : int, default 3
        Number of reward events in the return, an integer >= 1.
        ``n_step = 1`` reproduces :func:`expected_sarsa_rpe` exactly.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``. With ``gamma = 0`` the
        return is just the event's own reward.
    learning_rate : float, default 0.1
        Tree Backup learning rate, finite and in ``[0, 1]``.
    q_initial : float, sequence of float, or 2-D array-like, default 0.0
        Initial action values: a scalar applied to every ``(s, a)`` entry, a
        flat sequence of length ``n_states * n_actions`` in row-major order,
        or an ``n_states x n_actions`` nested sequence.
    policy : sequence of sequences of float, optional
        Target policy table of shape ``(n_states, n_actions)``: each row holds
        non-negative, finite action probabilities summing to 1. When omitted,
        the uniform policy ``1 / n_actions`` is used.

    Returns
    -------
    dict
        The keys of :func:`expected_sarsa_rpe` (``event_times``,
        ``event_steps``, ``states``, ``actions``, ``next_states``,
        ``rewards``, ``deltas``, ``td_targets``, ``expected_next_values``,
        ``q_values_before``, ``q_values_after``, ``q_table``,
        ``policy_table``, ``dopamine_deltas``, ``n_states``,
        ``n_actions``, ``duration``, ``dt``, ``gamma``, ``learning_rate``,
        ``q_initial``) plus ``n_step``.
    """
    if isinstance(n_step, (bool, np.bool_)) or not isinstance(
        n_step, (int, np.integer)
    ):
        raise ValueError("n_step must be an integer >= 1")
    if int(n_step) < 1:
        raise ValueError("n_step must be an integer >= 1")
    n_step = int(n_step)
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not np.isfinite(float(gamma))
        or float(gamma) < 0.0
        or float(gamma) > 1.0
    ):
        raise ValueError("gamma must be finite and lie in [0, 1]")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    q_values, q_initial_out = _parse_q_initial_array(
        q_initial, n_states, n_actions
    )
    n_events = times.size
    parsed_actions = _parse_policy_action_sequence(
        actions, n_events, n_actions, "actions"
    )
    if policy is None:
        policy_table = np.full(
            (n_states, n_actions), 1.0 / float(n_actions), dtype=float
        )
    else:
        try:
            policy_array = np.asarray(policy)
            if policy_array.dtype == np.bool_:
                raise ValueError(
                    "policy must be a (n_states, n_actions) table of probabilities"
                )
            policy_table = np.asarray(policy, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "policy must be a (n_states, n_actions) table of probabilities"
            ) from exc
        if policy_table.shape != (n_states, n_actions):
            raise ValueError(
                f"policy must have shape ({n_states}, {n_actions})"
            )
        if not np.all(np.isfinite(policy_table)):
            raise ValueError("policy entries must be finite")
        if np.any(policy_table < 0.0):
            raise ValueError("policy entries must be non-negative")
        if not np.allclose(
            policy_table.sum(axis=1), 1.0, rtol=0.0, atol=1e-9
        ):
            raise ValueError("policy rows must sum to 1")
        policy_table = np.array(policy_table, dtype=float, copy=True)

    gamma_value = float(gamma)
    lr_value = float(learning_rate)
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    expected_next = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = q_values[s, a]
        next_state_i = parsed_next[index]
        if next_state_i is not None:
            expected_next[index] = float(
                np.dot(policy_table[next_state_i], q_values[next_state_i])
            )
        max_last = min(index + n_step - 1, n_events - 1)
        last = index
        while last < max_last and parsed_next[last] is not None:
            last += 1
        leaf_state = parsed_next[last]
        if leaf_state is None:
            total = float(reward_values[last])
        else:
            expected_leaf = float(
                np.dot(policy_table[leaf_state], q_values[leaf_state])
            )
            total = float(reward_values[last]) + gamma_value * expected_leaf
        for k in range(last - 1, index - 1, -1):
            x = parsed_next[k]
            a_next = parsed_actions[k + 1]
            expected_x = float(np.dot(policy_table[x], q_values[x]))
            weighted = expected_x + float(policy_table[x, a_next]) * (
                total - float(q_values[x, a_next])
            )
            total = float(reward_values[k]) + gamma_value * weighted
        target = total
        td_targets[index] = target
        delta = target - float(q_values[s, a])
        deltas[index] = delta
        q_values[s, a] = q_values[s, a] + lr_value * delta
        q_after[index] = q_values[s, a]
        dopamine_deltas[steps[index]] += delta

    q_table = [[float(v) for v in row] for row in q_values]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "expected_next_values": [float(v) for v in expected_next],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "q_table": q_table,
        "policy_table": [[float(v) for v in row] for row in policy_table],
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "n_step": n_step,
        "gamma": gamma_value,
        "learning_rate": lr_value,
        "q_initial": q_initial_out,
    }


def n_step_q_sigma_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    next_actions,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    n_step=3,
    sigma=0.5,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
    policy=None,
):
    """Tabular on-policy n-step Q(sigma) with step-level dopamine deltas.

    Implements the on-policy tabular n-step Q(sigma) of Sutton & Barto
    (2018, Section 7.6), the unification of n-step SARSA and n-step Tree
    Backup. Each event carries a mixing weight ``sigma_k`` in ``[0, 1]``.
    For event ``i`` the return covers up to ``n_step`` events and ends at the
    first terminal-next-state event inside the window. The deepest
    continuation at the state reached after the last reward used is the
    blended value ``sigma_last * Q(s_leaf, a_boot) + (1 - sigma_last) *
    sum_a pi(a|s_leaf) Q(s_leaf, a)`` where ``a_boot`` is
    ``next_actions[last]``. Moving back up the window, for each intermediate
    next state ``x`` with taken action ``a_next = next_actions[k]``:

    ``tree_x = sum_a pi(a|x) Q(x, a) + pi(a_next|x) * (G - Q(x, a_next))``
    ``G <- r_k + gamma * (sigma_k * G + (1 - sigma_k) * tree_x)``

    so ``sigma = 1`` everywhere reproduces :func:`n_step_sarsa_rpe` exactly
    and ``sigma = 0`` everywhere reproduces :func:`n_step_tree_backup_rpe`
    exactly when the next actions follow the event trajectory (the action of
    the following event). ``delta = G - Q(s, a)`` is computed against the
    action-value table at the time the event is processed, then
    ``Q(s, a) <- Q(s, a) + learning_rate * delta`` and ``delta`` is added to
    the dopamine increment of the nearest simulation step (the same
    step-level path as the other critics).

    Parameters
    ----------
    event_times, states, actions, rewards, next_states, next_actions, n_states, n_actions, duration, dt
        Same as :func:`sarsa_rpe` / :func:`n_step_sarsa_rpe`.
    n_step : int, default 3
        Number of reward events in the return, an integer >= 1.
    sigma : float or sequence of float, default 0.5
        Mixing weight in ``[0, 1]``: one scalar applied to every event, or a
        sequence of length ``len(event_times)`` with one weight per event.
        ``1`` samples the taken next-action branch, ``0`` uses the target
        policy expectation over all next actions.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``. With ``gamma = 0`` the
        return is just the event's own reward.
    learning_rate : float, default 0.1
        Q(sigma) learning rate, finite and in ``[0, 1]``.
    q_initial : float, sequence of float, or 2-D array-like, default 0.0
        Initial action values, same format as :func:`sarsa_rpe`.
    policy : sequence of sequences of float, optional
        Target policy table of shape ``(n_states, n_actions)``: each row holds
        non-negative, finite action probabilities summing to 1. When omitted,
        the uniform policy ``1 / n_actions`` is used.

    Returns
    -------
    dict
        ``event_times``, ``event_steps``, ``states``, ``actions``,
        ``next_states``, ``next_actions``, ``rewards``, ``deltas``,
        ``td_targets``, ``expected_next_values``, ``q_values_before``,
        ``q_values_after``, ``q_table``, ``policy_table``,
        ``dopamine_deltas``, ``n_states``, ``n_actions``, ``duration``,
        ``dt``, ``n_step``, ``sigma``, ``gamma``, ``learning_rate``,
        ``q_initial``.
    """
    if isinstance(n_step, (bool, np.bool_)) or not isinstance(
        n_step, (int, np.integer)
    ):
        raise ValueError("n_step must be an integer >= 1")
    if int(n_step) < 1:
        raise ValueError("n_step must be an integer >= 1")
    n_step = int(n_step)
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not np.isfinite(float(gamma))
        or float(gamma) < 0.0
        or float(gamma) > 1.0
    ):
        raise ValueError("gamma must be finite and lie in [0, 1]")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    q_values, q_initial_out = _parse_q_initial_array(
        q_initial, n_states, n_actions
    )
    n_events = times.size
    parsed_actions = _parse_policy_action_sequence(
        actions, n_events, n_actions, "actions"
    )

    try:
        next_action_list = list(next_actions)
    except TypeError as exc:
        raise ValueError(
            "next_actions must be a sequence of integers or None"
        ) from exc
    if len(next_action_list) != n_events:
        raise ValueError(
            "next_actions must have the same length as event_times"
        )
    parsed_next_actions = []
    for index, raw in enumerate(next_action_list):
        if parsed_next[index] is None:
            if raw is not None:
                raise ValueError(
                    f"next_actions[{index}] must be None when "
                    f"next_states[{index}] is None"
                )
            parsed_next_actions.append(None)
            continue
        if raw is None:
            raise ValueError(
                f"next_actions[{index}] must be an integer in "
                f"[0, {n_actions}) for a non-terminal next state"
            )
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            )
        try:
            a_idx = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            ) from exc
        if a_idx != raw or a_idx < 0 or a_idx >= n_actions:
            raise ValueError(
                f"next_actions[{index}] must be an integer in [0, {n_actions})"
            )
        parsed_next_actions.append(a_idx)

    if policy is None:
        policy_table = np.full(
            (n_states, n_actions), 1.0 / float(n_actions), dtype=float
        )
    else:
        try:
            policy_array = np.asarray(policy)
            if policy_array.dtype == np.bool_:
                raise ValueError(
                    "policy must be a (n_states, n_actions) table of probabilities"
                )
            policy_table = np.asarray(policy, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "policy must be a (n_states, n_actions) table of probabilities"
            ) from exc
        if policy_table.shape != (n_states, n_actions):
            raise ValueError(
                f"policy must have shape ({n_states}, {n_actions})"
            )
        if not np.all(np.isfinite(policy_table)):
            raise ValueError("policy entries must be finite")
        if np.any(policy_table < 0.0):
            raise ValueError("policy entries must be non-negative")
        if not np.allclose(
            policy_table.sum(axis=1), 1.0, rtol=0.0, atol=1e-9
        ):
            raise ValueError("policy rows must sum to 1")
        policy_table = np.array(policy_table, dtype=float, copy=True)

    if isinstance(sigma, (bool, np.bool_, str, bytes)):
        raise ValueError(
            "sigma must be a scalar in [0, 1] or a sequence of length "
            "len(event_times)"
        )
    try:
        sigma_array = np.asarray(sigma)
        if sigma_array.dtype == np.bool_:
            raise ValueError(
                "sigma must be a scalar in [0, 1] or a sequence of length "
                "len(event_times)"
            )
        sigma_array = np.asarray(sigma, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "sigma must be a scalar in [0, 1] or a sequence of length "
            "len(event_times)"
        ) from exc
    if sigma_array.ndim == 0:
        sigma_values = np.full(n_events, float(sigma_array), dtype=float)
    elif sigma_array.shape == (n_events,):
        sigma_values = sigma_array.astype(float, copy=True)
    else:
        raise ValueError(
            "sigma must be a scalar in [0, 1] or a sequence of length "
            "len(event_times)"
        )
    if not np.all(np.isfinite(sigma_values)):
        raise ValueError("sigma must be finite and lie in [0, 1]")
    if np.any(sigma_values < 0.0) or np.any(sigma_values > 1.0):
        raise ValueError("sigma must be finite and lie in [0, 1]")

    gamma_value = float(gamma)
    lr_value = float(learning_rate)
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    expected_next = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = q_values[s, a]
        next_state_i = parsed_next[index]
        if next_state_i is not None:
            expected_next[index] = float(
                np.dot(policy_table[next_state_i], q_values[next_state_i])
            )
        max_last = min(index + n_step - 1, n_events - 1)
        last = index
        while last < max_last and parsed_next[last] is not None:
            last += 1
        leaf_state = parsed_next[last]
        if leaf_state is None:
            total = float(reward_values[last])
        else:
            expected_leaf = float(
                np.dot(policy_table[leaf_state], q_values[leaf_state])
            )
            a_boot = parsed_next_actions[last]
            sampled_leaf = float(q_values[leaf_state, a_boot])
            sigma_leaf = float(sigma_values[last])
            continuation = (
                sigma_leaf * sampled_leaf
                + (1.0 - sigma_leaf) * expected_leaf
            )
            total = float(reward_values[last]) + gamma_value * continuation
        for k in range(last - 1, index - 1, -1):
            x = parsed_next[k]
            a_next = parsed_next_actions[k]
            expected_x = float(np.dot(policy_table[x], q_values[x]))
            tree_cont = expected_x + float(policy_table[x, a_next]) * (
                total - float(q_values[x, a_next])
            )
            sigma_k = float(sigma_values[k])
            continuation = sigma_k * total + (1.0 - sigma_k) * tree_cont
            total = float(reward_values[k]) + gamma_value * continuation
        target = total
        td_targets[index] = target
        delta = target - float(q_values[s, a])
        deltas[index] = delta
        q_values[s, a] = q_values[s, a] + lr_value * delta
        q_after[index] = q_values[s, a]
        dopamine_deltas[steps[index]] += delta

    q_table = [[float(v) for v in row] for row in q_values]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "next_actions": parsed_next_actions,
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "expected_next_values": [float(v) for v in expected_next],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "q_table": q_table,
        "policy_table": [[float(v) for v in row] for row in policy_table],
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "n_step": n_step,
        "sigma": [float(v) for v in sigma_values],
        "gamma": gamma_value,
        "learning_rate": lr_value,
        "q_initial": q_initial_out,
    }

def n_step_expected_sarsa_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    n_step=3,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
    policy=None,
):
    """Tabular on-policy n-step Expected SARSA with step-level dopamine deltas.

    Implements n-step Expected SARSA: the n-step return of Sutton & Barto
    (2018, Section 7.1) with the policy-expectation bootstrap of Expected
    SARSA (Section 6.6). For event ``i`` with state ``s`` and action ``a`` the
    target is the discounted sum of the rewards of the next ``n_step`` events
    (starting at event ``i`` in list order) plus the discounted expected action
    value of the state reached after the last reward used:

    ``G = r_i + gamma*r_(i+1) + ... + gamma^(n-1)*r_(i+n-1)
    + gamma^n * sum_a' pi(a'|s_leaf) * Q(s_leaf, a')``

    with ``Q(terminal, .) = 0`` and the value table taken before this event's
    update. The episode ends early when an event's next state is ``None``: the
    return is truncated at that event's reward with no bootstrap. When the
    event list ends before ``n_step`` rewards have been collected, the return
    is truncated at the last available reward and, if its next state is not
    terminal, bootstrapped from that state's current expected value with the
    remaining discount. ``delta = G - Q(s, a)`` is computed against the
    action-value table at the time the event is processed, then
    ``Q(s, a) <- Q(s, a) + learning_rate * delta`` and ``delta`` is added to
    the dopamine increment of the nearest simulation step.

    With ``n_step = 1`` the result reproduces :func:`expected_sarsa_rpe`
    exactly. With a one-hot ``pi`` on the action taken in the next event the
    result reproduces :func:`n_step_sarsa_rpe`; with a greedy ``pi`` the leaf
    bootstrap equals the maximum next-state action value. With ``gamma = 0``
    the target is just the event's own reward.

    Parameters
    ----------
    event_times, states, actions, rewards, next_states, n_states, n_actions, duration, dt
        Same as :func:`expected_sarsa_rpe`.
    n_step : int, default 3
        Number of reward events in the return, an integer >= 1.
        ``n_step = 1`` reproduces :func:`expected_sarsa_rpe` exactly.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    learning_rate : float, default 0.1
        Learning rate, finite and in ``[0, 1]``.
    q_initial : float, sequence of float, or 2-D array-like, default 0.0
        Initial action values: scalar applied to every ``(s, a)`` entry,
        flat sequence of length ``n_states * n_actions`` in row-major order,
        or an ``n_states x n_actions`` nested sequence.
    policy : sequence of sequences of float, optional
        Target policy table of shape ``(n_states, n_actions)``: each row
        holds non-negative, finite action probabilities summing to 1. When
        omitted, the uniform policy ``1 / n_actions`` is used.

    Returns
    -------
    dict
        The keys of :func:`expected_sarsa_rpe` (``event_times``,
        ``event_steps``, ``states``, ``actions``, ``next_states``,
        ``rewards``, ``deltas``, ``td_targets``, ``expected_next_values``,
        ``q_values_before``, ``q_values_after``, ``q_table``,
        ``policy_table``, ``dopamine_deltas``, ``n_states``, ``n_actions``,
        ``duration``, ``dt``, ``gamma``, ``learning_rate``, ``q_initial``)
        plus ``n_step``. ``expected_next_values[i]`` is the leaf policy
        expected value used in event ``i``'s bootstrap (0.0 when the return
        was truncated by a terminal state or the event list end).
    """
    if isinstance(n_step, (bool, np.bool_)) or not isinstance(
        n_step, (int, np.integer)
    ):
        raise ValueError("n_step must be an integer >= 1")
    if int(n_step) < 1:
        raise ValueError("n_step must be an integer >= 1")
    n_step = int(n_step)
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not np.isfinite(float(gamma))
        or float(gamma) < 0.0
        or float(gamma) > 1.0
    ):
        raise ValueError("gamma must be finite and lie in [0, 1]")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    q_values, q_initial_out = _parse_q_initial_array(
        q_initial, n_states, n_actions
    )
    n_events = times.size
    parsed_actions = _parse_policy_action_sequence(
        actions, n_events, n_actions, "actions"
    )

    if policy is None:
        policy_table = np.full(
            (n_states, n_actions), 1.0 / float(n_actions), dtype=float
        )
    else:
        try:
            policy_array = np.asarray(policy)
            if policy_array.dtype == np.bool_:
                raise ValueError(
                    "policy must be a (n_states, n_actions) table of probabilities"
                )
            policy_table = np.asarray(policy, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "policy must be a (n_states, n_actions) table of probabilities"
            ) from exc
        if policy_table.shape != (n_states, n_actions):
            raise ValueError(
                f"policy must have shape ({n_states}, {n_actions})"
            )
        if not np.all(np.isfinite(policy_table)):
            raise ValueError("policy entries must be finite")
        if np.any(policy_table < 0.0):
            raise ValueError("policy entries must be non-negative")
        if not np.allclose(
            policy_table.sum(axis=1), 1.0, rtol=0.0, atol=1e-9
        ):
            raise ValueError("policy rows must sum to 1")
        policy_table = np.array(policy_table, dtype=float, copy=True)

    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    expected_next = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = q_values[s, a]
        total = 0.0
        discount = 1.0
        last = index
        for offset in range(n_step):
            j = index + offset
            if j >= n_events:
                break
            total += discount * float(reward_values[j])
            last = j
            if parsed_next[j] is None:
                discount = 0.0
                break
            discount *= float(gamma)
        if discount != 0.0:
            s_boot = parsed_next[last]
            if s_boot is not None:
                expected = float(
                    np.dot(policy_table[s_boot], q_values[s_boot])
                )
                expected_next[index] = expected
                total += discount * expected
        target = total
        td_targets[index] = target
        delta = target - float(q_values[s, a])
        deltas[index] = delta
        q_values[s, a] = q_values[s, a] + float(learning_rate) * delta
        q_after[index] = q_values[s, a]
        dopamine_deltas[steps[index]] += delta

    q_table = [[float(v) for v in row] for row in q_values]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "expected_next_values": [float(v) for v in expected_next],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "q_table": q_table,
        "policy_table": [[float(v) for v in row] for row in policy_table],
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "n_step": n_step,
        "gamma": float(gamma),
        "learning_rate": float(learning_rate),
        "q_initial": q_initial_out,
    }

def retrace_lambda_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    lamda=0.9,
    gamma=0.9,
    learning_rate=0.1,
    q_initial=0.0,
    target_policy=None,
    behavior_policy=None,
):
    """Tabular off-policy Retrace(lambda) with step-level dopamine deltas.

    Implements off-policy tabular Retrace(lambda) (Munos, Stepleton,
    Harutyunyan & Bellemare 2016, "Safe and Efficient Off-Policy Reinforcement
    Learning"; Sutton & Barto 2018, Section 12.9). For event ``t`` with state
    ``s``, action ``a`` and next state ``s'`` (``None`` = terminal) the target
    is the Retrace lambda-return

    ``G_t = Q(s_t, a_t) + delta_t
       + sum_{k >= 1} gamma^k (prod_{i=1..k} c_{t+i}) delta_{t+k}``

    with ``delta_j = r_j + gamma * sum_a' pi(a'|s_{j+1}) Q(s_{j+1}, a')
    - Q(s_j, a_j)`` and ``c_j = lamda * min(1, pi(a_j|s_j) / mu(a_j|s_j))``.
    The episode ends at the first event whose next state is ``None`` (or at
    the end of the event list); the sum stops there. All Q values are taken
    from the table before this event's update. ``delta = G_t - Q(s_t, a_t)``,
    ``Q(s_t, a_t) <- Q(s_t, a_t) + learning_rate * delta`` and ``delta`` is
    added to the dopamine increment of the nearest simulation step.

    Trace coefficients are bounded by ``lamda`` (``min(1, rho) <= 1``), so the
    off-policy corrections never blow up. ``lamda = 0`` reduces to the one-step
    expected-SARSA target ``r + gamma * V_pi(s')`` with ``V_pi(x) =
    sum_a pi(a|x) Q(x, a)``; on-policy (``mu = pi``) the ratios are 1 and the
    return is the ``Q^pi(lambda)`` trace return. ``gamma = 0`` gives the
    per-event immediate reward.

    Parameters
    ----------
    event_times, states, rewards, next_states, n_states, duration, dt
        Same as :func:`sarsa_rpe`.
    actions : sequence of int
        Action taken in each event, an integer in ``[0, n_actions)``.
    n_actions : int
        Number of discrete actions, an integer >= 1.
    lamda : float, default 0.9
        Trace-decay parameter, finite and in ``[0, 1]``.
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    learning_rate : float, default 0.1
        Learning rate, finite and in ``[0, 1]``.
    q_initial : float, sequence of float, or 2-D array-like, default 0.0
        Initial action values: scalar, flat sequence of length
        ``n_states * n_actions`` in row-major order, or an ``n_states x
        n_actions`` nested sequence.
    target_policy : sequence of sequences of float, optional
        Target policy table of shape ``(n_states, n_actions)``: each row holds
        non-negative, finite action probabilities summing to 1. When omitted
        the uniform policy ``1 / n_actions`` is used.
    behavior_policy : sequence of sequences of float, optional
        Behaviour policy table of shape ``(n_states, n_actions)`` with the
        same constraints as ``target_policy``; must be positive on every
        visited state-action pair. When omitted the uniform policy
        ``1 / n_actions`` is used.

    Returns
    -------
    dict
        The keys of :func:`sarsa_rpe` (``event_times``, ``event_steps``,
        ``states``, ``actions``, ``next_states``, ``rewards``, ``deltas``,
        ``td_targets``, ``q_values_before``, ``q_values_after``, ``q_table``,
        ``dopamine_deltas``, ``n_states``, ``n_actions``, ``duration``,
        ``dt``, ``gamma``, ``learning_rate``, ``q_initial``) plus ``lamda``,
        ``target_policy_table`` and ``behavior_policy_table``.
    """
    if (
        isinstance(lamda, (bool, np.bool_))
        or not isinstance(lamda, (int, float, np.integer, np.floating))
        or not np.isfinite(float(lamda))
        or float(lamda) < 0.0
        or float(lamda) > 1.0
    ):
        raise ValueError("lamda must be finite and lie in [0, 1]")
    lamda = float(lamda)
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if (
        isinstance(learning_rate, (bool, np.bool_))
        or not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) < 0.0
        or float(learning_rate) > 1.0
    ):
        raise ValueError("learning_rate must be finite and lie in [0, 1]")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not np.isfinite(float(gamma))
        or float(gamma) < 0.0
        or float(gamma) > 1.0
    ):
        raise ValueError("gamma must be finite and lie in [0, 1]")
    (
        n_states,
        _values,
        _value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        learning_rate,
        0.0,
    )

    q_values, q_initial_out = _parse_q_initial_array(
        q_initial, n_states, n_actions
    )
    n_events = times.size
    parsed_actions = _parse_policy_action_sequence(
        actions, n_events, n_actions, "actions"
    )

    def _policy_table(policy, name):
        if policy is None:
            return np.full(
                (n_states, n_actions), 1.0 / float(n_actions), dtype=float
            )
        try:
            array = np.asarray(policy)
            if array.dtype == np.bool_:
                raise ValueError(
                    f"{name} must be a (n_states, n_actions) table of probabilities"
                )
            table = np.asarray(policy, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must be a (n_states, n_actions) table of probabilities"
            ) from exc
        if table.shape != (n_states, n_actions):
            raise ValueError(
                f"{name} must have shape ({n_states}, {n_actions})"
            )
        if not np.all(np.isfinite(table)):
            raise ValueError(f"{name} entries must be finite")
        if np.any(table < 0.0):
            raise ValueError(f"{name} entries must be non-negative")
        if not np.allclose(table.sum(axis=1), 1.0, rtol=0.0, atol=1e-9):
            raise ValueError(f"{name} rows must sum to 1")
        return np.array(table, dtype=float, copy=True)

    target_table = _policy_table(target_policy, "target_policy")
    behavior_table = _policy_table(behavior_policy, "behavior_policy")
    for index in range(n_events):
        if behavior_table[parsed_states[index], parsed_actions[index]] <= 0.0:
            raise ValueError(
                "behavior_policy must be positive for every visited state-action pair"
            )

    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    q_before = np.zeros(n_events, dtype=float)
    q_after = np.zeros(n_events, dtype=float)
    dopamine_deltas = np.zeros(n_steps, dtype=float)

    def _expected(state):
        if state is None:
            return 0.0
        return float(np.dot(target_table[state], q_values[state]))

    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        q_before[index] = float(q_values[s, a])
        last = index
        while last + 1 < n_events and parsed_next[last] is not None:
            last += 1
        s_last = parsed_states[last]
        a_last = parsed_actions[last]
        g = float(reward_values[last]) + float(gamma) * _expected(
            parsed_next[last]
        )
        for j in range(last - 1, index - 1, -1):
            s_j = parsed_states[j]
            a_j = parsed_actions[j]
            q_j = float(q_values[s_j, a_j])
            delta_j = (
                float(reward_values[j])
                + float(gamma) * _expected(parsed_next[j])
                - q_j
            )
            s_next = parsed_states[j + 1]
            a_next = parsed_actions[j + 1]
            ratio = float(target_table[s_next, a_next]) / float(
                behavior_table[s_next, a_next]
            )
            c_next = lamda * min(1.0, ratio)
            g = (
                q_j
                + delta_j
                + float(gamma)
                * c_next
                * (g - float(q_values[s_next, a_next]))
            )
        td_targets[index] = g
        delta = g - float(q_values[s, a])
        deltas[index] = delta
        q_values[s, a] = float(q_values[s, a]) + float(learning_rate) * delta
        q_after[index] = float(q_values[s, a])
        dopamine_deltas[steps[index]] += delta

    q_table = [[float(v) for v in row] for row in q_values]
    target_policy_table = [[float(v) for v in row] for row in target_table]
    behavior_policy_table = [[float(v) for v in row] for row in behavior_table]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "q_values_before": [float(v) for v in q_before],
        "q_values_after": [float(v) for v in q_after],
        "q_table": q_table,
        "target_policy_table": target_policy_table,
        "behavior_policy_table": behavior_policy_table,
        "dopamine_deltas": dopamine_deltas,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "lamda": lamda,
        "learning_rate": float(learning_rate),
        "q_initial": q_initial_out,
    }
def actor_critic_lambda_rpe(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states,
    n_actions,
    duration,
    dt,
    *,
    gamma=0.9,
    lamda=0.9,
    actor_lr=0.1,
    critic_lr=0.1,
    value_initial=0.0,
    preference_initial=0.0,
):
    """Tabular actor-critic with eligibility traces and a softmax policy.

    Implements the episodic backward view "Actor-Critic with Eligibility
    Traces" of Sutton & Barto (2018, Section 13.5): a tabular softmax policy
    ``pi(a|s) = softmax(theta[s])`` with actor eligibility trace over
    action preferences and a state-value critic with its own state
    eligibility trace. Events are processed in the given list order. For an
    event at state ``s`` with action ``a``, reward ``r`` and next state
    ``s'`` (``None`` = terminal):

    ``delta = r + gamma * V(s') - V(s)`` (``V(terminal) = 0``, values taken
    before this event's updates);
    accumulate the critic trace ``e_v[s] += 1`` and the actor trace
    ``e_h[s, :] += one_hot(a) - pi(.|s)``;
    ``theta += actor_lr * delta * e_h``;
    ``V += critic_lr * delta * e_v``; ``delta`` is added to the dopamine
    increment of the nearest simulation step (the same step-level path as
    :func:`actor_critic_rpe`); finally both traces are reset to zero at a
    terminal next state and decayed by ``gamma * lamda`` otherwise.

    With ``lamda = 0`` this reproduces :func:`actor_critic_rpe` exactly.

    Parameters
    ----------
    event_times, states, rewards, next_states, n_states, duration, dt
        Same as :func:`td0_rpe`.
    actions : sequence of int
        Chosen action index of each event, an integer in ``[0, n_actions)``.
    n_actions : int
        Number of actions (>= 1).
    gamma : float, default 0.9
        Discount factor, finite and in ``[0, 1]``.
    lamda : float, default 0.9
        Trace-decay parameter, finite and in ``[0, 1]``.
    actor_lr : float, default 0.1
        Actor (policy preference) learning rate, finite and in ``[0, 1]``.
    critic_lr : float, default 0.1
        Critic (value) learning rate, finite and in ``[0, 1]``.
    value_initial : float or sequence of float, default 0.0
        Same as :func:`actor_critic_rpe` (used for the critic value table).
    preference_initial : float, sequence of float, or 2-D array-like, default 0.0
        Initial action preferences: a scalar applied to every ``(s, a)``
        entry, a flat sequence of length ``n_states * n_actions`` in
        row-major order, or an ``n_states x n_actions`` nested sequence.

    Returns
    -------
    dict
        The keys of :func:`actor_critic_rpe` (``event_times``,
        ``event_steps``, ``states``, ``actions``, ``rewards``,
        ``next_states``, ``deltas``, ``td_targets``, ``values_before``,
        ``values_after``, ``value_table``, ``dopamine_deltas``,
        ``action_probs``, ``policy_before``, ``policy_after``,
        ``policy_table``, ``preference_table``, ``n_states``,
        ``n_actions``, ``duration``, ``dt``, ``gamma``, ``actor_lr``,
        ``critic_lr``, ``value_initial``, ``preference_initial``) plus
        ``lamda``, ``value_trace_table`` (final state eligibility traces)
        and ``actor_trace_table`` (final ``n_states x n_actions`` actor
        eligibility traces).
    """
    if isinstance(n_actions, (bool, np.bool_)) or not isinstance(
        n_actions, (int, np.integer)
    ):
        raise ValueError("n_actions must be an integer >= 1")
    if int(n_actions) < 1:
        raise ValueError("n_actions must be an integer >= 1")
    n_actions = int(n_actions)
    if not np.isfinite(lamda) or lamda < 0.0 or lamda > 1.0:
        raise ValueError("lamda must be finite and lie in [0, 1]")
    lamda = float(lamda)
    for name, value in (
        ("actor_lr", actor_lr),
        ("critic_lr", critic_lr),
    ):
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"{name} must be finite and lie in [0, 1]")
    (
        n_states,
        values,
        value_initial_out,
        times,
        steps,
        n_steps,
        reward_values,
        parsed_states,
        parsed_next,
    ) = _prepare_td_inputs(
        event_times,
        states,
        rewards,
        next_states,
        n_states,
        duration,
        dt,
        gamma,
        critic_lr,
        value_initial,
    )

    try:
        pref_array = np.asarray(preference_initial, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "preference_initial must be finite or a sequence of "
            "n_states * n_actions finite numbers"
        ) from exc
    if pref_array.ndim == 0:
        if not np.isfinite(pref_array):
            raise ValueError("preference_initial must be finite")
        prefs = np.full((n_states, n_actions), float(pref_array), dtype=float)
        preference_initial_out = float(pref_array)
    elif pref_array.ndim == 1:
        if pref_array.size != n_states * n_actions:
            raise ValueError(
                "preference_initial must be a scalar or a sequence of "
                "length n_states * n_actions"
            )
        if not np.all(np.isfinite(pref_array)):
            raise ValueError("preference_initial must be finite")
        prefs = pref_array.astype(float).reshape(n_states, n_actions).copy()
        preference_initial_out = [float(v) for v in pref_array]
    elif pref_array.ndim == 2:
        if pref_array.shape != (n_states, n_actions):
            raise ValueError(
                "preference_initial must have shape (n_states, n_actions)"
            )
        if not np.all(np.isfinite(pref_array)):
            raise ValueError("preference_initial must be finite")
        prefs = pref_array.astype(float).copy()
        preference_initial_out = [
            [float(v) for v in row] for row in pref_array
        ]
    else:
        raise ValueError(
            "preference_initial must be a scalar or a 1-D or 2-D sequence"
        )

    try:
        action_list = list(actions)
    except TypeError as exc:
        raise ValueError("actions must be a sequence of integers") from exc
    if len(action_list) != times.size:
        raise ValueError("actions must have the same length as event_times")
    parsed_actions = []
    for index, raw in enumerate(action_list):
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            )
        try:
            a_idx = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            ) from exc
        if a_idx != raw or a_idx < 0 or a_idx >= n_actions:
            raise ValueError(
                f"actions[{index}] must be an integer in [0, {n_actions})"
            )
        parsed_actions.append(a_idx)

    def _softmax(row):
        shifted = row - np.max(row)
        exp = np.exp(shifted)
        return exp / np.sum(exp)

    n_events = times.size
    deltas = np.zeros(n_events, dtype=float)
    td_targets = np.zeros(n_events, dtype=float)
    values_before = np.zeros(n_events, dtype=float)
    values_after = np.zeros(n_events, dtype=float)
    action_probs = np.zeros(n_events, dtype=float)
    policy_before = []
    policy_after = []
    dopamine_deltas = np.zeros(n_steps, dtype=float)
    value_traces = np.zeros(n_states, dtype=float)
    actor_traces = np.zeros((n_states, n_actions), dtype=float)
    decay = float(gamma) * lamda
    for index in range(n_events):
        s = parsed_states[index]
        a = parsed_actions[index]
        values_before[index] = values[s]
        prob_row = _softmax(prefs[s])
        policy_before.append([float(p) for p in prob_row])
        action_probs[index] = float(prob_row[a])
        next_state = parsed_next[index]
        target = float(reward_values[index])
        if next_state is not None:
            target += float(gamma) * float(values[next_state])
        td_targets[index] = target
        delta = target - float(values[s])
        deltas[index] = delta
        grad = -prob_row.copy()
        grad[a] += 1.0
        value_traces[s] += 1.0
        actor_traces[s, :] += grad
        prefs = prefs + float(actor_lr) * delta * actor_traces
        values = values + float(critic_lr) * delta * value_traces
        values_after[index] = values[s]
        policy_after.append([float(p) for p in _softmax(prefs[s])])
        dopamine_deltas[steps[index]] += delta
        if next_state is None:
            value_traces[:] = 0.0
            actor_traces[:] = 0.0
        else:
            value_traces *= decay
            actor_traces *= decay

    policy_table = [
        [float(p) for p in _softmax(prefs[s])] for s in range(n_states)
    ]
    preference_table = [[float(t) for t in row] for row in prefs]
    value_trace_table = [float(v) for v in value_traces]
    actor_trace_table = [
        [float(v) for v in row] for row in actor_traces
    ]
    return {
        "event_times": [float(t) for t in times],
        "event_steps": [int(s) for s in steps],
        "states": parsed_states,
        "actions": parsed_actions,
        "next_states": list(parsed_next),
        "rewards": [float(r) for r in reward_values],
        "deltas": [float(d) for d in deltas],
        "td_targets": [float(t) for t in td_targets],
        "values_before": [float(v) for v in values_before],
        "values_after": [float(v) for v in values_after],
        "value_table": [float(v) for v in values],
        "dopamine_deltas": dopamine_deltas,
        "action_probs": [float(p) for p in action_probs],
        "policy_before": policy_before,
        "policy_after": policy_after,
        "policy_table": policy_table,
        "preference_table": preference_table,
        "value_trace_table": value_trace_table,
        "actor_trace_table": actor_trace_table,
        "n_states": n_states,
        "n_actions": n_actions,
        "duration": float(duration),
        "dt": float(dt),
        "gamma": float(gamma),
        "lamda": lamda,
        "actor_lr": float(actor_lr),
        "critic_lr": float(critic_lr),
        "value_initial": value_initial_out,
        "preference_initial": preference_initial_out,
    }
