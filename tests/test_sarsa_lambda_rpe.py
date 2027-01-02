"""Tests for the tabular on-policy SARSA(lambda) critic.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 12.7 "Sarsa(lambda)", backward view with accumulating
state-action eligibility traces:

    delta = R + gamma * Q(S', A') - Q(S, A)
    E(S, A) <- E(S, A) + 1
    Q <- Q + alpha * delta * E
    E <- gamma * lambda * E        (all traces reset at a terminal state)

The critic is on-policy: the bootstrap uses the value of the action actually
taken next, ``next_actions[i]``, rather than the greedy maximum. ``lamda = 0``
reduces to one-step SARSA, ``gamma = 0`` ignores traces and bootstrapping.
The TD errors map into the same step-level dopamine increment path as the
other reward critics.
"""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import _sample_network_weights
from spiking_lab.plasticity import (
    _simulate_stdp_dynamics,
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_stdp,
    simulate_lif_network_stdp_sparse,
)
from spiking_lab.reward import sarsa_lambda_rpe, sarsa_rpe, watkins_q_lambda_rpe

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)

EXPECTED_KEYS = {
    "event_times",
    "event_steps",
    "states",
    "actions",
    "next_states",
    "next_actions",
    "rewards",
    "deltas",
    "td_targets",
    "q_values_before",
    "q_values_after",
    "q_table",
    "eligibility_table",
    "dopamine_deltas",
    "n_states",
    "n_actions",
    "duration",
    "dt",
    "gamma",
    "lamda",
    "learning_rate",
    "q_initial",
}


def _close(actual, expected, atol=1e-12):
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=0.0,
        atol=atol,
    )


def _sl(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    next_actions,
    n_states=2,
    n_actions=2,
    duration=300.0,
    dt=0.1,
    **kwargs,
):
    return sarsa_lambda_rpe(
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
        **kwargs,
    )


def _dense(value):
    return value.toarray() if sparse.issparse(value) else value


def _reference(
    q0,
    states,
    actions,
    rewards,
    next_states,
    next_actions,
    gamma,
    lamda,
    lr,
):
    q = np.array(q0, dtype=float)
    traces = np.zeros_like(q)
    deltas = []
    targets = []
    before = []
    after = []
    for s, a, r, ns, na in zip(
        states, actions, rewards, next_states, next_actions
    ):
        before.append(q[s, a])
        target = r + (gamma * float(q[ns, na]) if ns is not None else 0.0)
        delta = target - q[s, a]
        targets.append(target)
        deltas.append(delta)
        traces[s, a] += 1.0
        q = q + lr * delta * traces
        after.append(q[s, a])
        if ns is None:
            traces[:] = 0.0
        else:
            traces *= gamma * lamda
    return q, traces, deltas, targets, before, after


# ---------------------------------------------------------------------------
# Hand-derived updates
# ---------------------------------------------------------------------------


def test_single_terminal_event_hand_derivation():
    res = _sl([50.0], [0], [1], [1.0], [None], [None])
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.1], [0.0, 0.0]])
    _close(res["eligibility_table"], [[0.0, 0.0], [0.0, 0.0]])
    assert res["states"] == [0]
    assert res["actions"] == [1]
    assert res["next_states"] == [None]
    assert res["next_actions"] == [None]
    assert res["rewards"] == pytest.approx([1.0], abs=1e-12)


def test_single_nonterminal_event_hand_derivation():
    res = _sl(
        [50.0], [0], [1], [1.0], [1], [1],
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    # target = 1.0 + 0.9 * Q(1, 1) = 1.0 + 0.36 = 1.36; delta = 1.36 - 0.2
    assert res["td_targets"] == pytest.approx([1.36], abs=1e-12)
    assert res["deltas"] == pytest.approx([1.16], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.2], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.316], abs=1e-12)
    _close(res["q_table"], [[0.1, 0.316], [0.3, 0.4]])
    _close(res["eligibility_table"], [[0.0, 0.81], [0.0, 0.0]])


def test_on_policy_target_uses_next_action_value():
    greedy_next = _sl(
        [50.0], [0], [0], [0.0], [1], [0],
        q_initial=[[0.0, 0.0], [0.5, 0.0]],
    )
    low_value_next = _sl(
        [50.0], [0], [0], [0.0], [1], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.0]],
    )
    # On-policy SARSA(lambda) bootstraps with the action actually taken:
    # Q(1, 0) = 0.5 -> target 0.45, Q(1, 1) = 0.0 -> target 0.0.
    assert greedy_next["td_targets"] == pytest.approx([0.45], abs=1e-12)
    assert low_value_next["td_targets"] == pytest.approx([0.0], abs=1e-12)
    assert greedy_next["deltas"] == pytest.approx([0.45], abs=1e-12)
    assert low_value_next["deltas"] == pytest.approx([0.0], abs=1e-12)
    _close(greedy_next["q_table"], [[0.045, 0.0], [0.5, 0.0]])
    _close(low_value_next["q_table"], [[0.0, 0.0], [0.5, 0.0]])
    assert greedy_next["eligibility_table"][0][0] == pytest.approx(
        0.81, abs=1e-12
    )
    assert low_value_next["eligibility_table"][0][0] == pytest.approx(
        0.81, abs=1e-12
    )


def test_off_policy_max_bootstrap_differs_from_on_policy_sarsa_lambda():
    # Watkins's Q(lambda) uses max_a' Q(1, a') = 0.5 regardless of next action.
    events = dict(
        q_initial=[[0.0, 0.0], [0.5, 0.0]],
        lamda=0.9, gamma=0.9, learning_rate=0.1,
    )
    on_policy = _sl([50.0], [0], [0], [0.0], [1], [1], **events)
    off_policy = watkins_q_lambda_rpe(
        [50.0], [0], [0], [0.0], [1], [1], 2, 2, 300.0, 0.1, **events
    )
    assert on_policy["td_targets"] == pytest.approx([0.0], abs=1e-12)
    assert off_policy["td_targets"] == pytest.approx([0.45], abs=1e-12)
    _close(on_policy["q_table"], [[0.0, 0.0], [0.5, 0.0]])
    _close(off_policy["q_table"], [[0.045, 0.0], [0.5, 0.0]])


def test_gamma_zero_ignores_bootstrap_and_traces():
    res = _sl(
        [50.0], [0], [0], [1.0], [1], [1],
        q_initial=[[0.2, 0.2], [0.5, 0.5]], gamma=0.0,
    )
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.8], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.28], abs=1e-12)
    _close(res["q_table"], [[0.28, 0.2], [0.5, 0.5]])
    _close(res["eligibility_table"], np.zeros((2, 2)))


@pytest.mark.parametrize("lamda", [0.0, 0.5, 0.9, 1.0])
def test_gamma_zero_matches_one_step_sarsa_independent_of_lamda(lamda):
    events = dict(
        event_times=[20.0, 60.0, 100.0],
        states=[0, 1, 0],
        actions=[1, 0, 0],
        rewards=[0.5, -0.25, 1.0],
        next_states=[1, 0, None],
        next_actions=[0, 0, None],
        duration=150.0, dt=0.1,
    )
    traced = _sl(**events, gamma=0.0, lamda=lamda, learning_rate=0.25)
    one_step = sarsa_rpe(
        events["event_times"], events["states"], events["actions"],
        events["rewards"], events["next_states"], events["next_actions"],
        2, 2, 150.0, 0.1,
        gamma=0.0, learning_rate=0.25,
    )
    for key in (
        "deltas", "td_targets", "q_values_before", "q_values_after",
        "q_table", "dopamine_deltas",
    ):
        _close(traced[key], one_step[key])
    _close(traced["eligibility_table"], np.zeros((2, 2)))


def test_lamda_zero_single_event_leaves_no_trace():
    res = _sl(
        [50.0], [0], [1], [1.0], [1], [1],
        q_initial=[[0.1, 0.2], [0.3, 0.4]], lamda=0.0,
    )
    assert res["td_targets"] == pytest.approx([1.36], abs=1e-12)
    assert res["deltas"] == pytest.approx([1.16], abs=1e-12)
    _close(res["q_table"], [[0.1, 0.316], [0.3, 0.4]])
    _close(res["eligibility_table"], np.zeros((2, 2)))


def test_backward_chain_hand_derivation():
    res = _sl(
        [50.0, 100.0], [0, 1], [0, 0], [0.0, 1.0], [1, None], [0, None],
        n_actions=1, duration=150.0, lamda=0.9, gamma=0.9, learning_rate=0.5,
    )
    # Event 1: delta = 0, trace at (0, 0) becomes 1 -> 0.81 after decay.
    # Event 2: delta = 1 + 0 - 0 = 1, trace at (0, 0) = 0.81 and (1, 0) = 1:
    #          Q(0, 0) += 0.5 * 1 * 0.81 = 0.405; Q(1, 0) = 0.5.
    assert res["deltas"] == pytest.approx([0.0, 1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([0.0, 1.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.0, 0.5], abs=1e-12)
    _close(res["q_table"], [[0.405], [0.5]])
    _close(res["eligibility_table"], np.zeros((2, 1)))


def test_four_state_chain_hand_derivation():
    res = _sl(
        [50.0, 100.0, 150.0, 200.0],
        [0, 1, 2, 3],
        [0, 0, 0, 0],
        [0.0, 0.0, 0.0, 1.0],
        [1, 2, 3, None],
        [0, 0, 0, None],
        n_states=4, n_actions=2, duration=300.0,
        lamda=0.9, gamma=0.9, learning_rate=0.5,
    )
    assert res["deltas"] == pytest.approx([0.0, 0.0, 0.0, 1.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx(
        [0.0, 0.0, 0.0, 0.0], abs=1e-12
    )
    assert res["q_values_after"] == pytest.approx(
        [0.0, 0.0, 0.0, 0.5], abs=1e-12
    )
    expected = [
        [0.2657205, 0.0],
        [0.32805, 0.0],
        [0.405, 0.0],
        [0.5, 0.0],
    ]
    _close(res["q_table"], expected)
    _close(res["eligibility_table"], np.zeros((4, 2)))


def test_trace_accumulates_on_revisit():
    res = _sl(
        [50.0, 100.0], [0, 0], [0, 0], [0.0, 1.0], [1, None], [0, None],
        n_actions=1, lamda=0.9, gamma=0.9, learning_rate=0.1,
    )
    # Event 1: delta = 0, trace[0] = 1 -> 0.81 after decay.
    # Event 2: trace[0] = 0.81 + 1 = 1.81, delta = 1,
    #          Q[0] = 0 + 0.1 * 1 * 1.81 = 0.181.
    assert res["deltas"] == pytest.approx([0.0, 1.0], abs=1e-12)
    assert res["q_values_after"][1] == pytest.approx(0.181, abs=1e-12)
    _close(res["q_table"], [[0.181], [0.0]])
    _close(res["eligibility_table"], [[0.0], [0.0]])


def test_three_visits_accumulate_before_terminal():
    res = _sl(
        [50.0, 100.0], [0, 0], [0, 0], [0.0, 0.5], [1, None], [0, None],
        n_actions=1, lamda=1.0, gamma=1.0, learning_rate=0.1,
    )
    # Event 1: delta = 0, trace[0] stays 1 (gamma * lamda = 1).
    # Event 2: trace[0] = 1 + 1 = 2, delta = 0.5, Q[0] = 0.1 * 0.5 * 2 = 0.1.
    assert res["deltas"] == pytest.approx([0.0, 0.5], abs=1e-12)
    assert res["q_values_after"][1] == pytest.approx(0.1, abs=1e-12)
    _close(res["q_table"], [[0.1], [0.0]])
    _close(res["eligibility_table"], [[0.0], [0.0]])


def test_lamda_one_keeps_traces_without_decay_when_gamma_one():
    kwargs = dict(
        event_times=[0.0, 50.0], states=[0, 1], actions=[0, 0],
        rewards=[0.0, 1.0], next_states=[1, None], next_actions=[0, None],
        n_actions=1, gamma=1.0, learning_rate=0.1,
    )
    full = _sl(lamda=1.0, **kwargs)
    none = _sl(lamda=0.0, **kwargs)
    # gamma = 1, lamda = 1: trace (0, 0) stays 1 and contributes 0.1 at event 2.
    _close(full["q_table"], [[0.1], [0.1]])
    # gamma = 1, lamda = 0: trace is zeroed after event 1, so Q(0, 0) stays 0.
    _close(none["q_table"], [[0.0], [0.1]])


def test_terminal_event_resets_traces_mid_episode():
    res = _sl(
        [50.0, 100.0, 150.0], [0, 1, 2], [0, 0, 0],
        [1.0, 0.0, 1.0], [1, None, None], [0, None, None],
        n_states=3, n_actions=1, learning_rate=0.1,
    )
    # Event 1: delta = 1, Q[0] = 0.1, trace[0] = 0.81; Q[1] is untouched.
    # Event 2: delta = 0 - Q[1] = 0, Q[1] stays 0, terminal reset, E[1] = 1.
    # Event 3: only trace (2, 0) = 1, delta = 1, so Q[2] = 0.1.
    assert res["deltas"] == pytest.approx([1.0, 0.0, 1.0], abs=1e-12)
    _close(res["q_table"], [[0.1], [0.0], [0.1]])
    _close(res["eligibility_table"], np.zeros((3, 1)))


def test_two_actions_have_separate_traces():
    res = _sl(
        [50.0, 100.0], [0, 0], [0, 1], [0.0, 1.0], [1, None], [0, None],
        n_actions=2, lamda=0.9, gamma=0.9, learning_rate=0.1,
    )
    # Event 1: delta = 0 + 0.9 * Q(1, 0) = 0; trace (0, 0) = 1 -> 0.81.
    # Event 2: s=0, a=1, terminal: delta = 1 - 0 = 1; trace (0, 0) = 0.81,
    #          trace (0, 1) = 1; Q(0, 0) = 0.1 * 1 * 0.81 = 0.081,
    #          Q(0, 1) = 0.1 * 1 * 1 = 0.1.
    assert res["deltas"] == pytest.approx([0.0, 1.0], abs=1e-12)
    _close(res["q_table"], [[0.081, 0.1], [0.0, 0.0]])
    _close(res["eligibility_table"], np.zeros((2, 2)))


def test_negative_reward_gives_negative_delta():
    res = _sl([50.0], [0], [0], [-0.5], [None], [None], learning_rate=0.5)
    assert res["deltas"] == pytest.approx([-0.5], abs=1e-12)
    _close(res["q_table"], [[-0.25, 0.0], [0.0, 0.0]])


def test_episode_reset_matches_separate_calls():
    def _events(offset, rewards):
        return dict(
            event_times=[10.0 + offset, 20.0 + offset],
            states=[0, 1], actions=[0, 0], rewards=rewards,
            next_states=[1, None], next_actions=[0, None],
            n_states=2, n_actions=1, duration=200.0, dt=0.1,
            lamda=0.9, gamma=0.9, learning_rate=0.5,
        )

    first_events = _events(0.0, [1.0, 0.0])
    second_events = _events(90.0, [0.0, 1.0])
    combined_payload = {
        key: first_events[key] + second_events[key]
        for key in (
            "event_times", "states", "actions", "rewards",
            "next_states", "next_actions",
        )
    }
    combined = _sl(
        **combined_payload, n_states=2, n_actions=1, duration=200.0, dt=0.1,
        lamda=0.9, gamma=0.9, learning_rate=0.5,
    )
    first = _sl(**_events(0.0, [1.0, 0.0]))
    second = _sl(**_events(90.0, [0.0, 1.0]), q_initial=first["q_table"])
    _close(combined["q_table"], second["q_table"])
    _close(combined["deltas"], first["deltas"] + second["deltas"])
    _close(combined["dopamine_deltas"], first["dopamine_deltas"] + second["dopamine_deltas"])


def test_determinism():
    kwargs = dict(
        event_times=[10.0, 60.0, 120.0], states=[0, 1, 0],
        actions=[1, 0, 0], rewards=[0.5, -0.25, 1.0],
        next_states=[1, 0, None], next_actions=[0, 0, None],
        lamda=0.9, gamma=0.9, learning_rate=0.25,
    )
    first = _sl(**kwargs)
    second = _sl(**kwargs)
    for key in (
        "deltas", "td_targets", "q_values_before", "q_values_after",
        "q_table", "eligibility_table", "dopamine_deltas",
    ):
        _close(first[key], second[key])


# ---------------------------------------------------------------------------
# Reference agreement on random trajectories
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(8))
def test_random_trajectories_match_reference(seed):
    rng = np.random.default_rng(seed)
    n_events = int(rng.integers(5, 25))
    n_states = int(rng.integers(2, 6))
    n_actions = int(rng.integers(1, 4))
    duration = float(rng.integers(150, 400))
    dt = 0.1
    times = [round(float(t), 1) for t in rng.uniform(0.0, duration - 1.0, n_events)]
    states = [int(s) for s in rng.integers(0, n_states, n_events)]
    actions = [int(a) for a in rng.integers(0, n_actions, n_events)]
    next_states = []
    next_actions = []
    for _ in range(n_events):
        if rng.random() < 0.2:
            next_states.append(None)
            next_actions.append(None)
        else:
            next_states.append(int(rng.integers(0, n_states)))
            next_actions.append(int(rng.integers(0, n_actions)))
    rewards = [float(r) for r in rng.normal(0.0, 0.8, n_events)]
    q0 = np.round(rng.normal(0.0, 0.5, (n_states, n_actions)), 2)
    gamma = float(rng.choice([0.0, 0.5, 0.9, 1.0]))
    lamda = float(rng.choice([0.0, 0.5, 0.9, 1.0]))
    lr = float(rng.choice([0.0, 0.25, 0.5, 1.0]))
    res = _sl(
        times, states, actions, rewards, next_states, next_actions,
        n_states=n_states, n_actions=n_actions, duration=duration, dt=dt,
        gamma=gamma, lamda=lamda, learning_rate=lr, q_initial=q0,
    )
    q, traces, deltas, targets, before, after = _reference(
        q0, states, actions, rewards, next_states, next_actions,
        gamma, lamda, lr,
    )
    _close(res["q_table"], q)
    _close(res["eligibility_table"], traces)
    _close(res["deltas"], deltas)
    _close(res["td_targets"], targets)
    _close(res["q_values_before"], before)
    _close(res["q_values_after"], after)
    assert np.all(np.isfinite(np.asarray(res["q_table"])))


def test_random_trajectory_dopamine_step_mapping():
    rng = np.random.default_rng(42)
    n_events = 30
    duration = 200.0
    dt = 0.5
    n_steps = int(round(duration / dt))
    times = [round(float(t), 1) for t in rng.uniform(0.0, duration - 1.0, n_events)]
    states = [int(s) for s in rng.integers(0, 4, n_events)]
    actions = [int(a) for a in rng.integers(0, 3, n_events)]
    next_states = [int(s) for s in rng.integers(0, 4, n_events)]
    next_actions = [int(a) for a in rng.integers(0, 3, n_events)]
    next_states[-1] = None
    next_actions[-1] = None
    rewards = [float(r) for r in rng.normal(0.0, 1.0, n_events)]
    res = _sl(
        times, states, actions, rewards, next_states, next_actions,
        n_states=4, n_actions=3, duration=duration, dt=dt,
    )
    expected = np.zeros(n_steps, dtype=float)
    for t, d in zip(times, res["deltas"]):
        expected[int(round(t / dt))] += d
    _close(res["dopamine_deltas"], expected)
    assert res["dopamine_deltas"].shape == (n_steps,)
    assert res["event_steps"] == [int(round(t / dt)) for t in times]


def test_events_sharing_a_step_sum_dopamine():
    res = _sl(
        [1.0, 1.1], [0, 1], [0, 0], [1.0, 0.5], [None, None], [None, None],
        n_states=2, n_actions=1, duration=10.0, dt=0.5, learning_rate=0.5,
    )
    assert res["event_steps"] == [2, 2]
    assert res["dopamine_deltas"].shape == (20,)
    assert res["dopamine_deltas"][2] == pytest.approx(1.5, abs=1e-12)
    assert np.count_nonzero(res["dopamine_deltas"]) == 1


def test_events_out_of_order_are_processed_in_list_order():
    res = _sl(
        [50.0, 10.0], [1, 0], [0, 0], [1.0, 0.5], [None, None], [None, None],
        n_states=2, n_actions=1, duration=100.0, dt=0.1, learning_rate=0.5,
    )
    assert res["event_times"] == [50.0, 10.0]
    assert res["event_steps"] == [500, 100]
    assert res["deltas"] == pytest.approx([1.0, 0.5], abs=1e-12)
    _close(res["q_table"], [[0.25], [0.5]])


# ---------------------------------------------------------------------------
# Convergence on a chain
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", [0.5, 0.9])
def test_chain_converges_to_discounted_returns(gamma):
    q_initial = 0.0
    n_states = 4
    for _ in range(400):
        res = _sl(
            [50.0, 150.0, 250.0, 350.0],
            [0, 1, 2, 3], [0, 0, 0, 0], [0.0, 0.0, 0.0, 1.0],
            [1, 2, 3, None], [0, 0, 0, None],
            n_states=n_states, n_actions=1, duration=400.0,
            gamma=gamma, lamda=0.9, learning_rate=0.5, q_initial=q_initial,
        )
        q_initial = res["q_table"]
    target = [gamma ** 3, gamma ** 2, gamma, 1.0]
    _close([row[0] for row in q_initial], target, atol=1e-6)


@pytest.mark.parametrize("lamda", [0.0, 0.5, 0.9, 1.0])
def test_chain_converges_for_every_lamda(lamda):
    q_initial = 0.0
    for _ in range(400):
        res = _sl(
            [50.0, 150.0, 250.0, 350.0],
            [0, 1, 2, 3], [0, 0, 0, 0], [0.0, 0.0, 0.0, 1.0],
            [1, 2, 3, None], [0, 0, 0, None],
            n_states=4, n_actions=1, duration=400.0,
            gamma=0.9, lamda=lamda, learning_rate=0.5, q_initial=q_initial,
        )
        q_initial = res["q_table"]
    _close([row[0] for row in q_initial], [0.729, 0.81, 0.9, 1.0], atol=1e-6)


def test_chain_convergence_gamma_sweep():
    observed = {}
    for gamma in (0.0, 0.5, 0.9, 1.0):
        q_initial = 0.0
        for _ in range(300):
            res = _sl(
                [50.0, 150.0, 250.0, 350.0],
                [0, 1, 2, 3], [0, 0, 0, 0], [0.0, 0.0, 0.0, 1.0],
                [1, 2, 3, None], [0, 0, 0, None],
                n_states=4, n_actions=1, duration=400.0,
                gamma=gamma, lamda=0.9, learning_rate=0.5,
                q_initial=q_initial,
            )
            q_initial = res["q_table"]
        observed[gamma] = q_initial[0][0]
    _close(
        [observed[g] for g in (0.0, 0.5, 0.9, 1.0)],
        [0.0, 0.125, 0.729, 1.0],
        atol=1e-6,
    )


def test_reward_scaling_is_linear():
    base = dict(
        event_times=[50.0, 100.0, 150.0],
        states=[0, 1, 0],
        actions=[0, 0, 0],
        next_states=[1, None, 1],
        next_actions=[0, None, 0],
        n_actions=1,
        gamma=0.9,
        lamda=0.9,
        learning_rate=0.25,
    )
    small = _sl(**base, rewards=[1.0, 0.0, 0.5])
    scaled = _sl(**base, rewards=[2.5, 0.0, 1.25])
    _close(scaled["deltas"], np.asarray(small["deltas"]) * 2.5)
    _close(scaled["q_table"], np.asarray(small["q_table"]) * 2.5)


# ---------------------------------------------------------------------------
# Shapes, key set and common inputs
# ---------------------------------------------------------------------------


def test_result_keys_are_exact():
    res = _sl([50.0], [0], [1], [1.0], [None], [None])
    assert set(res) == EXPECTED_KEYS


def test_result_types():
    res = _sl([50.0, 100.0], [0, 1], [0, 0], [1.0, 0.0], [1, None], [0, None])
    for key in (
        "event_times", "event_steps", "states", "actions", "next_states",
        "next_actions", "rewards", "deltas", "td_targets", "q_values_before",
        "q_values_after",
    ):
        assert isinstance(res[key], list), key
    assert all(isinstance(v, int) for v in res["states"])
    assert all(isinstance(v, int) for v in res["actions"])
    assert all(isinstance(v, float) for v in res["deltas"])
    assert isinstance(res["dopamine_deltas"], np.ndarray)
    assert isinstance(res["q_table"], list) and isinstance(res["q_table"][0], list)
    assert isinstance(res["eligibility_table"], list)


def test_empty_events_returns_initial_table_and_zero_traces():
    res = _sl(
        [], [], [], [], [], [], n_states=2, n_actions=2,
        duration=100.0, dt=0.1, q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    _close(res["q_table"], [[0.1, 0.2], [0.3, 0.4]])
    _close(res["eligibility_table"], np.zeros((2, 2)))
    assert res["deltas"] == []
    assert res["td_targets"] == []
    assert res["q_values_before"] == []
    assert res["q_values_after"] == []
    assert res["event_times"] == []
    assert res["event_steps"] == []
    assert res["states"] == []
    assert res["actions"] == []
    assert res["next_states"] == []
    assert res["next_actions"] == []
    assert res["rewards"] == []
    assert res["dopamine_deltas"].shape == (1000,)
    assert np.count_nonzero(res["dopamine_deltas"]) == 0


def test_q_initial_scalar():
    res = _sl([50.0], [0], [1], [1.0], [None], [None], q_initial=0.25)
    assert res["q_initial"] == pytest.approx(0.25, abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.75], abs=1e-12)
    _close(res["q_table"], [[0.25, 0.325], [0.25, 0.25]])


def test_q_initial_flat_list():
    res = _sl(
        [50.0], [0], [1], [1.0], [None], [None],
        q_initial=[0.1, 0.2, 0.3, 0.4],
    )
    _close(res["q_initial"], [0.1, 0.2, 0.3, 0.4])
    assert res["deltas"] == pytest.approx([0.8], abs=1e-12)
    _close(res["q_table"], [[0.1, 0.28], [0.3, 0.4]])


def test_q_initial_nested_list():
    res = _sl(
        [50.0], [0], [1], [1.0], [None], [None],
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    _close(res["q_initial"], [[0.1, 0.2], [0.3, 0.4]])
    assert res["deltas"] == pytest.approx([0.8], abs=1e-12)
    _close(res["q_table"], [[0.1, 0.28], [0.3, 0.4]])


def test_lamda_is_recorded_in_result():
    res = _sl([50.0], [0], [0], [1.0], [None], [None], lamda=0.7)
    assert res["lamda"] == pytest.approx(0.7, abs=1e-12)
    assert res["gamma"] == pytest.approx(0.9, abs=1e-12)
    assert res["learning_rate"] == pytest.approx(0.1, abs=1e-12)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_lamda",
    [-0.1, 1.1, float("nan"), float("inf"), float("-inf"), True, False,
     "0.9", None, [0.5], 1 + 0j],
)
def test_invalid_lamda(bad_lamda):
    with pytest.raises(ValueError, match="lamda must be finite and lie in \\[0, 1\\]"):
        _sl([0.0], [0], [0], [1.0], [None], [None], lamda=bad_lamda)


@pytest.mark.parametrize("lamda", [0, 1, 0.0, 0.5, 1.0, np.float64(0.25), np.int64(1)])
def test_valid_lamda_boundaries(lamda):
    res = _sl(
        [0.0], [0], [0], [1.0], [None], [None], lamda=lamda, learning_rate=0.0
    )
    assert res["lamda"] == pytest.approx(float(lamda), abs=1e-12)


@pytest.mark.parametrize("n_actions", [0, -1, True, False, 1.5, "2", None])
def test_invalid_n_actions(n_actions):
    with pytest.raises(ValueError, match="n_actions must be an integer >= 1"):
        _sl([0.0], [0], [0], [1.0], [None], [None], n_actions=n_actions)


@pytest.mark.parametrize(
    "bad_rate", [-0.1, 1.1, float("nan"), float("inf"), True, "0.1", None]
)
def test_invalid_learning_rate(bad_rate):
    with pytest.raises(
        ValueError, match="learning_rate must be finite and lie in \\[0, 1\\]"
    ):
        _sl([0.0], [0], [0], [1.0], [None], [None], learning_rate=bad_rate)


@pytest.mark.parametrize(
    "bad_gamma", [-0.1, 1.1, float("nan"), float("inf"), True, "0.9", None]
)
def test_invalid_gamma(bad_gamma):
    with pytest.raises(
        ValueError, match="gamma must be finite and lie in \\[0, 1\\]"
    ):
        _sl([0.0], [0], [0], [1.0], [None], [None], gamma=bad_gamma)


@pytest.mark.parametrize(
    "duration,dt", [(0.0, 0.1), (-1.0, 0.1), (1.0, 0.0), (1.0, -0.1)]
)
def test_invalid_duration_or_dt(duration, dt):
    with pytest.raises(ValueError):
        _sl(
            [0.0], [0], [0], [1.0], [None], [None],
            duration=duration, dt=dt,
        )


@pytest.mark.parametrize("n_states", [0, -1, True, 1.5, "2", None])
def test_invalid_n_states(n_states):
    with pytest.raises(ValueError, match="n_states must be an integer >= 1"):
        _sl([0.0], [0], [0], [1.0], [None], [None], n_states=n_states)


@pytest.mark.parametrize("bad_time", [-0.1, 300.0, float("nan"), None])
def test_invalid_event_times(bad_time):
    with pytest.raises(ValueError):
        _sl([bad_time], [0], [0], [1.0], [None], [None])


@pytest.mark.parametrize(
    "bad_rewards", [[float("nan")], [float("inf")], 1.0]
)
def test_invalid_rewards(bad_rewards):
    with pytest.raises(ValueError):
        _sl([0.0], [0], [0], bad_rewards, [None], [None])


def test_invalid_reward_length_raises():
    with pytest.raises(ValueError):
        _sl([0.0, 50.0], [0], [0], [1.0], [None], [None])


@pytest.mark.parametrize(
    "states,next_states,next_actions",
    [
        ([2], [None], [None]),
        ([0], [None], [0]),
        ([True], [None], [None]),
        ([0], [0.5], [0]),
        ([0], [2], [0]),
        ([0], [None, None], [None]),
    ],
)
def test_invalid_states_or_next_states(states, next_states, next_actions):
    with pytest.raises(ValueError):
        _sl([0.0], states, [0], [1.0], next_states, next_actions)


@pytest.mark.parametrize(
    "bad_actions", [[2], [-1], [0.5], [True], ["0"], [None]]
)
def test_invalid_actions(bad_actions):
    with pytest.raises(ValueError):
        _sl([0.0], [0], bad_actions, [1.0], [None], [None])


def test_action_length_mismatch_raises():
    with pytest.raises(ValueError):
        _sl([0.0, 50.0], [0, 0], [0], [1.0, 0.0], [None, None], [None, None])


def test_actions_not_sequence_raises():
    with pytest.raises(ValueError):
        _sl([0.0], [0], 0, [1.0], [None], [None])


@pytest.mark.parametrize(
    "bad_next_actions", [[2], [-1], [0.5], [True], ["0"]]
)
def test_invalid_next_actions(bad_next_actions):
    with pytest.raises(ValueError):
        _sl([0.0], [0], [0], [1.0], [1], bad_next_actions)


def test_next_actions_length_mismatch_raises():
    with pytest.raises(ValueError):
        _sl([0.0, 50.0], [0, 0], [0, 0], [1.0, 0.0], [1, None], [0])


def test_next_actions_not_sequence_raises():
    with pytest.raises(ValueError):
        _sl([0.0], [0], [0], [1.0], [None], 0)


def test_terminal_next_state_requires_none_next_action():
    with pytest.raises(ValueError, match="must be None"):
        _sl([0.0], [0], [0], [1.0], [None], [0])


def test_nonterminal_next_state_requires_next_action():
    with pytest.raises(ValueError, match="non-terminal"):
        _sl([0.0], [0], [0], [1.0], [1], [None])


def test_invalid_q_initial_raises():
    with pytest.raises(ValueError):
        _sl([0.0], [0], [0], [1.0], [None], [None], q_initial=[1.0, 2.0])
    with pytest.raises(ValueError):
        _sl(
            [0.0], [0], [0], [1.0], [None], [None],
            q_initial=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        )
    with pytest.raises(ValueError):
        _sl([0.0], [0], [0], [1.0], [None], [None], q_initial=float("nan"))
    with pytest.raises(ValueError):
        _sl([0.0], [0], [0], [1.0], [None], [None], q_initial="x")


def test_integer_valued_floats_and_numpy_ints_accepted():
    res = _sl(
        [np.float64(0.0)], [np.float64(0.0)], [np.float64(0.0)], [1.0],
        [np.int64(1)], [np.int64(1)],
        q_initial=[[0.0, 0.0], [0.5, 0.2]],
    )
    assert res["td_targets"] == pytest.approx([1.0 + 0.9 * 0.2], abs=1e-12)
    assert res["states"] == [0]
    assert res["next_states"] == [1]
    assert res["next_actions"] == [1]


def test_tuple_and_numpy_sequences_accepted():
    res = _sl(
        (0.0, 50.0), np.array([0, 1]), np.array([0, 1]),
        np.array([1.0, 0.5]), [1, None], (0, None),
        duration=150.0,
    )
    assert res["deltas"] == pytest.approx([1.0, 0.5], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0, 0.5], abs=1e-12)
    assert res["actions"] == [0, 1]
    assert res["next_actions"] == [0, None]


# ---------------------------------------------------------------------------
# Dopamine deltas driving the spiking STDP simulator
# ---------------------------------------------------------------------------


def _zero_signal():
    return _sl(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None], [None, None],
        learning_rate=0.5, duration=150.0,
    )


def _positive_signal(reward=0.02):
    return _sl(
        [50.0], [0], [0], [reward], [None], [None],
        learning_rate=0.1, duration=150.0,
    )


def test_zero_delta_gates_all_plasticity():
    signal = _zero_signal()
    assert np.count_nonzero(signal["dopamine_deltas"]) == 0
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    assert result["weight_updates"] == 0
    assert np.allclose(
        _dense(result["weights"]), _dense(result["initial_weights"])
    )
    assert result["spike_neurons"].size > 0


def test_positive_reward_drives_updates_and_grows_weights():
    signal = _positive_signal(0.02)
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    assert signal["dopamine_deltas"][500] == pytest.approx(0.02, abs=1e-12)
    assert result["weight_updates"] > 0
    assert np.any(_dense(result["weight_delta"]) != 0.0)
    assert np.all(np.isfinite(_dense(result["weights"])))


def test_positive_delta_matches_explicit_release_times():
    signal = _positive_signal(0.02)
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    explicit = simulate_lif_network_stdp(
        **SMALL, dopamine_times=[50.0], dopamine_amount=0.02
    )
    assert result["weight_updates"] == explicit["weight_updates"]
    assert np.allclose(
        _dense(result["weights"]), _dense(explicit["weights"]),
        rtol=1e-12, atol=1e-12,
    )


def test_negative_reward_drives_ltd():
    signal = _sl(
        [50.0], [0], [0], [-0.02], [None], [None],
        learning_rate=0.1, duration=150.0,
    )
    assert signal["dopamine_deltas"][500] == pytest.approx(-0.02, abs=1e-12)
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    assert result["weight_updates"] > 0
    assert np.any(_dense(result["weight_delta"]) < 0.0)


_CORE_COMMON = dict(
    n_exc=20, n_inh=5, i_bg=1.2, duration=120.0, dt=0.1, tau_m=20.0,
    tau_syn=5.0, v_rest=-65.0, v_reset=-70.0, v_th=-55.0, r_m=10.0,
    t_ref=2.0, a_plus=0.01, a_minus=0.0105, tau_plus=20.0, tau_minus=20.0,
    w_min=0.0, w_max=1.0, dopamine_baseline=0.0, dopamine_tau=200.0,
    eligibility_tau=1000.0,
)


def _base_weights():
    return _sample_network_weights(
        20, 5, 0.2, 0.1, 0.5, 3, sparse_weights=False
    )


def test_negative_delta_mirrors_positive():
    base = _base_weights()

    def _signal(reward):
        return _sl(
            [30.0], [0], [0], [reward], [None], [None],
            learning_rate=0.0, duration=120.0, dt=0.1,
        )["dopamine_deltas"]

    core_kwargs = dict(_CORE_COMMON)
    core_kwargs["w_min"] = -5.0
    core_kwargs["w_max"] = 5.0
    positive = _simulate_stdp_dynamics(
        base.copy(), **dict(core_kwargs, dopamine_deltas=_signal(0.02))
    )
    negative = _simulate_stdp_dynamics(
        base.copy(), **dict(core_kwargs, dopamine_deltas=_signal(-0.02))
    )
    assert positive["weight_updates"] == negative["weight_updates"]
    assert positive["weight_updates"] > 0
    assert np.sum(_dense(positive["weight_delta"])) + np.sum(
        _dense(negative["weight_delta"])
    ) == pytest.approx(0.0, abs=1e-12)
    assert np.array_equal(positive["spike_neurons"], negative["spike_neurons"])


def _core_signal(duration=120.0):
    return _sl(
        [30.0, 70.0], [0, 0], [0, 1], [0.02, 0.0], [None, None], [None, None],
        learning_rate=0.1, duration=duration, dt=0.1,
    )


def test_dense_csr_core_equivalent():
    base = _base_weights()
    signal = _core_signal()
    kwargs = dict(_CORE_COMMON, dopamine_deltas=signal["dopamine_deltas"])
    dense = _simulate_stdp_dynamics(base.copy(), **kwargs)
    csr = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **kwargs)
    assert dense["weight_updates"] > 0
    assert dense["weight_updates"] == csr["weight_updates"]
    assert np.allclose(
        _dense(dense["weights"]), _dense(csr["weights"]), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        _dense(dense["weight_delta"]), _dense(csr["weight_delta"]),
        rtol=1e-12, atol=1e-12,
    )
    assert np.array_equal(dense["spike_neurons"], csr["spike_neurons"])


def test_triplet_dense_csr_equivalent():
    base = _base_weights()
    signal = _core_signal()
    kwargs = dict(
        _CORE_COMMON, dopamine_deltas=signal["dopamine_deltas"],
        a3_plus=0.0062, a3_minus=0.00023,
    )
    dense = _simulate_stdp_dynamics(base.copy(), **kwargs)
    csr = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **kwargs)
    assert dense["weight_updates"] > 0
    assert np.allclose(
        _dense(dense["weights"]), _dense(csr["weights"]), rtol=1e-12, atol=1e-12
    )


def test_wrapper_matches_core():
    base = _base_weights()
    signal = _core_signal()
    core = _simulate_stdp_dynamics(
        base.copy(), **_CORE_COMMON, dopamine_deltas=signal["dopamine_deltas"]
    )
    wrapper = simulate_lif_network_stdp(
        n_exc=20, n_inh=5, p_connect=0.2, duration=120.0, dt=0.1, seed=3,
        dopamine_deltas=signal["dopamine_deltas"],
    )
    assert np.allclose(
        _dense(core["weights"]), _dense(wrapper["weights"]),
        rtol=1e-12, atol=1e-12,
    )


def test_csr_structure_preserved():
    base = _base_weights()
    signal = _core_signal()
    csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **_CORE_COMMON,
        dopamine_deltas=signal["dopamine_deltas"],
    )
    assert sparse.isspmatrix_csr(csr["weights"])
    assert csr["weights"].nnz == csr["initial_weights"].nnz
    assert np.array_equal(csr["weights"].indptr, csr["initial_weights"].indptr)
    assert np.array_equal(csr["weights"].indices, csr["initial_weights"].indices)


def test_sparse_wrapper_accepts_deltas():
    signal = _positive_signal(0.02)
    result = simulate_lif_network_stdp_sparse(
        n_exc=20, n_inh=5, p_connect=0.2, duration=150.0, dt=0.1, seed=0,
        dopamine_deltas=signal["dopamine_deltas"],
    )
    assert sparse.isspmatrix_csr(result["weights"])
    assert result["weight_updates"] > 0
    assert np.all(np.isfinite(_dense(result["weights"])))


def test_all_metrics_finite():
    signal = _core_signal(150.0)
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    for key in ("weights", "weight_delta", "v_final", "rates", "counts"):
        assert np.all(np.isfinite(_dense(result[key]))), key
    assert np.isfinite(result["weight_updates"])


def test_conductance_stdp_accepts_sarsa_lambda_deltas():
    signal = _positive_signal(0.02)
    result = simulate_lif_network_conductance_stdp(
        n_exc=20, n_inh=5, p_connect=0.2, duration=150.0, dt=0.1, seed=0,
        dopamine_deltas=signal["dopamine_deltas"],
    )
    assert result["weight_updates"] > 0
    assert np.all(np.isfinite(_dense(result["weights"])))
    gated = simulate_lif_network_conductance_stdp(
        n_exc=20, n_inh=5, p_connect=0.2, duration=150.0, dt=0.1, seed=0,
        dopamine_deltas=_zero_signal()["dopamine_deltas"][:1500],
    )
    assert gated["weight_updates"] == 0
