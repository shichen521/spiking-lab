"""Tests for the tabular expected SARSA RPE.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 6.6 "Expected Sarsa" (eq. 6.9):

    Q(S_t, A_t) <- Q(S_t, A_t) + alpha * [
        R_{t+1} + gamma * sum_a pi(a|S_{t+1}) * Q(S_{t+1}, a)
        - Q(S_t, A_t)]

The bootstrap target is the expected next-state action value under the
behaviour policy ``pi`` (supplied as a state x action probability table,
uniform by default) instead of the sampled next action of SARSA. A one-hot
policy on the next action reproduces ``sarsa_rpe`` and a greedy policy
reproduces ``q_learning_rpe``. The function under test maps each event's TD
error into the same step-level dopamine increment path as ``td0_rpe``.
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
from spiking_lab.reward import (
    expected_sarsa_rpe,
    q_learning_rpe,
    sarsa_rpe,
)

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)

EXPECTED_KEYS = {
    "event_times",
    "event_steps",
    "states",
    "actions",
    "next_states",
    "rewards",
    "deltas",
    "td_targets",
    "expected_next_values",
    "q_values_before",
    "q_values_after",
    "q_table",
    "policy_table",
    "dopamine_deltas",
    "n_states",
    "n_actions",
    "duration",
    "dt",
    "gamma",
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


def _esarsa(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states=2,
    n_actions=2,
    duration=300.0,
    dt=0.1,
    **kwargs,
):
    return expected_sarsa_rpe(
        event_times,
        states,
        actions,
        rewards,
        next_states,
        n_states,
        n_actions,
        duration,
        dt,
        **kwargs,
    )


def _dense(value):
    return value.toarray() if sparse.issparse(value) else value


# ---------------------------------------------------------------------------
# Hand-derived value update
# ---------------------------------------------------------------------------


def test_single_terminal_event_hand_derivation():
    res = _esarsa([50.0], [0], [1], [1.0], [None])
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["expected_next_values"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.1], [0.0, 0.0]])
    assert res["states"] == [0]
    assert res["actions"] == [1]
    assert res["next_states"] == [None]


def test_single_nonterminal_uniform_hand_derivation():
    res = _esarsa(
        [50.0], [0], [0], [0.0], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.1]],
    )
    # expected next value = 0.5*0.5 + 0.5*0.1 = 0.3, target = 0.9*0.3 = 0.27
    assert res["expected_next_values"] == pytest.approx([0.3], abs=1e-12)
    assert res["td_targets"] == pytest.approx([0.27], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.27], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.027], abs=1e-12)
    _close(res["q_table"], [[0.027, 0.0], [0.5, 0.1]])


def test_default_policy_is_uniform():
    res = _esarsa([0.0], [0], [0], [1.0], [None], n_actions=3)
    _close(res["policy_table"], [[1 / 3, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3]])


def test_explicit_uniform_policy_matches_default():
    policy = [[0.5, 0.5], [0.5, 0.5]]
    args = ([50.0, 120.0], [0, 1], [0, 1], [0.1, 0.4], [1, None])
    default = _esarsa(*args)
    explicit = _esarsa(*args, policy=policy)
    assert default["deltas"] == explicit["deltas"]
    assert default["q_table"] == explicit["q_table"]
    assert default["expected_next_values"] == explicit["expected_next_values"]


def test_custom_policy_weights_hand_derivation():
    policy = [[0.25, 0.75], [0.25, 0.75]]
    res = _esarsa(
        [50.0], [0], [0], [0.0], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.1]],
        policy=policy,
    )
    # expected next value = 0.25*0.5 + 0.75*0.1 = 0.2, target = 0.18
    assert res["expected_next_values"] == pytest.approx([0.2], abs=1e-12)
    assert res["td_targets"] == pytest.approx([0.18], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.18], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.018], abs=1e-12)


def test_policy_echoed_as_floats():
    policy = [[0.2, 0.8], [0.6, 0.4]]
    res = _esarsa([0.0], [0], [0], [0.0], [None], policy=policy)
    _close(res["policy_table"], policy)
    assert all(
        type(value) is float
        for row in res["policy_table"]
        for value in row
    )


def test_terminal_ignores_policy_next_row():
    policy = [[1.0, 0.0], [0.0, 1.0]]
    res = _esarsa(
        [50.0], [0], [1], [1.0], [None],
        q_initial=[[0.0, 0.0], [5.0, 7.0]], policy=policy,
    )
    assert res["expected_next_values"] == pytest.approx([0.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)


def test_next_state_row_full_action_vector_enters_expectation():
    res = _esarsa(
        [50.0], [0], [0], [0.0], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.3]],
    )
    # uniform over [0.5, 0.3] = 0.4, target = 0.36
    assert res["expected_next_values"] == pytest.approx([0.4], abs=1e-12)
    assert res["td_targets"] == pytest.approx([0.36], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.36], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.036], abs=1e-12)


def test_self_loop_uses_pre_update_row():
    res = _esarsa(
        [10.0, 20.0], [0, 0], [0, 1], [0.0, 0.0], [0, None],
        q_initial=[[0.4, 0.2], [0.0, 0.0]],
    )
    # event 1 expects 0.5*(0.4+0.2)=0.3 BEFORE its own update of Q[0,0]
    assert res["expected_next_values"][0] == pytest.approx(0.3, abs=1e-12)
    assert res["deltas"][0] == pytest.approx(0.27 - 0.4, abs=1e-12)
    assert res["q_values_after"][0] == pytest.approx(0.387, abs=1e-12)
    # event 2 terminal, Q[0,1] unchanged until now
    assert res["deltas"][1] == pytest.approx(-0.2, abs=1e-12)
    assert res["q_values_after"][1] == pytest.approx(0.18, abs=1e-12)
    _close(res["q_table"], [[0.387, 0.18], [0.0, 0.0]])


def test_negative_delta_updates_downward():
    res = _esarsa(
        [50.0], [0], [1], [0.0], [None],
        q_initial=[[0.0, 1.0], [0.0, 0.0]],
    )
    assert res["deltas"] == pytest.approx([-1.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.9], abs=1e-12)
    assert res["q_table"][0][1] == pytest.approx(0.9, abs=1e-12)
    assert res["q_table"][0][0] == pytest.approx(0.0, abs=1e-12)


def test_zero_reward_terminal_delta_zero_with_zero_initial():
    res = _esarsa([50.0], [0], [0], [0.0], [None])
    assert res["deltas"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_table"] == [[0.0, 0.0], [0.0, 0.0]]


def test_gamma_zero_ignores_bootstrap():
    res = _esarsa(
        [50.0], [0], [0], [1.0], [1], gamma=0.0,
        q_initial=[[0.0, 0.0], [0.5, 0.3]],
    )
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)
    # expected_next_values is still reported as the policy expectation
    assert res["expected_next_values"] == pytest.approx([0.4], abs=1e-12)


def test_gamma_one_full_bootstrap():
    res = _esarsa(
        [50.0], [0], [0], [0.0], [1], gamma=1.0,
        q_initial=[[0.0, 0.0], [0.5, 0.3]],
    )
    assert res["td_targets"] == pytest.approx([0.4], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.4], abs=1e-12)


def test_learning_rate_zero_keeps_table_unchanged():
    res = _esarsa(
        [10.0, 20.0], [0, 0], [0, 1], [1.0, 0.5], [1, None],
        learning_rate=0.0, q_initial=[[0.0, 0.0], [0.5, 0.3]],
    )
    assert res["deltas"][0] == pytest.approx(1.36, abs=1e-12)
    assert res["deltas"][1] == pytest.approx(0.5, abs=1e-12)
    _close(res["q_table"], [[0.0, 0.0], [0.5, 0.3]])


def test_learning_rate_one_replaces_value_with_target():
    res = _esarsa(
        [10.0], [0], [0], [1.0], [1],
        learning_rate=1.0, q_initial=[[0.0, 0.0], [0.5, 0.3]],
    )
    assert res["q_values_after"] == pytest.approx([1.36], abs=1e-12)


def test_explicit_reference_loop_matches_a_sequence():
    event_times = [10.0, 60.0, 130.0, 190.0]
    states = [0, 1, 2, 1]
    actions = [1, 0, 1, 1]
    rewards = [0.0, 0.5, 0.0, 2.0]
    next_states = [1, 2, 1, None]
    n_states, n_actions = 3, 2
    gamma, lr = 0.8, 0.3
    policy = [[0.4, 0.6], [0.9, 0.1], [0.2, 0.8]]
    q_initial = [[0.1, -0.2], [0.3, 0.0], [0.05, 0.7]]

    # independent reference implementation
    q = np.array(q_initial, dtype=float)
    pi = np.array(policy, dtype=float)
    ref_deltas = []
    ref_targets = []
    ref_expected = []
    for s, a, r, s_next in zip(states, actions, rewards, next_states):
        expected = 0.0
        target = r
        if s_next is not None:
            expected = float(np.dot(pi[s_next], q[s_next]))
            target = r + gamma * expected
        delta = target - q[s, a]
        q[s, a] += lr * delta
        ref_deltas.append(delta)
        ref_targets.append(target)
        ref_expected.append(expected)

    res = _esarsa(
        event_times, states, actions, rewards, next_states,
        n_states=n_states, n_actions=n_actions, duration=300.0, dt=0.1,
        gamma=gamma, learning_rate=lr, q_initial=q_initial, policy=policy,
    )
    _close(res["deltas"], ref_deltas)
    _close(res["td_targets"], ref_targets)
    _close(res["expected_next_values"], ref_expected)
    _close(res["q_table"], q)
    expected_dopamine = np.zeros(3000)
    for t, d in zip(event_times, ref_deltas):
        expected_dopamine[int(np.rint(t / 0.1))] += d
    _close(res["dopamine_deltas"], expected_dopamine)


def test_events_processed_in_given_list_order_not_time_order():
    res = _esarsa(
        [200.0, 50.0], [0, 0], [0, 1], [1.0, 0.0], [None, None],
    )
    assert res["deltas"] == pytest.approx([1.0, 0.0], abs=1e-12)
    assert res["event_steps"] == [2000, 500]
    assert res["q_table"][0][0] == pytest.approx(0.1, abs=1e-12)
    assert res["q_table"][0][1] == pytest.approx(0.0, abs=1e-12)


def test_nearest_step_rounding():
    res = _esarsa(
        [50.04, 50.06, 100.0], [0, 0, 0], [0, 0, 0],
        [0.0, 0.0, 0.0], [None, None, None],
    )
    # np.rint(500.4)=500, np.rint(500.6)=501
    assert res["event_steps"] == [500, 501, 1000]


def test_duplicate_times_sum_into_same_dopamine_step():
    res = _esarsa(
        [50.0, 50.0], [0, 0], [0, 0], [1.0, 0.5], [None, None],
    )
    assert res["deltas"][0] == pytest.approx(1.0, abs=1e-12)
    # second delta: 0.5 - Q[0,0]=0.1
    assert res["deltas"][1] == pytest.approx(0.4, abs=1e-12)
    assert res["dopamine_deltas"][500] == pytest.approx(1.4, abs=1e-12)
    assert np.count_nonzero(res["dopamine_deltas"]) == 1


def test_time_at_last_step_clipped():
    res = _esarsa(
        [299.99], [0], [0], [1.0], [None], duration=300.0, dt=0.1,
    )
    assert res["event_steps"] == [2999]
    assert res["dopamine_deltas"][2999] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Special cases of the policy table
# ---------------------------------------------------------------------------


def test_one_hot_policy_matches_sarsa():
    kwargs = dict(
        n_states=2, n_actions=2, duration=300.0, dt=0.1,
        gamma=0.9, learning_rate=0.3,
        q_initial=[[0.0, 0.0], [0.3, 0.5]],
    )
    events = dict(
        event_times=[50.0, 120.0],
        states=[0, 1],
        actions=[0, 1],
        rewards=[0.0, 1.0],
        next_states=[1, None],
    )
    # policy when at state 1: always action 1 (the next taken action)
    policy = [[0.5, 0.5], [0.0, 1.0]]
    expected = expected_sarsa_rpe(
        events["event_times"], events["states"], events["actions"],
        events["rewards"], events["next_states"], policy=policy, **kwargs,
    )
    sarsa = sarsa_rpe(
        events["event_times"], events["states"], events["actions"],
        events["rewards"], events["next_states"], [1, None], **kwargs,
    )
    assert expected["deltas"] == pytest.approx(sarsa["deltas"], abs=1e-12)
    assert expected["td_targets"] == pytest.approx(
        sarsa["td_targets"], abs=1e-12
    )
    _close(expected["q_table"], sarsa["q_table"])
    _close(expected["dopamine_deltas"], sarsa["dopamine_deltas"])


def test_one_hot_policy_picks_different_action_value():
    policy = [[0.0, 1.0], [1.0, 0.0]]
    res = _esarsa(
        [50.0], [0], [0], [0.0], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.1]], policy=policy,
    )
    # at state 1, policy picks action 0 -> expected = 0.5
    assert res["expected_next_values"] == pytest.approx([0.5], abs=1e-12)
    assert res["td_targets"] == pytest.approx([0.45], abs=1e-12)


def test_greedy_policy_matches_q_learning():
    kwargs = dict(
        n_states=2, n_actions=2, duration=300.0, dt=0.1,
        gamma=0.9, learning_rate=0.3,
        q_initial=[[0.0, 0.0], [0.5, 0.3]],
    )
    args = ([50.0, 120.0], [0, 0], [0, 1], [0.0, 1.0], [1, None])
    # greedy policy in state 1 is action 0 (0.5 > 0.3); state 1 is never
    # updated in this trajectory so the greedy policy stays fixed
    policy = [[1.0, 0.0], [1.0, 0.0]]
    expected = expected_sarsa_rpe(*args, policy=policy, **kwargs)
    qlearning = q_learning_rpe(*args, **kwargs)
    assert expected["deltas"] == pytest.approx(qlearning["deltas"], abs=1e-12)
    assert expected["td_targets"] == pytest.approx(
        qlearning["td_targets"], abs=1e-12
    )
    _close(expected["q_table"], qlearning["q_table"])
    _close(expected["dopamine_deltas"], qlearning["dopamine_deltas"])


def test_uniform_policy_is_mean_of_next_row():
    q_row = [0.4, 0.2, 0.9]
    res = _esarsa(
        [50.0], [0], [0], [0.0], [1], n_actions=3,
        n_states=2, q_initial=[0.0, 0.0, 0.0, *q_row],
    )
    assert res["expected_next_values"] == pytest.approx(
        [float(np.mean(q_row))], abs=1e-12
    )


def test_expected_next_value_bounded_by_row_extremes():
    policy = [[0.3, 0.7], [0.1, 0.9]]
    res = _esarsa(
        [50.0], [0], [1], [0.0], [1],
        q_initial=[[0.0, 0.0], [0.2, 0.9]], policy=policy,
    )
    expected = res["expected_next_values"][0]
    assert 0.2 <= expected <= 0.9
    assert expected == pytest.approx(0.1 * 0.2 + 0.9 * 0.9, abs=1e-12)


def test_policy_table_not_mutated():
    policy = np.array([[0.25, 0.75], [0.5, 0.5]])
    snapshot = policy.copy()
    res = _esarsa([50.0], [0], [0], [0.0], [1], policy=policy)
    assert np.array_equal(policy, snapshot)
    res["policy_table"][0][0] = 99.0
    assert policy[0][0] == pytest.approx(0.25, abs=1e-12)


# ---------------------------------------------------------------------------
# Convergence and learning dynamics
# ---------------------------------------------------------------------------


def test_chain_converges_to_discounted_returns():
    gamma = 0.9
    q_table = [[0.0], [0.0], [0.0], [0.0]]
    for sweep in range(300):
        res = _esarsa(
            [10.0, 20.0, 30.0, 40.0], [0, 1, 2, 3], [0, 0, 0, 0],
            [0.0, 0.0, 0.0, 1.0], [1, 2, 3, None],
            n_states=4, n_actions=1, duration=300.0, dt=0.1,
            gamma=gamma, learning_rate=0.5, q_initial=q_table,
        )
        q_table = res["q_table"]
    expected = [gamma ** 3, gamma ** 2, gamma, 1.0]
    for row, value in zip(q_table, expected):
        assert row[0] == pytest.approx(value, abs=1e-3)


def test_chain_deltas_backward_pass_hand_derivation():
    res = _esarsa(
        [10.0, 20.0, 30.0, 40.0], [3, 2, 1, 0], [0, 0, 0, 0],
        [1.0, 0.0, 0.0, 0.0], [None, 3, 2, 1],
        n_states=4, n_actions=1, learning_rate=0.5, gamma=0.5,
    )
    # state3: delta=1, Q=0.5; state2: target 0.25, delta 0.25, Q=0.125;
    # state1: target 0.0625, delta 0.0625, Q=0.03125;
    # state0: target 0.015625, delta 0.015625
    assert res["deltas"] == pytest.approx(
        [1.0, 0.25, 0.0625, 0.015625], abs=1e-12
    )
    _close([row[0] for row in res["q_table"]], [0.0078125, 0.03125, 0.125, 0.5])


def test_chain_deltas_forward_pass_hand_derivation():
    res = _esarsa(
        [10.0, 20.0, 30.0, 40.0], [0, 1, 2, 3], [0, 0, 0, 0],
        [0.0, 0.0, 0.0, 1.0], [1, 2, 3, None],
        n_states=4, n_actions=1, learning_rate=0.5, gamma=0.9,
    )
    # forward pass: unseen next states are 0 -> only state3 gets delta 1
    assert res["deltas"] == pytest.approx([0.0, 0.0, 0.0, 1.0], abs=1e-12)
    _close([row[0] for row in res["q_table"]], [0.0, 0.0, 0.0, 0.5])


def test_gamma_sweep_scales_bootstrap_linearly():
    target_values = []
    for gamma in (0.0, 0.25, 0.5, 0.9, 1.0):
        res = _esarsa(
            [50.0], [0], [0], [0.1], [1], gamma=gamma,
            q_initial=[[0.0, 0.0], [0.5, 0.3]],
        )
        target_values.append(res["td_targets"][0])
    assert target_values == pytest.approx(
        [0.1 + g * 0.4 for g in (0.0, 0.25, 0.5, 0.9, 1.0)], abs=1e-12
    )


def test_reward_scaling_shifts_deltas_linearly():
    base = _esarsa(
        [50.0], [0], [0], [0.0], [1], q_initial=[[0.0, 0.0], [0.5, 0.3]],
    )
    shifted = _esarsa(
        [50.0], [0], [0], [2.0], [1], q_initial=[[0.0, 0.0], [0.5, 0.3]],
    )
    assert shifted["deltas"][0] - base["deltas"][0] == pytest.approx(
        2.0, abs=1e-12
    )
    assert shifted["expected_next_values"] == base["expected_next_values"]


def test_expected_next_values_list_independent_of_reward():
    res_a = _esarsa(
        [50.0], [0], [0], [0.0], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.3]],
    )
    res_b = _esarsa(
        [50.0], [0], [0], [3.0], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.3]],
    )
    assert res_a["expected_next_values"] == res_b["expected_next_values"]


def test_policy_affects_next_state_expectation_not_current_row():
    res = _esarsa(
        [50.0], [0], [1], [0.0], [1],
        q_initial=[[0.9, 0.9], [0.5, 0.3]],
    )
    # Q(s,a) before = 0.9; uniform next expectation = 0.4
    assert res["q_values_before"] == pytest.approx([0.9], abs=1e-12)
    assert res["expected_next_values"] == pytest.approx([0.4], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.36 - 0.9], abs=1e-12)


# ---------------------------------------------------------------------------
# Continuation, q_initial, types and determinism
# ---------------------------------------------------------------------------


def test_continuation_with_q_table_matches_single_call():
    args = ([50.0, 120.0], [0, 1], [0, 1], [0.1, 0.4], [1, None])
    single = _esarsa(*args, learning_rate=0.3)
    first = _esarsa(
        [50.0], [0], [0], [0.1], [1], learning_rate=0.3,
    )
    second = _esarsa(
        [120.0], [1], [1], [0.4], [None], learning_rate=0.3,
        q_initial=first["q_table"],
    )
    assert single["deltas"] == pytest.approx(
        first["deltas"] + second["deltas"], abs=1e-12
    )
    _close(single["q_table"], second["q_table"])


def test_q_initial_flat_sequence_row_major():
    flat = _esarsa(
        [50.0], [0], [0], [0.0], [1],
        q_initial=[0.0, 0.0, 0.5, 0.1],
    )
    nested = _esarsa(
        [50.0], [0], [0], [0.0], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.1]],
    )
    assert flat["expected_next_values"] == nested["expected_next_values"]
    assert flat["q_initial"] == [0.0, 0.0, 0.5, 0.1]


def test_q_initial_scalar_and_echo():
    res = _esarsa(
        [50.0], [0], [0], [0.0], [1], q_initial=0.2,
    )
    assert res["q_initial"] == 0.2
    assert res["deltas"] == pytest.approx([-0.02], abs=1e-12)
    _close(res["q_table"], [[0.198, 0.2], [0.2, 0.2]])


def test_q_initial_not_mutated():
    q_initial = np.array([[0.0, 0.0], [0.5, 0.1]])
    snapshot = q_initial.copy()
    res = _esarsa([50.0], [0], [0], [0.0], [1], q_initial=q_initial)
    assert np.array_equal(q_initial, snapshot)
    res["q_initial"][1][0] = 99.0
    assert q_initial[1][0] == pytest.approx(0.5, abs=1e-12)


def test_result_keys_exact():
    res = _esarsa([0.0], [0], [0], [1.0], [None])
    assert set(res) == EXPECTED_KEYS


def test_deterministic_repeated_calls():
    args = ([10.0, 60.0, 130.0], [0, 1, 1], [0, 1, 0], [0.0, 0.5, 1.0],
            [1, 1, None])
    a = _esarsa(*args, policy=[[0.3, 0.7], [0.6, 0.4]])
    b = _esarsa(*args, policy=[[0.3, 0.7], [0.6, 0.4]])
    assert a["deltas"] == b["deltas"]
    assert a["q_table"] == b["q_table"]
    assert np.array_equal(a["dopamine_deltas"], b["dopamine_deltas"])


def test_output_types():
    res = _esarsa([50.0], [0], [0], [1.0], [None])
    assert isinstance(res["deltas"], list)
    assert isinstance(res["event_times"], list)
    assert isinstance(res["n_states"], int)
    assert isinstance(res["policy_table"], list)
    assert isinstance(res["policy_table"][0], list)
    assert res["duration"] == 300.0
    assert res["dt"] == 0.1
    assert res["gamma"] == 0.9
    assert res["learning_rate"] == 0.1


def test_numpy_and_tuple_inputs_accepted():
    res = _esarsa(
        np.array([50.0, 120.0]), np.array([0, 1]), (0, 1),
        np.array([1.0, 0.5]), [1, None], n_states=np.int64(2),
        n_actions=np.int64(2), policy=np.array([[0.4, 0.6], [0.5, 0.5]]),
    )
    assert res["states"] == [0, 1]
    assert res["actions"] == [0, 1]
    assert res["next_states"] == [1, None]

def test_integer_valued_floats_accepted():
    res = _esarsa(
        [np.float64(0.0)], [np.float64(1.0)], [np.float64(0.0)], [1.0],
        [np.int64(1)],
    )
    assert res["states"] == [1]
    assert res["actions"] == [0]


def test_empty_events_returns_unchanged_table():
    res = _esarsa(
        [], [], [], [], [], q_initial=[[0.4, 0.2], [0.5, 0.1]],
        policy=[[0.25, 0.75], [0.5, 0.5]],
    )
    assert res["deltas"] == []
    assert res["expected_next_values"] == []
    _close(res["q_table"], [[0.4, 0.2], [0.5, 0.1]])
    assert np.count_nonzero(res["dopamine_deltas"]) == 0
    assert res["policy_table"] == [[0.25, 0.75], [0.5, 0.5]]


def test_returns_different_policy_row_with_nonuniform_policy():
    policy = [[0.2, 0.8], [0.9, 0.1]]
    res = _esarsa(
        [50.0], [0], [0], [0.0], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.3]], policy=policy,
    )
    # 0.9*0.5 + 0.1*0.3 = 0.48
    assert res["expected_next_values"] == pytest.approx([0.48], abs=1e-12)
    assert res["td_targets"] == pytest.approx([0.432], abs=1e-12)


def test_joint_state_action_indexing():
    # state 1 action 0 initial 0.4, terminal reward -0.5 -> delta -0.9
    res = _esarsa(
        [50.0], [1], [0], [-0.5], [None],
        q_initial=[[0.0, 0.0], [0.4, 0.7]],
    )
    assert res["deltas"] == pytest.approx([-0.9], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.31], abs=1e-12)
    assert res["q_table"][1][1] == pytest.approx(0.7, abs=1e-12)


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_n_actions", [0, -1, True, 1.5, "2", None])
def test_invalid_n_actions(bad_n_actions):
    with pytest.raises(ValueError, match="n_actions must be an integer >= 1"):
        _esarsa(
            [0.0], [0], [0], [1.0], [None], n_actions=bad_n_actions
        )


@pytest.mark.parametrize(
    "bad_rate", [-0.1, 1.1, float("nan"), float("inf"), True, "0.1", None]
)
def test_invalid_learning_rate(bad_rate):
    with pytest.raises(
        ValueError, match="learning_rate must be finite and lie in \\[0, 1\\]"
    ):
        _esarsa([0.0], [0], [0], [1.0], [None], learning_rate=bad_rate)


@pytest.mark.parametrize(
    "bad_gamma", [-0.1, 1.1, float("nan"), float("inf"), True, "0.9", None]
)
def test_invalid_gamma(bad_gamma):
    with pytest.raises(
        ValueError, match="gamma must be finite and lie in \\[0, 1\\]"
    ):
        _esarsa([0.0], [0], [0], [1.0], [None], gamma=bad_gamma)


@pytest.mark.parametrize(
    "duration,dt", [(0.0, 0.1), (-1.0, 0.1), (1.0, 0.0), (1.0, -0.1)]
)
def test_invalid_duration_or_dt(duration, dt):
    with pytest.raises(ValueError):
        _esarsa([0.0], [0], [0], [1.0], [None], duration=duration, dt=dt)


@pytest.mark.parametrize("n_states", [0, -1, True, 1.5, "2", None])
def test_invalid_n_states(n_states):
    with pytest.raises(ValueError, match="n_states must be an integer >= 1"):
        _esarsa([0.0], [0], [0], [1.0], [None], n_states=n_states)


@pytest.mark.parametrize(
    "bad_time", [-0.1, 300.0, float("nan"), None]
)
def test_invalid_event_times(bad_time):
    with pytest.raises(ValueError):
        _esarsa([bad_time], [0], [0], [1.0], [None])


@pytest.mark.parametrize(
    "bad_rewards", [[float("nan")], [float("inf")], 1.0]
)
def test_invalid_rewards(bad_rewards):
    with pytest.raises(ValueError):
        _esarsa([0.0], [0], [0], bad_rewards, [None])


def test_reward_length_mismatch_raises():
    with pytest.raises(ValueError):
        _esarsa([0.0, 50.0], [0], [0], [1.0], [None])


@pytest.mark.parametrize(
    "states,next_states",
    [
        ([2], [None]),
        ([True], [None]),
        ([0.5], [None]),
        ([0], [2]),
        ([0], [0.5]),
        ([0], [None, None]),
        ([0], 0),
    ],
)
def test_invalid_states_or_next_states(states, next_states):
    with pytest.raises(ValueError):
        _esarsa([0.0], states, [0], [1.0], next_states)


@pytest.mark.parametrize(
    "bad_actions", [[2], [-1], [0.5], [True], ["0"], [None]]
)
def test_invalid_actions(bad_actions):
    with pytest.raises(ValueError):
        _esarsa([0.0], [0], bad_actions, [1.0], [None])


def test_action_length_mismatch_raises():
    with pytest.raises(ValueError):
        _esarsa([0.0, 50.0], [0, 0], [0], [1.0, 0.0], [None, None])


def test_actions_not_sequence_raises():
    with pytest.raises(ValueError):
        _esarsa([0.0], [0], 0, [1.0], [None])


@pytest.mark.parametrize(
    "policy",
    [
        [[0.5, 0.5]],
        [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        [0.5, 0.5],
        0.5,
        [[0.5, 0.25, 0.25], [0.5, 0.5]],
    ],
)
def test_policy_wrong_shape_raises(policy):
    with pytest.raises(ValueError):
        _esarsa([0.0], [0], [0], [1.0], [None], policy=policy)


@pytest.mark.parametrize(
    "policy",
    [
        [[-0.1, 1.1], [0.5, 0.5]],
        [[0.5, 0.5], [0.6, 0.6]],
        [[0.5, 0.4], [0.5, 0.5]],
        [[float("nan"), 0.5], [0.5, 0.5]],
        [[float("inf"), 0.5], [0.5, 0.5]],
        [[True, False], [False, True]],
        [["a", "b"], ["c", "d"]],
    ],
)
def test_invalid_policy_table_raises(policy):
    with pytest.raises(ValueError):
        _esarsa([0.0], [0], [0], [1.0], [None], policy=policy)


def test_policy_row_sum_tolerance_accepts_decimal_rounding():
    policy = [[0.1, 0.2, 0.7], [0.333, 0.333, 0.334], [0.5, 0.25, 0.25]]
    res = _esarsa(
        [0.0], [0], [0], [1.0], [None], n_states=3, n_actions=3,
        policy=policy,
    )
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)


def test_policy_wrong_rows_sum_message():
    with pytest.raises(ValueError, match="policy rows must sum to 1"):
        _esarsa([0.0], [0], [0], [1.0], [None], policy=[[0.5, 0.4], [0.5, 0.5]])


def test_policy_negative_message():
    with pytest.raises(ValueError, match="non-negative"):
        _esarsa([0.0], [0], [0], [1.0], [None], policy=[[-0.1, 1.1], [0.5, 0.5]])


def test_policy_nonfinite_message():
    with pytest.raises(ValueError, match="finite"):
        _esarsa(
            [0.0], [0], [0], [1.0], [None],
            policy=[[float("nan"), 0.5], [0.5, 0.5]],
        )


def test_policy_shape_message():
    with pytest.raises(ValueError, match="policy must have shape"):
        _esarsa([0.0], [0], [0], [1.0], [None], policy=[[0.5, 0.5]])


def test_invalid_q_initial_raises():
    with pytest.raises(ValueError):
        _esarsa([0.0], [0], [0], [1.0], [None], q_initial=[1.0, 2.0])
    with pytest.raises(ValueError):
        _esarsa(
            [0.0], [0], [0], [1.0], [None],
            q_initial=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        )
    with pytest.raises(ValueError):
        _esarsa([0.0], [0], [0], [1.0], [None], q_initial=float("nan"))
    with pytest.raises(ValueError):
        _esarsa([0.0], [0], [0], [1.0], [None], q_initial="x")


# ---------------------------------------------------------------------------
# Dopamine deltas driving the spiking STDP simulator
# ---------------------------------------------------------------------------


def _zero_signal():
    return _esarsa(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None],
        learning_rate=0.5, duration=150.0,
    )


def _positive_signal(reward=0.02):
    return _esarsa(
        [50.0], [0], [0], [reward], [None],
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
        return _esarsa(
            [30.0], [0], [0], [reward], [None],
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
    return _esarsa(
        [30.0, 70.0], [0, 0], [0, 1], [0.02, 0.0], [None, None],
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


def test_conductance_stdp_accepts_expected_sarsa_deltas():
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
