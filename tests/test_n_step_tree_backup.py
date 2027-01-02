"""Tests for the tabular off-policy n-step Tree Backup critic.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 7.5 "n-step Tree Backup". For an off-policy n-step
action-value tree backup the return from event ``i`` spans up to ``n_step``
events and ends at the first terminal next state inside the window. The
deepest leaf value is the target-policy expectation of the leaf state's
action values (zero for a terminal state), and moving back up the tree each
intermediate next state ``x`` with taken next action ``a_next`` combines the
policy-weighted action values with the taken branch correction::

    G <- r_j + gamma * (sum_a' pi(a'|x) * Q(x, a')
                        + pi(a_next|x) * (G - Q(x, a_next)))

``delta = G - Q(s, a)`` is then applied as
``Q(s, a) <- Q(s, a) + learning_rate * delta`` and accumulated per nearest
simulation step into ``dopamine_deltas``. ``n_step = 1`` reduces to Expected
SARSA, ``gamma = 0`` reduces every return to the event's own reward, and a
one-hot target policy on the trajectory actions reduces the critic to n-step
SARSA.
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
    expected_sarsa_lambda_rpe,
    expected_sarsa_rpe,
    n_step_sarsa_rpe,
    n_step_tree_backup_rpe,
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
    "n_step",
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


def _tree(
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
    return n_step_tree_backup_rpe(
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


def _reference(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_steps_count,
    n_states,
    n_actions,
    n_step,
    gamma,
    learning_rate,
    q_initial,
    policy,
):
    """Pure-Python reference implementation of the n-step Tree Backup core."""
    q = [[float(q_initial[s][a]) for a in range(n_actions)] for s in range(n_states)]
    pi = [[float(policy[s][a]) for a in range(n_actions)] for s in range(n_states)]
    n_events = len(states)
    deltas = []
    targets = []
    expected_next = []
    q_before = []
    q_after = []
    for i in range(n_events):
        s = states[i]
        a = actions[i]
        q_before.append(q[s][a])
        nxt = next_states[i]
        if nxt is None:
            expected_next.append(0.0)
        else:
            expected_next.append(sum(pi[nxt][b] * q[nxt][b] for b in range(n_actions)))
        last = i
        max_last = min(i + n_step - 1, n_events - 1)
        while last < max_last and next_states[last] is not None:
            last += 1
        leaf = next_states[last]
        if leaf is None:
            g = float(rewards[last])
        else:
            g = float(rewards[last]) + gamma * sum(
                pi[leaf][b] * q[leaf][b] for b in range(n_actions)
            )
        for k in range(last - 1, i - 1, -1):
            x = next_states[k]
            a_next = actions[k + 1]
            expected_x = sum(pi[x][b] * q[x][b] for b in range(n_actions))
            g = float(rewards[k]) + gamma * (
                expected_x + pi[x][a_next] * (g - q[x][a_next])
            )
        targets.append(g)
        delta = g - q[s][a]
        deltas.append(delta)
        q[s][a] += learning_rate * delta
        q_after.append(q[s][a])
    return deltas, targets, expected_next, q_before, q_after, q


# --- hand-derived core behaviour -------------------------------------------


def test_single_event_delta_and_update():
    res = _tree([0.0], [0], [0], [1.0], [None], n_states=1, n_actions=1)
    _close(res["deltas"], [1.0])
    _close(res["td_targets"], [1.0])
    _close(res["q_values_before"], [0.0])
    _close(res["q_values_after"], [0.1])
    _close(res["q_table"], [[0.1]])
    assert res["n_step"] == 3
    assert res["n_states"] == 1
    assert res["n_actions"] == 1
    assert res["gamma"] == pytest.approx(0.9)
    assert res["learning_rate"] == pytest.approx(0.1)


def test_returns_expected_keys_and_types():
    res = _tree([0.0, 10.0], [0, 1], [0, 1], [1.0, 0.0], [1, None])
    assert set(res.keys()) == EXPECTED_KEYS
    for key in ("deltas", "td_targets", "expected_next_values",
                "q_values_before", "q_values_after"):
        assert isinstance(res[key], list)
        assert all(isinstance(v, float) for v in res[key])
    assert isinstance(res["states"], list)
    assert isinstance(res["actions"], list)
    assert isinstance(res["next_states"], list)
    assert isinstance(res["q_table"], list)
    assert isinstance(res["policy_table"], list)
    assert isinstance(res["n_step"], int)
    assert isinstance(res["n_states"], int)
    assert isinstance(res["n_actions"], int)


def test_default_policy_is_uniform():
    res = _tree([0.0], [0], [0], [1.0], [None], n_states=2, n_actions=3)
    _close(res["policy_table"], [[1.0 / 3.0] * 3, [1.0 / 3.0] * 3])


def test_explicit_uniform_policy_matches_default():
    kwargs = dict(n_states=2, n_actions=2, gamma=0.9, learning_rate=0.1,
                  q_initial=0.5, n_step=2)
    default = _tree([10.0, 20.0], [0, 1], [0, 1], [1.0, 0.0], [1, None], **kwargs)
    explicit = _tree(
        [10.0, 20.0], [0, 1], [0, 1], [1.0, 0.0], [1, None],
        policy=[[0.5, 0.5], [0.5, 0.5]], **kwargs,
    )
    _close(default["deltas"], explicit["deltas"])
    _close(default["td_targets"], explicit["td_targets"])
    _close(default["q_table"], explicit["q_table"])
    _close(default["policy_table"], explicit["policy_table"])


def test_hand_derived_two_event_tree_weights():
    # 3 states, 2 actions, uniform policy, all Q = 1.0, rewards [1, 0, 0].
    # Q == 1 everywhere so the leaf expectation is 1 and the uniform tree
    # average at each internal node is 0.5 * G + 0.5 * 1.
    res = _tree(
        [10.0, 20.0, 30.0],
        [0, 1, 2],
        [0, 1, 0],
        [1.0, 0.0, 0.0],
        [1, 2, None],
        n_states=3,
        n_actions=2,
        n_step=2,
        gamma=0.9,
        learning_rate=0.0,
        q_initial=1.0,
    )
    _close(res["td_targets"][0], 1.0 + 0.9 * (0.5 * (0.0 + 0.9 * 1.0) + 0.5 * 1.0))
    _close(res["td_targets"][1], 0.0 + 0.9 * (1.0 + 0.5 * (0.0 - 1.0)))
    _close(res["deltas"][0], res["td_targets"][0] - 1.0)
    _close(res["deltas"][1], res["td_targets"][1] - 1.0)
    _close(res["td_targets"][2], 0.0)
    _close(res["deltas"][2], -1.0)
    _close(res["q_table"], [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])


def test_hand_derived_single_event_leaf_expected_value():
    # One event with non-terminal next state: G = r + gamma * E_pi[Q(s')].
    res = _tree(
        [0.0], [0], [0], [2.0], [1],
        n_states=2, n_actions=2, n_step=3, gamma=0.5,
        learning_rate=0.0, q_initial=4.0,
    )
    _close(res["td_targets"], [2.0 + 0.5 * 4.0])
    _close(res["expected_next_values"], [4.0])
    _close(res["deltas"], [4.0 - 4.0])


def test_hand_derived_single_event_nonuniform_leaf_expectation():
    # Non-uniform policy at the leaf state weights Q values unevenly.
    q_init = [[0.0, 0.0], [1.0, 3.0]]
    policy = [[0.5, 0.5], [0.25, 0.75]]
    res = _tree(
        [0.0], [0], [0], [2.0], [1],
        n_states=2, n_actions=2, n_step=2, gamma=0.5,
        learning_rate=0.0, q_initial=q_init, policy=policy,
    )
    expected_leaf = 0.25 * 1.0 + 0.75 * 3.0
    _close(res["td_targets"], [2.0 + 0.5 * expected_leaf])
    _close(res["expected_next_values"], [expected_leaf])


def test_hand_derived_policy_zero_branch():
    # Taken next action has zero policy probability: the tree average is the
    # pure policy expectation (the taken branch contributes nothing).
    policy = [[0.5, 0.5], [1.0, 0.0]]
    q_init = [[0.0, 0.0], [1.0, 3.0]]
    res = _tree(
        [10.0, 20.0],
        [0, 1],
        [0, 1],
        [0.0, 0.0],
        [1, None],
        n_states=2, n_actions=2, n_step=2, gamma=0.5,
        learning_rate=0.0, q_initial=q_init, policy=policy,
    )
    # Event 0: leaf at event 1 is terminal -> G = 0, internal node x=1 with
    # a_next = action of event 1 = 1, pi(1|1) = 0 -> weighted = E[Q(1,.)] = 1.
    _close(res["td_targets"][0], 0.0 + 0.5 * 1.0)
    _close(res["deltas"][0], 0.5)


def test_hand_derived_policy_full_weight_on_taken_branch():
    # pi(a_next|x) = 1 gives weight 1 to the taken branch (pure trajectory).
    policy = [[0.5, 0.5], [0.0, 1.0]]
    q_init = [[0.0, 0.0], [1.0, 3.0]]
    res = _tree(
        [10.0, 20.0],
        [0, 1],
        [0, 1],
        [1.0, 2.0],
        [1, None],
        n_states=2, n_actions=2, n_step=2, gamma=0.5,
        learning_rate=0.0, q_initial=q_init, policy=policy,
    )
    # Event 0: leaf terminal r=2 -> G = 2; internal x=1, a_next=1, pi=1 ->
    # weighted = E[Q]+1*(G-Q(1,1)) = G. G0 = r0 + gamma * 2 = 1 + 1 = 2.
    _close(res["td_targets"][0], 2.0)
    _close(res["deltas"][0], 2.0)


def test_hand_derived_three_event_tree():
    # Three events, n_step=3, Q == 2 everywhere, policy mixes; internal nodes
    # each average G and E[Q]; leaf E[Q] = 2.
    res = _tree(
        [10.0, 20.0, 30.0],
        [0, 1, 2],
        [0, 0, 1],
        [1.0, 0.0, 0.0],
        [1, 2, None],
        n_states=3,
        n_actions=2,
        n_step=3,
        gamma=0.5,
        learning_rate=0.0,
        q_initial=2.0,
    )
    g = 2.0
    # event 0: leaf terminal at event 2: r=0; k=1: x=2, a_next=action[2]=1,
    # pi=0.5 -> weighted = 2 + 0.5*(0-2) = 1; G = r1 + 0.5*1 = 0.5;
    # k=0: x=1, a_next=action[1]=0, pi=0.5 -> weighted = 2 + 0.5*(0.5-2) = 1.25;
    # G = 1.0 + 0.5*1.25 = 1.625.
    _close(res["td_targets"][0], 1.625)
    _close(res["deltas"][0], 1.625 - 2.0)
    _close(res["td_targets"][2], 0.0)
    _close(res["td_targets"][2] - 2.0, res["deltas"][2])


# --- reductions to established critics -------------------------------------


def test_n_step_one_matches_expected_sarsa():
    events = dict(
        event_times=[10.0, 20.0, 30.0],
        states=[0, 1, 0],
        actions=[0, 1, 0],
        rewards=[0.5, -0.2, 1.0],
        next_states=[1, 0, None],
    )
    common = dict(n_states=2, n_actions=2, gamma=0.9, learning_rate=0.1,
                  q_initial=[[0.2, 0.5], [0.1, 0.3]])
    tree = _tree(**events, n_step=1, **common)
    expected = expected_sarsa_rpe(
        **events, n_states=2, n_actions=2, duration=300.0, dt=0.1,
        gamma=0.9, learning_rate=0.1,
        q_initial=[[0.2, 0.5], [0.1, 0.3]],
    )
    _close(tree["deltas"], expected["deltas"])
    _close(tree["td_targets"], expected["td_targets"])
    _close(tree["expected_next_values"], expected["expected_next_values"])
    _close(tree["q_table"], expected["q_table"])


@pytest.mark.parametrize("lr", [0.0, 0.25, 0.5, 1.0])
def test_n_step_one_matches_expected_sarsa_various_lr(lr):
    events = dict(
        event_times=[10.0, 20.0, 30.0, 40.0],
        states=[0, 1, 0, 1],
        actions=[0, 1, 1, 0],
        rewards=[0.5, -0.2, 1.0, 0.3],
        next_states=[1, 0, 1, None],
    )
    policy = [[0.3, 0.7], [0.8, 0.2]]
    tree = _tree(**events, n_states=2, n_actions=2, n_step=1, gamma=0.8,
                 learning_rate=lr, q_initial=0.1, policy=policy)
    expected = expected_sarsa_rpe(
        **events, n_states=2, n_actions=2, duration=300.0, dt=0.1,
        gamma=0.8, learning_rate=lr, q_initial=0.1, policy=policy,
    )
    _close(tree["deltas"], expected["deltas"])
    _close(tree["q_table"], expected["q_table"])


def test_gamma_zero_matches_expected_sarsa_greedy():
    events = dict(
        event_times=[10.0, 20.0, 30.0],
        states=[0, 1, 0],
        actions=[0, 1, 0],
        rewards=[0.5, -0.2, 1.0],
        next_states=[1, 0, None],
    )
    tree = _tree(**events, n_states=2, n_actions=2, n_step=1, gamma=0.0,
                 learning_rate=0.1)
    greedy = expected_sarsa_rpe(
        **events, n_states=2, n_actions=2, duration=300.0, dt=0.1,
        gamma=0.0, learning_rate=0.1,
    )
    _close(tree["deltas"], greedy["deltas"])
    _close(tree["q_table"], greedy["q_table"])


@pytest.mark.parametrize("n_step", [1, 2, 3, 5])
def test_gamma_zero_reduces_to_immediate_reward(n_step):
    events = dict(
        event_times=[10.0, 20.0, 30.0],
        states=[0, 1, 0],
        actions=[0, 1, 0],
        rewards=[0.5, -0.2, 1.0],
        next_states=[1, 0, None],
    )
    tree = _tree(**events, n_states=2, n_actions=2, n_step=n_step, gamma=0.0,
                 learning_rate=0.1, q_initial=0.4)
    sd = dict(next_states=None, states=None, actions=None)
    expected = expected_sarsa_rpe(
        **events, n_states=2, n_actions=2, duration=300.0, dt=0.1,
        gamma=0.0, learning_rate=0.1, q_initial=0.4,
    )
    _close(tree["deltas"], expected["deltas"])
    _close(tree["td_targets"], [0.5, -0.2, 1.0])
    _close(tree["q_table"], expected["q_table"])


@pytest.mark.parametrize("n_step", [1, 2, 3, 5])
def test_one_hot_policy_matches_n_step_sarsa(n_step):
    events = dict(
        event_times=[10.0, 20.0, 30.0, 40.0, 50.0],
        states=[0, 1, 2, 3, 4],
        actions=[0, 1, 0, 1, 0],
        rewards=[1.0, 0.0, 0.5, 0.0, 0.2],
        next_states=[1, 2, 3, 4, None],
    )
    policy = np.zeros((5, 2))
    for i, (s, a) in enumerate(zip(events["states"], events["actions"])):
        policy[s, a] = 1.0
    tree = _tree(**events, n_states=5, n_actions=2, n_step=n_step,
                 gamma=0.9, learning_rate=0.1, q_initial=1.0,
                 policy=policy)
    sarsa = n_step_sarsa_rpe(
        **events, next_actions=[1, 0, 1, 0, None], n_states=5, n_actions=2,
        duration=300.0, dt=0.1, n_step=n_step, gamma=0.9, learning_rate=0.1,
        q_initial=1.0,
    )
    _close(tree["deltas"], sarsa["deltas"])
    _close(tree["td_targets"], sarsa["td_targets"])
    _close(tree["q_table"], sarsa["q_table"])


def test_greedy_policy_matches_q_learning():
    events = dict(
        event_times=[10.0, 20.0, 30.0],
        states=[0, 1, 0],
        actions=[0, 1, 0],
        rewards=[0.5, -0.2, 1.0],
        next_states=[1, 0, None],
    )
    policy = [[1.0, 0.0], [0.0, 1.0]]
    tree = _tree(**events, n_states=2, n_actions=2, n_step=1, gamma=0.9,
                 learning_rate=0.1, policy=policy)
    q = expected_sarsa_rpe(
        **events, n_states=2, n_actions=2, duration=300.0, dt=0.1,
        gamma=0.9, learning_rate=0.1, policy=policy,
    )
    _close(tree["deltas"], q["deltas"])
    _close(tree["q_table"], q["q_table"])


def test_distinct_n_step_lengths_differ():
    events = dict(
        event_times=[5.0, 25.0, 45.0, 65.0, 85.0, 105.0],
        states=[0, 1, 0, 1, 0, 1],
        actions=[0, 1, 0, 1, 0, 1],
        rewards=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        next_states=[1, 0, 1, 0, 1, None],
    )
    one = _tree(**events, n_states=2, n_actions=2, n_step=1, gamma=0.9,
                learning_rate=0.0, q_initial=1.0,
                policy=[[0.5, 0.5], [0.5, 0.5]])
    three = _tree(**events, n_states=2, n_actions=2, n_step=3, gamma=0.9,
                  learning_rate=0.0, q_initial=1.0,
                  policy=[[0.5, 0.5], [0.5, 0.5]])
    assert one["td_targets"][0] != pytest.approx(three["td_targets"][0])


# --- window structure and terminal handling --------------------------------


def test_terminal_truncates_window_mid_sequence():
    res = _tree(
        [10.0, 20.0, 30.0],
        [0, 1, 0],
        [0, 0, 0],
        [1.0, 2.0, 5.0],
        [1, None, None],
        n_states=2, n_actions=2, n_step=3, gamma=0.5,
        learning_rate=0.0, q_initial=0.0,
    )
    # Event 0 window covers events 0..2, but next_state of event 1 is None:
    # the window ends at event 1. The taken branch (action 0 at state 1) has
    # uniform weight 0.5 and G = r1 = 2, while E[Q] at state 1 is 0:
    # G = r0 + gamma * (0 + 0.5 * (2 - 0)) = 1 + 0.5 = 1.5, never reaching
    # event 2's reward 5.
    _close(res["td_targets"][0], 1.5)
    # Event 1 is itself terminal: G = r1 = 2.
    _close(res["td_targets"][1], 2.0)
    _close(res["td_targets"][2], 5.0)


def test_terminal_does_not_decay_through_window():
    # Same with n_step=5: still truncated at the terminal event.
    res = _tree(
        [10.0, 20.0, 30.0, 40.0],
        [0, 1, 0, 1],
        [0, 0, 0, 0],
        [1.0, 2.0, 3.0, 4.0],
        [1, None, 1, None],
        n_states=2, n_actions=2, n_step=5, gamma=0.5,
        learning_rate=0.0, q_initial=0.0,
    )
    # Event 0 truncates at terminal event 1: 1 + 0.5 * (0.5 * 2) = 1.5.
    _close(res["td_targets"][0], 1.5)
    # Event 2 truncates at terminal event 3: 3 + 0.5 * (0.5 * 4) = 4.0.
    _close(res["td_targets"][2], 4.0)


def test_terminal_expected_next_values_zero():
    res = _tree(
        [10.0, 20.0], [0, 1], [0, 1], [1.0, 0.0], [1, None],
        n_states=2, n_actions=2, q_initial=1.0,
    )
    _close(res["expected_next_values"][1], 0.0)
    _close(res["expected_next_values"][0], 1.0)


def test_list_tail_truncation_uses_leaf_expected_value():
    # Two events, last one non-terminal: the window simply ends there and
    # bootstraps from the leaf state expectation.
    q_init = [[0.1, 0.2], [2.0, 4.0]]
    policy = [[0.5, 0.5], [0.25, 0.75]]
    res = _tree(
        [10.0, 20.0], [0, 1], [0, 1], [1.0, 0.5], [1, 1],
        n_states=2, n_actions=2, n_step=5, gamma=0.5,
        learning_rate=0.0, q_initial=q_init, policy=policy,
    )
    leaf_expectation = 0.25 * 2.0 + 0.75 * 4.0
    # Event 0: window covers events 0..1, leaf next state 1 -> G1 = 0.5 + 0.5*3.5.
    g1 = 0.5 + 0.5 * leaf_expectation
    _close(res["expected_next_values"][1], leaf_expectation)
    # Internal node x=1 at event 0: a_next = action[1] = 1, pi(1|1)=0.75.
    weighted = leaf_expectation + 0.75 * (g1 - 4.0)
    _close(res["td_targets"][0], 1.0 + 0.5 * weighted)


def test_continuation_with_terminal_matches_concatenated():
    events = dict(
        event_times=[10.0, 20.0, 30.0, 40.0],
        states=[0, 1, 0, 1],
        actions=[0, 1, 0, 1],
        rewards=[1.0, 0.0, 0.5, 0.0],
        next_states=[1, None, 1, None],
    )
    full = _tree(**events, n_states=2, n_actions=2, n_step=2, gamma=0.9,
                 learning_rate=0.1, q_initial=0.3,
                 policy=[[0.3, 0.7], [0.6, 0.4]])
    first = _tree(
        event_times=events["event_times"][:2], states=events["states"][:2],
        actions=events["actions"][:2], rewards=events["rewards"][:2],
        next_states=events["next_states"][:2],
        n_states=2, n_actions=2, n_step=2, gamma=0.9, learning_rate=0.1,
        q_initial=0.3, policy=[[0.3, 0.7], [0.6, 0.4]],
    )
    second = _tree(
        event_times=events["event_times"][2:], states=events["states"][2:],
        actions=events["actions"][2:], rewards=events["rewards"][2:],
        next_states=events["next_states"][2:],
        n_states=2, n_actions=2, n_step=2, gamma=0.9, learning_rate=0.1,
        q_initial=first["q_table"], policy=[[0.3, 0.7], [0.6, 0.4]],
    )
    _close(np.concatenate([first["deltas"], second["deltas"]]), full["deltas"])
    _close(second["q_table"], full["q_table"])


def test_repeat_call_with_terminal_matches_concatenated_sequence():
    policy = [[0.4, 0.6], [0.7, 0.3]]
    first = _tree(
        [10.0, 20.0], [0, 1], [0, 1], [0.5, 1.0], [1, None],
        n_states=2, n_actions=2, n_step=3, gamma=0.8, learning_rate=0.2,
        q_initial=0.1, policy=policy,
    )
    single = _tree(
        [10.0, 20.0], [0, 1], [0, 1], [0.5, 1.0], [1, None],
        n_states=2, n_actions=2, n_step=3, gamma=0.8, learning_rate=0.2,
        q_initial=0.1, policy=policy,
    )
    _close(first["q_table"], single["q_table"])
    _close(first["deltas"], single["deltas"])


# --- sweeps and invariants -------------------------------------------------


@pytest.mark.parametrize("gamma", [0.0, 0.25, 0.5, 0.9, 1.0])
def test_gamma_sweep_matches_reference(gamma):
    events = dict(
        event_times=[10.0, 20.0, 30.0, 40.0],
        states=[0, 1, 0, 1],
        actions=[0, 1, 0, 1],
        rewards=[1.0, 0.0, 0.5, 0.2],
        next_states=[1, 0, 1, None],
    )
    policy = [[0.3, 0.7], [0.6, 0.4]]
    q_init = [[0.2, 0.4], [0.1, 0.3]]
    res = _tree(**events, n_states=2, n_actions=2, n_step=2, gamma=gamma,
                learning_rate=0.1, q_initial=q_init, policy=policy)
    ref = _reference(
        events["event_times"], events["states"], events["actions"],
        events["rewards"], events["next_states"], None, 2, 2, 2, gamma,
        0.1, q_init, policy,
    )
    _close(res["deltas"], ref[0])
    _close(res["td_targets"], ref[1])
    _close(res["q_table"], ref[5])


@pytest.mark.parametrize("lr", [0.0, 0.25, 0.5, 1.0])
def test_learning_rate_sweep_matches_reference(lr):
    events = dict(
        event_times=[10.0, 20.0, 30.0, 40.0],
        states=[0, 1, 0, 1],
        actions=[0, 1, 0, 1],
        rewards=[0.02, -0.01, 0.03, -0.02],
        next_states=[1, 0, 1, None],
    )
    policy = [[0.5, 0.5], [0.5, 0.5]]
    q_init = [[0.0, 0.0], [0.0, 0.0]]
    res = _tree(**events, n_states=2, n_actions=2, n_step=2, gamma=0.9,
                learning_rate=lr, q_initial=q_init, policy=policy)
    ref = _reference(
        events["event_times"], events["states"], events["actions"],
        events["rewards"], events["next_states"], None, 2, 2, 2, 0.9,
        lr, q_init, policy,
    )
    _close(res["deltas"], ref[0])
    _close(res["q_table"], ref[5])
    _close(res["td_targets"], ref[1])
    _close(res["expected_next_values"], ref[2])


@pytest.mark.parametrize("n_step", [1, 2, 3, 4, 10])
def test_n_step_sweep_matches_reference(n_step):
    events = dict(
        event_times=[10.0, 20.0, 30.0, 40.0],
        states=[0, 1, 0, 1],
        actions=[0, 1, 0, 1],
        rewards=[1.0, 0.0, 0.5, 0.2],
        next_states=[1, 0, 1, None],
    )
    policy = [[0.3, 0.7], [0.6, 0.4]]
    q_init = [[0.2, 0.4], [0.1, 0.3]]
    res = _tree(**events, n_states=2, n_actions=2, n_step=n_step, gamma=0.9,
                learning_rate=0.1, q_initial=q_init, policy=policy)
    ref = _reference(
        events["event_times"], events["states"], events["actions"],
        events["rewards"], events["next_states"], None, 2, 2, n_step, 0.9,
        0.1, q_init, policy,
    )
    _close(res["deltas"], ref[0])
    _close(res["q_table"], ref[5])
    assert res["n_step"] == n_step


def test_negative_reward_and_negative_delta():
    res = _tree(
        [10.0], [0], [0], [-1.0], [None],
        n_states=1, n_actions=1, gamma=0.9, learning_rate=0.1,
    )
    _close(res["deltas"], [-1.0])
    _close(res["q_table"], [[-0.1]])


def test_negative_delta_with_nonzero_q_initial():
    res = _tree(
        [10.0, 20.0], [0, 1], [0, 1], [0.0, 0.0], [1, None],
        n_states=2, n_actions=2, n_step=2, gamma=0.9,
        learning_rate=0.1, q_initial=5.0,
    )
    _close(res["deltas"][0], res["td_targets"][0] - 5.0)
    assert res["deltas"][0] < 0.0
    _close(res["deltas"][1], -5.0)


def test_td_targets_equal_q_before_plus_delta():
    res = _tree(
        [10.0, 20.0, 30.0], [0, 1, 0], [0, 1, 0], [0.5, -0.2, 1.0],
        [1, 0, None], n_states=2, n_actions=2, n_step=2, gamma=0.9,
        learning_rate=0.1, q_initial=0.2,
    )
    _close(
        np.asarray(res["td_targets"]) - np.asarray(res["q_values_before"]),
        res["deltas"],
    )


def test_q_values_after_equals_before_plus_lr_delta():
    res = _tree(
        [10.0, 20.0, 30.0], [0, 1, 0], [0, 1, 0], [0.5, -0.2, 1.0],
        [1, 0, None], n_states=2, n_actions=2, n_step=2, gamma=0.9,
        learning_rate=0.3, q_initial=0.2,
    )
    _close(
        res["q_values_after"],
        np.asarray(res["q_values_before"]) + 0.3 * np.asarray(res["deltas"]),
    )


def test_expected_next_values_semantics():
    events = dict(
        event_times=[10.0, 20.0, 30.0],
        states=[0, 1, 0],
        actions=[0, 1, 0],
        rewards=[0.5, -0.2, 1.0],
        next_states=[1, 0, None],
    )
    policy = [[0.3, 0.7], [0.6, 0.4]]
    res = _tree(**events, n_states=2, n_actions=2, n_step=2, gamma=0.9,
                learning_rate=0.0, q_initial=[[0.1, 0.4], [0.2, 0.6]],
                policy=policy)
    # Event 0 next state 1: expected = 0.6*0.2 + 0.4*0.6 = 0.36 (values at
    # processing time for event 0).
    _close(res["expected_next_values"][0], 0.36)
    # Event 1 next state 0: expected = 0.3*0.1 + 0.7*0.4 = 0.31.
    _close(res["expected_next_values"][1], 0.31)
    _close(res["expected_next_values"][2], 0.0)


def test_q_initial_forms():
    base = _tree(
        [10.0], [0], [0], [1.0], [None], n_states=2, n_actions=2,
        q_initial=0.5, gamma=0.9, learning_rate=0.1,
    )
    flat = _tree(
        [10.0], [0], [0], [1.0], [None], n_states=2, n_actions=2,
        q_initial=[0.5, 0.5, 0.5, 0.5], gamma=0.9, learning_rate=0.1,
    )
    nested = _tree(
        [10.0], [0], [0], [1.0], [None], n_states=2, n_actions=2,
        q_initial=[[0.5, 0.5], [0.5, 0.5]], gamma=0.9, learning_rate=0.1,
    )
    array = _tree(
        [10.0], [0], [0], [1.0], [None], n_states=2, n_actions=2,
        q_initial=np.full((2, 2), 0.5), gamma=0.9, learning_rate=0.1,
    )
    for other in (flat, nested, array):
        _close(other["deltas"], base["deltas"])
        _close(other["q_table"], base["q_table"])
        _close(np.asarray(other["q_initial"], dtype=float).ravel(), [0.5] * 4)


def test_q_initial_returned_in_supplied_form():
    res = _tree([0.0], [0], [0], [1.0], [None], n_states=2, n_actions=3,
                q_initial=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    _close(res["q_initial"], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    _close(res["q_table"], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_empty_events():
    res = _tree([], [], [], [], [], n_states=2, n_actions=2, q_initial=0.3)
    assert res["deltas"] == []
    assert res["td_targets"] == []
    assert res["rewards"] == []
    assert res["expected_next_values"] == []
    assert res["q_values_before"] == []
    assert res["q_values_after"] == []
    _close(res["q_table"], [[0.3, 0.3], [0.3, 0.3]])


def test_dopamine_deltas_sum_by_step():
    res = _tree(
        [10.0, 50.0, 50.0, 100.0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [1.0, -0.1, 2.0, 0.5],
        [None, None, None, None],
        n_states=1, n_actions=1, duration=150.0, dt=0.1,
        gamma=0.9, learning_rate=0.1,
    )
    assert res["event_steps"] == [100, 500, 500, 1000]
    assert res["dopamine_deltas"].shape == (1500,)
    _close(
        res["dopamine_deltas"][500],
        res["deltas"][1] + res["deltas"][2],
    )
    _close(res["dopamine_deltas"][100], res["deltas"][0])
    _close(res["dopamine_deltas"][1000], res["deltas"][3])


# --- random trajectory cross-check ----------------------------------------


@pytest.mark.parametrize("seed", list(range(15)))
def test_random_trajectory_matches_reference(seed):
    rng = np.random.default_rng(seed)
    n_states = int(rng.integers(2, 5))
    n_actions = int(rng.integers(1, 4))
    n_events = int(rng.integers(1, 8))
    n_step = int(rng.integers(1, 6))
    gamma = float(rng.choice([0.0, 0.5, 0.9, 1.0]))
    lr = float(rng.choice([0.0, 0.25, 0.5, 1.0]))
    q_init = rng.uniform(-1.0, 1.0, size=(n_states, n_actions))
    policy = rng.uniform(0.05, 1.0, size=(n_states, n_actions))
    policy = policy / policy.sum(axis=1, keepdims=True)
    states = [int(v) for v in rng.integers(0, n_states, size=n_events)]
    actions = [int(v) for v in rng.integers(0, n_actions, size=n_events)]
    next_states = [
        None if bool(rng.random() < 0.15) else int(v)
        for v in rng.integers(0, n_states, size=n_events)
    ]
    rewards = [float(v) for v in rng.normal(0.0, 1.0, size=n_events)]
    duration = float(n_events * 20 + 50)
    event_times = [10.0 * (i + 1) for i in range(n_events)]
    res = _tree(
        event_times, states, actions, rewards, next_states,
        n_states=n_states, n_actions=n_actions, duration=duration, dt=0.1,
        n_step=n_step, gamma=gamma, learning_rate=lr, q_initial=q_init,
        policy=policy,
    )
    ref = _reference(
        event_times, states, actions, rewards, next_states, None,
        n_states, n_actions, n_step, gamma, lr, q_init, policy,
    )
    _close(res["deltas"], ref[0])
    _close(res["td_targets"], ref[1])
    _close(res["expected_next_values"], ref[2])
    _close(res["q_values_before"], ref[3])
    _close(res["q_values_after"], ref[4])
    _close(res["q_table"], ref[5])
    assert np.all(np.isfinite(res["dopamine_deltas"]))
    expected_steps = [
        min(int(np.ceil(t / 0.1 - 1e-12)), int(round(duration / 0.1)))
        for t in event_times
    ]
    assert res["event_steps"] == expected_steps


# --- validation ------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "3", None])
def test_n_step_invalid(bad):
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], n_step=bad)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_gamma_invalid(bad):
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], gamma=bad)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf"), True, "0.1"])
def test_learning_rate_invalid(bad):
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], learning_rate=bad)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_n_actions_invalid(bad):
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], n_actions=bad)


def test_actions_out_of_range_rejected():
    with pytest.raises(ValueError):
        _tree([0.0], [0], [2], [0.0], [None], n_actions=2)
    with pytest.raises(ValueError):
        _tree([0.0], [0], [-1], [0.0], [None], n_actions=2)


def test_n_states_invalid():
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], n_states=0)


def test_duration_dt_invalid():
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], duration=0.0)
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], dt=0.0)


def test_policy_bad_shape_rejected():
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], policy=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], policy=[0.5, 0.5])


def test_policy_negative_rejected():
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], policy=[[-0.1, 1.1], [0.5, 0.5]])


def test_policy_rows_must_sum_to_one():
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], policy=[[0.4, 0.4], [0.5, 0.5]])


def test_policy_nonfinite_rejected():
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], policy=[[float("nan"), 0.5], [0.5, 0.5]])


def test_policy_bool_rejected():
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], policy=np.array([[True, False], [False, True]]))


def test_policy_non_numeric_rejected():
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [None], policy=[["a", "b"], ["c", "d"]])


def test_next_state_out_of_range_rejected():
    with pytest.raises(ValueError):
        _tree([0.0], [0], [0], [0.0], [2], n_states=2)


def test_event_times_nonfinite_rejected():
    with pytest.raises(ValueError):
        _tree([float("nan")], [0], [0], [0.0], [None])


def test_event_after_duration_rejected():
    with pytest.raises(ValueError):
        _tree([300.0], [0], [0], [0.0], [None], duration=100.0)


# --- integration with the reward-modulated STDP simulators -----------------


def _signal(reward=0.02):
    return _tree(
        [50.0], [0], [0], [reward], [None],
        n_states=1, n_actions=1, duration=150.0, dt=0.1,
        gamma=0.9, learning_rate=0.1,
    )


def test_zero_delta_gates_all_plasticity():
    signal = _signal(reward=0.0)
    assert np.count_nonzero(signal["dopamine_deltas"]) == 0
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    assert result["weight_updates"] == 0
    assert np.allclose(
        _dense(result["weights"]), _dense(result["initial_weights"])
    )


def test_positive_reward_drives_updates_and_grows_weights():
    signal = _signal(reward=0.02)
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    assert signal["dopamine_deltas"][500] == pytest.approx(0.02, abs=1e-12)
    assert result["weight_updates"] > 0
    assert np.any(_dense(result["weight_delta"]) != 0.0)
    assert np.all(np.isfinite(_dense(result["weights"])))


def test_negative_reward_drives_ltd():
    signal = _signal(reward=-0.02)
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    assert result["weight_updates"] > 0
    assert np.any(_dense(result["weight_delta"]) < 0.0)


def test_n_step_one_signal_matches_expected_sarsa_signal():
    events = dict(
        event_times=[50.0, 100.0], states=[0, 0], actions=[0, 0],
        rewards=[0.02, 0.0], next_states=[None, None],
    )
    tree = _tree(**events, n_states=1, n_actions=1, duration=150.0, dt=0.1,
                 n_step=1, gamma=0.9, learning_rate=0.1)
    expected = expected_sarsa_rpe(
        **events, n_states=1, n_actions=1, duration=150.0, dt=0.1,
        gamma=0.9, learning_rate=0.1,
    )
    _close(tree["dopamine_deltas"], expected["dopamine_deltas"])
    first = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=tree["dopamine_deltas"]
    )
    second = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=expected["dopamine_deltas"]
    )
    _close(_dense(first["weights"]), _dense(second["weights"]))
    assert first["weight_updates"] == second["weight_updates"]


def test_one_hot_policy_signal_matches_n_step_sarsa_signal():
    events = dict(
        event_times=[50.0, 80.0, 110.0],
        states=[0, 0, 0], actions=[0, 1, 0],
        rewards=[0.02, 0.0, -0.01], next_states=[None, None, None],
    )
    tree = _tree(**events, n_states=1, n_actions=2, duration=150.0, dt=0.1,
                 n_step=2, gamma=0.9, learning_rate=0.1,
                 policy=[[1.0, 0.0]])
    # one-hot policy on every trajectory action needs one state per action
    events2 = dict(
        event_times=[50.0, 80.0, 110.0],
        states=[0, 1, 2], actions=[0, 1, 0],
        rewards=[0.02, 0.0, -0.01], next_states=[1, 2, None],
    )
    policy = np.zeros((3, 2))
    for s, a in zip(events2["states"], events2["actions"]):
        policy[s, a] = 1.0
    tree2 = _tree(**events2, n_states=3, n_actions=2, duration=150.0, dt=0.1,
                  n_step=2, gamma=0.9, learning_rate=0.1, policy=policy)
    sarsa = n_step_sarsa_rpe(
        **events2, next_actions=[1, 0, None], n_states=3, n_actions=2,
        duration=150.0, dt=0.1, n_step=2, gamma=0.9, learning_rate=0.1,
    )
    _close(tree2["dopamine_deltas"], sarsa["dopamine_deltas"])
    assert np.any(tree["dopamine_deltas"] != 0.0)


def test_conductance_simulator_accepts_dopamine_deltas():
    signal = _signal(reward=0.02)
    result = simulate_lif_network_conductance_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    assert result["weight_updates"] > 0


def test_sparse_simulator_accepts_dopamine_deltas():
    signal = _signal(reward=0.02)
    result = simulate_lif_network_stdp_sparse(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    assert result["weight_updates"] > 0


_CORE_COMMON = dict(
    n_exc=20, n_inh=5, i_bg=1.2, duration=120.0, dt=0.1, tau_m=20.0,
    tau_syn=5.0, v_rest=-65.0, v_reset=-70.0, v_th=-55.0, r_m=10.0,
    t_ref=2.0, a_plus=0.01, a_minus=0.0105, tau_plus=20.0, tau_minus=20.0,
    w_min=0.0, w_max=1.0, dopamine_baseline=0.0, dopamine_tau=200.0,
    eligibility_tau=1000.0,
)


def _base_weights():
    return _sample_network_weights(20, 5, 0.2, 0.1, 0.5, 3, sparse_weights=False)


def _core_signal(duration=120.0):
    return _tree(
        [30.0, 70.0], [0, 0], [0, 1], [0.02, 0.0], [None, None],
        n_states=1, n_actions=2, duration=duration, dt=0.1,
        n_step=2, gamma=0.9, learning_rate=0.1,
    )


def test_dense_csr_core_equivalent():
    base = _base_weights()
    signal = _core_signal()
    kwargs = dict(_CORE_COMMON, dopamine_deltas=signal["dopamine_deltas"])
    dense = _simulate_stdp_dynamics(base.copy(), **kwargs)
    csr = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **kwargs)
    assert dense["weight_updates"] > 0
    assert dense["weight_updates"] == csr["weight_updates"]
    _close(_dense(dense["weights"]), _dense(csr["weights"]))
    _close(_dense(dense["weight_delta"]), _dense(csr["weight_delta"]))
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
    _close(_dense(dense["weights"]), _dense(csr["weights"]))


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
    _close(_dense(core["weights"]), _dense(wrapper["weights"]))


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
    signal = _signal(reward=0.02)
    result = simulate_lif_network_stdp_sparse(
        n_exc=20, n_inh=5, p_connect=0.2, duration=150.0, dt=0.1, seed=0,
        dopamine_deltas=signal["dopamine_deltas"],
    )
    assert sparse.isspmatrix_csr(result["weights"])
    assert result["weight_updates"] > 0


def test_all_metrics_finite():
    signal = _core_signal(150.0)
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    for key in ("deltas", "td_targets", "expected_next_values",
                "q_values_before", "q_values_after"):
        assert np.all(np.isfinite(signal[key]))
    assert np.all(np.isfinite(signal["q_table"]))
    assert np.all(np.isfinite(signal["policy_table"]))
    assert np.all(np.isfinite(signal["dopamine_deltas"]))
    assert np.all(np.isfinite(_dense(result["weights"])))


def test_expected_sarsa_lambda_matches_single_step_consistency():
    # Sanity that the same trajectory run through the tree critic (n_step=1)
    # equals the expected-SARSA signal used elsewhere in the reward pipeline.
    events = dict(
        event_times=[30.0, 60.0, 90.0], states=[0, 1, 0], actions=[0, 1, 0],
        rewards=[0.02, -0.01, 0.02], next_states=[1, 0, None],
    )
    tree = _tree(**events, n_states=2, n_actions=2, duration=150.0, dt=0.1,
                 n_step=1, gamma=0.9, learning_rate=0.1,
                 policy=[[0.5, 0.5], [0.5, 0.5]])
    esl = expected_sarsa_lambda_rpe(
        **events, n_states=2, n_actions=2, duration=150.0, dt=0.1,
        lamda=0.0, gamma=0.9, learning_rate=0.1,
        policy=[[0.5, 0.5], [0.5, 0.5]],
    )
    _close(tree["dopamine_deltas"], esl["dopamine_deltas"])
    _close(tree["q_table"], esl["q_table"])
