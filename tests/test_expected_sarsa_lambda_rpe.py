"""Tests for the tabular on-policy Expected SARSA(lambda) critic.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 12.7 "Sarsa(lambda)" backward view with accumulating
state-action eligibility traces combined with the expectation-based target of
Section 6.6 "Expected Sarsa":

    delta = R + gamma * sum_a' pi(a'|S') * Q(S', a') - Q(S, A)
    E(S, A) <- E(S, A) + 1
    Q <- Q + alpha * delta * E
    E <- gamma * lambda * E        (all traces reset at a terminal state)

The critic is on-policy: the bootstrap uses the expected next-state action
value under the behaviour policy ``pi`` instead of the sampled next action
value of SARSA(lambda). ``lamda = 0`` reduces to one-step expected SARSA,
``gamma = 0`` ignores traces and bootstrapping, and a deterministic one-hot
policy on the next taken action reproduces SARSA(lambda).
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
    q_learning_rpe,
    sarsa_lambda_rpe,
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


def _esl(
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
    return expected_sarsa_lambda_rpe(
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


def test_single_event_delta_and_update():
    res = _esl([0.0], [0], [0], [1.0], [None], n_states=1, n_actions=1)
    _close(res["deltas"], [1.0])
    _close(res["td_targets"], [1.0])
    _close(res["q_values_before"], [0.0])
    _close(res["q_values_after"], [0.1])
    _close(res["q_table"], [[0.1]])
    _close(res["eligibility_table"], [[0.0]])
    _close(res["expected_next_values"], [0.0])
    _close(res["policy_table"], [[1.0]])


def test_returns_expected_keys_and_types():
    res = _esl([1.0], [0], [1], [0.5], [1])
    assert set(res) == EXPECTED_KEYS
    assert res["states"] == [0]
    assert res["actions"] == [1]
    assert res["next_states"] == [1]
    assert isinstance(res["q_table"][0][0], float)
    assert isinstance(res["policy_table"][0][0], float)
    assert isinstance(res["eligibility_table"][0][1], float)
    assert isinstance(res["dopamine_deltas"], np.ndarray)


def test_single_event_expected_next_value_uniform():
    res = _esl(
        [0.0], [0], [1], [0.5], [1],
        q_initial=[[1.0, 2.0], [3.0, 5.0]],
        gamma=0.9, learning_rate=0.1,
    )
    _close(res["expected_next_values"], [4.0])
    _close(res["td_targets"], [0.5 + 0.9 * 4.0])
    _close(res["deltas"], [4.1 - 2.0])
    _close(res["q_table"], [[1.0, 2.0 + 0.1 * 2.1], [3.0, 5.0]])
    _close(res["eligibility_table"], [[0.0, 0.81], [0.0, 0.0]])


def test_single_event_expected_next_value_policy():
    policy = [[0.25, 0.75], [0.75, 0.25]]
    res = _esl(
        [0.0], [0], [1], [0.5], [1],
        q_initial=[[1.0, 2.0], [3.0, 5.0]],
        gamma=0.9, learning_rate=0.1, policy=policy,
    )
    # 0.75*3 + 0.25*5 = 3.5
    _close(res["expected_next_values"], [3.5])
    _close(res["td_targets"], [0.5 + 0.9 * 3.5])
    _close(res["deltas"], [0.5 + 3.15 - 2.0])
    _close(res["q_table"], [[1.0, 2.0 + 0.1 * 1.65], [3.0, 5.0]])
    _close(res["policy_table"], policy)


def test_single_event_zero_policy_action():
    policy = [[0.0, 1.0], [1.0, 0.0]]
    res = _esl(
        [0.0], [0], [1], [0.5], [1],
        q_initial=[[1.0, 2.0], [3.0, 5.0]],
        policy=policy,
    )
    _close(res["expected_next_values"], [3.0])


def test_default_policy_is_uniform():
    res = _esl([0.0], [0], [0], [0.0], [1], n_states=2, n_actions=4)
    assert np.allclose(res["policy_table"], np.full((2, 4), 0.25))


def test_hand_derived_chain_with_terminal_reset():
    # Two events, uniform policy, q_initial=0.
    res = _esl([0.0, 10.0], [0, 1], [0, 0], [0.0, 1.0], [1, None])
    _close(res["deltas"], [0.0, 1.0])
    _close(res["eligibility_table"], [[0.0, 0.0], [0.0, 0.0]])
    _close(res["q_table"], [[0.081, 0.0], [0.1, 0.0]])
    _close(res["q_values_before"], [0.0, 0.0])
    _close(res["q_values_after"], [0.0, 0.1])
    _close(res["dopamine_deltas"], res["dopamine_deltas"])
    assert res["dopamine_deltas"][int(round(10.0 / 0.1))] == pytest.approx(1.0)


def test_hand_derived_chain_with_policy():
    policy = [[0.25, 0.75], [0.5, 0.5]]
    res = _esl(
        [0.0, 10.0], [0, 1], [1, 1], [0.0, 1.0], [1, None],
        q_initial=[[1.0, 2.0], [3.0, 5.0]],
        gamma=0.9, learning_rate=0.1, lamda=0.8, policy=policy,
    )
    # event 0: expected 4.0, target 3.6, delta 1.6, Q[0,1] 2.0->2.16, E[0,1]=1
    # then decay E[0,1]=0.72
    # event 1: terminal target 1.0, delta -4.0, E[1,1]=1
    # Q += -4*0.1*E: Q[0,1] 2.16-0.288=1.872 ; Q[1,1] 5.0-0.4=4.6
    _close(res["deltas"], [1.6, -4.0])
    _close(res["expected_next_values"], [4.0, 0.0])
    _close(res["q_table"], [[1.0, 1.872], [3.0, 4.6]])
    _close(res["eligibility_table"], [[0.0, 0.0], [0.0, 0.0]])


def test_lamda_zero_matches_expected_sarsa():
    rng = np.random.default_rng(7)
    n_events = 12
    event_times = [round(float(x), 3) for x in rng.uniform(0, 250, n_events)]
    states = rng.integers(0, 3, n_events).tolist()
    actions = rng.integers(0, 2, n_events).tolist()
    rewards = rng.normal(0.0, 1.0, n_events).tolist()
    next_list = []
    for idx in range(n_events):
        next_list.append(None if idx in (4, 11) else int(rng.integers(0, 3)))
    policy = rng.uniform(0.0, 1.0, (3, 2))
    policy = (policy / policy.sum(axis=1, keepdims=True)).tolist()
    kwargs = dict(
        n_states=3, n_actions=2, duration=300.0, dt=0.1,
        gamma=0.8, learning_rate=0.2, policy=policy,
    )
    a = _esl(event_times, states, actions, rewards, next_list, lamda=0.0, **kwargs)
    b = expected_sarsa_rpe(
        event_times, states, actions, rewards, next_list, **kwargs
    )
    _close(a["deltas"], b["deltas"])
    _close(a["td_targets"], b["td_targets"])
    _close(a["expected_next_values"], b["expected_next_values"])
    _close(a["q_table"], b["q_table"])
    _close(a["dopamine_deltas"], b["dopamine_deltas"])
    # traces at lamda=0 decay to zero at every non-terminal event, but the last
    # non-terminal event leaves a decayed gamma-scaled trace only if the last
    # event is non-terminal; here it is terminal so the table is all zeros.
    _close(a["eligibility_table"], np.zeros((3, 2)))


def test_gamma_zero_matches_expected_sarsa():
    rng = np.random.default_rng(11)
    n_events = 8
    event_times = [round(float(x), 3) for x in rng.uniform(0, 250, n_events)]
    states = rng.integers(0, 2, n_events).tolist()
    actions = rng.integers(0, 2, n_events).tolist()
    rewards = rng.normal(0.0, 1.0, n_events).tolist()
    next_list = [None if idx == 7 else int(rng.integers(0, 2)) for idx in range(n_events)]
    kwargs = dict(
        n_states=2, n_actions=2, duration=300.0, dt=0.1,
        learning_rate=0.3, gamma=0.0,
    )
    a = _esl(event_times, states, actions, rewards, next_list, **kwargs)
    b = expected_sarsa_rpe(
        event_times, states, actions, rewards, next_list, **kwargs
    )
    _close(a["deltas"], b["deltas"])
    _close(a["td_targets"], b["td_targets"])
    _close(a["q_table"], b["q_table"])
    _close(a["dopamine_deltas"], b["dopamine_deltas"])
    _close(a["eligibility_table"], np.zeros((2, 2)))


def test_one_hot_policy_matches_sarsa_lambda():
    states = [0, 1, 2, 1, 0, 2]
    actions = [0, 1, 2, 0, 1, 1]
    next_states = [1, 2, 2, 0, 2, None]
    next_actions = [1, 2, 2, 0, 2, None]
    rewards = [0.0, 0.0, 0.5, 0.0, 0.0, 1.0]
    event_times = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    # policy selects next_actions[i] in next_states[i] for every non-terminal event
    policy = [[0.0] * 3 for _ in range(3)]
    mapping = {1: 1, 2: 2, 0: 0}
    for s in range(3):
        policy[s][mapping[s]] = 1.0
    a = _esl(
        event_times, states, actions, rewards, next_states,
        n_states=3, n_actions=3, gamma=0.8, learning_rate=0.2,
        lamda=0.7, policy=policy, q_initial=0.1,
    )
    b = sarsa_lambda_rpe(
        event_times, states, actions, rewards, next_states, next_actions,
        n_states=3, n_actions=3, duration=300.0, dt=0.1,
        gamma=0.8, learning_rate=0.2, lamda=0.7, q_initial=0.1,
    )
    _close(a["deltas"], b["deltas"])
    _close(a["td_targets"], b["td_targets"])
    _close(a["q_table"], b["q_table"])
    _close(a["eligibility_table"], b["eligibility_table"])
    _close(a["dopamine_deltas"], b["dopamine_deltas"])


def test_greedy_policy_lamda_zero_matches_q_learning():
    states = [0, 1, 2, 0, 2]
    actions = [0, 1, 0, 1, 2]
    next_states = [1, 2, 1, 2, None]
    rewards = [0.0, 0.0, 0.5, 0.0, 1.0]
    event_times = [1.0, 2.0, 3.0, 4.0, 5.0]
    greedy = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    a = _esl(
        event_times, states, actions, rewards, next_states,
        n_states=3, n_actions=3, gamma=0.9, learning_rate=0.2,
        lamda=0.0, policy=greedy, q_initial=0.3,
    )
    b = q_learning_rpe(
        event_times, states, actions, rewards, next_states,
        n_states=3, n_actions=3, duration=300.0, dt=0.1,
        gamma=0.9, learning_rate=0.2, q_initial=0.3,
    )
    _close(a["deltas"], b["deltas"])
    _close(a["td_targets"], b["td_targets"])
    _close(a["q_table"], b["q_table"])


def test_terminal_resets_all_traces_mid_sequence():
    # non-terminal, terminal, non-terminal: the first two traces are reset at
    # the terminal event; the last non-terminal event leaves its decayed trace.
    res = _esl(
        [0.0, 1.0, 2.0], [0, 1, 0], [0, 1, 1], [0.0, 0.5, 0.0], [1, None, 1],
        n_states=2, n_actions=2, gamma=0.5, lamda=0.5, learning_rate=0.1,
    )
    # decay = 0.25
    # after event 2 the only non-zero trace is E[0,1] = 0.25
    _close(res["eligibility_table"], [[0.0, 0.25], [0.0, 0.0]])


def test_traces_accumulate_on_repeated_pair():
    res = _esl(
        [0.0, 1.0, 2.0], [0, 0, 0], [0, 0, 0], [0.0, 0.0, 1.0], [1, 1, None],
        n_states=2, n_actions=1, gamma=0.8, lamda=0.5, learning_rate=0.1,
    )
    # decay = 0.4; E[0,0] = 1 -> 0.4 -> 0.16+1 = 1.16 (then terminal resets)
    _close(res["eligibility_table"], [[0.0], [0.0]])
    # verify accumulation via the q values: events 0 and 1 have delta 0;
    # event 2 is terminal with target 1.0 and delta 1.0, and the update uses
    # E[0,0] = 1 + 0.4 + 0.16 = 1.56, so Q[0,0] = 0.1 * 1.0 * 1.56 = 0.156
    assert res["q_table"][0][0] == pytest.approx(0.156, abs=1e-12)


def test_delayed_reward_credit_propagates():
    res = _esl([0.0, 1.0], [0, 1], [0, 0], [0.0, 1.0], [1, None], n_states=2, n_actions=1)
    # event 1 delta 1.0 updates E[0,0]=0.81 and E[1,0]=1
    assert res["q_table"][0][0] == pytest.approx(0.081, abs=1e-12)
    assert res["q_table"][1][0] == pytest.approx(0.1, abs=1e-12)


@pytest.mark.parametrize("gamma", [0.0, 0.25, 0.5, 0.9, 1.0])
def test_gamma_sweep_targets(gamma):
    res = _esl(
        [0.0], [0], [0], [0.5], [1],
        q_initial=[[0.0, 0.0], [2.0, 4.0]],
        gamma=gamma, learning_rate=0.1,
    )
    expected = 3.0
    _close(res["expected_next_values"], [expected])
    _close(res["td_targets"], [0.5 + gamma * expected])
    _close(res["deltas"], [0.5 + gamma * expected])


@pytest.mark.parametrize("lr", [0.0, 0.1, 0.25, 0.5, 1.0])
def test_learning_rate_sweep_q_update(lr):
    res = _esl(
        [0.0], [0], [0], [1.0], [None],
        n_states=1, n_actions=1, learning_rate=lr,
    )
    _close(res["deltas"], [1.0])
    _close(res["q_table"], [[lr]])


@pytest.mark.parametrize("lamda", [0.0, 0.25, 0.5, 0.9, 1.0])
def test_lamda_sweep_traces(lamda):
    res = _esl(
        [0.0], [0], [0], [0.0], [1],
        n_states=2, n_actions=1, gamma=0.9, lamda=lamda,
    )
    _close(res["eligibility_table"][0], [0.9 * lamda])


def test_lamda_one_keeps_traces_decayed_only_by_gamma():
    res = _esl(
        [0.0], [0], [0], [0.0], [1],
        n_states=2, n_actions=1, gamma=0.5, lamda=1.0,
    )
    _close(res["eligibility_table"], [[0.5], [0.0]])


def test_negative_reward_and_negative_delta():
    res = _esl(
        [0.0], [0], [0], [-1.0], [None],
        n_states=1, n_actions=1, q_initial=2.0,
    )
    _close(res["deltas"], [-3.0])
    _close(res["q_table"], [[2.0 - 0.3]])


@pytest.mark.parametrize(
    "q_initial", [0.5, [0.1, 0.2, 0.3, 0.4], [[0.1, 0.2], [0.3, 0.4]]]
)
def test_q_initial_forms(q_initial):
    res = _esl([0.0], [1], [1], [0.0], [None], q_initial=q_initial)
    if np.ndim(q_initial) == 0:
        _close(res["q_values_before"], [0.5])
    else:
        _close(res["q_values_before"], [0.4])


def test_q_initial_returned_normalised():
    res = _esl([0.0], [0], [0], [0.0], [None], n_states=2, n_actions=2,
               q_initial=[[1.0, 2.0], [3.0, 4.0]])
    _close(res["q_initial"], [[1.0, 2.0], [3.0, 4.0]])


def test_empty_events():
    res = _esl([], [], [], [], [], n_states=2, n_actions=2, q_initial=1.0)
    assert res["deltas"] == []
    assert res["td_targets"] == []
    assert res["expected_next_values"] == []
    _close(res["q_table"], [[1.0, 1.0], [1.0, 1.0]])
    _close(res["eligibility_table"], np.zeros((2, 2)))
    assert np.count_nonzero(res["dopamine_deltas"]) == 0


def test_dopamine_deltas_sum_by_step():
    res = _esl(
        [1.0, 1.02, 2.0], [0, 0, 0], [0, 0, 0], [1.0, 0.5, 0.25],
        [None, None, None], n_states=1, n_actions=1, duration=10.0, dt=0.5,
    )
    assert res["event_steps"] == [2, 2, 4]
    _close(res["deltas"], [1.0, 0.4, 0.11])
    _close(res["dopamine_deltas"][2], [1.4], atol=1e-12)
    assert res["dopamine_deltas"][4] == pytest.approx(0.11, abs=1e-12)
    assert res["dopamine_deltas"].shape == (20,)


def test_repeat_call_with_terminal_matches_concatenated_sequence():
    kwargs = dict(n_states=2, n_actions=2, duration=300.0, dt=0.1,
                  gamma=0.8, learning_rate=0.2, lamda=0.6)
    a = _esl([0.0, 1.0], [0, 0], [0, 1], [0.0, 0.4], [1, None], **kwargs)
    b = _esl([5.0, 6.0], [1, 0], [0, 1], [0.3, 0.2], [None, None], **kwargs,
             q_initial=a["q_table"])
    c = _esl(
        [0.0, 1.0, 5.0, 6.0], [0, 0, 1, 0], [0, 1, 0, 1],
        [0.0, 0.4, 0.3, 0.2], [1, None, None, None], **kwargs,
    )
    # a terminal reset makes the two-call continuation identical to one call
    _close(b["q_table"], c["q_table"])
    _close(np.asarray(a["dopamine_deltas"]) + np.asarray(b["dopamine_deltas"]),
           c["dopamine_deltas"])


def test_expected_next_values_zero_at_terminal():
    res = _esl([0.0], [0], [1], [2.0], [None],
               q_initial=[[1.0, 2.0], [3.0, 4.0]])
    _close(res["expected_next_values"], [0.0])
    _close(res["td_targets"], [2.0])
    _close(res["deltas"], [0.0])


def test_random_trajectory_matches_reference():
    rng = np.random.default_rng(2027)
    n_states, n_actions, n_events = 4, 3, 30
    states = rng.integers(0, n_states, n_events).tolist()
    actions = rng.integers(0, n_actions, n_events).tolist()
    rewards = rng.normal(0.0, 1.0, n_events).tolist()
    next_states = [None if (i % 7 == 6) else int(rng.integers(0, n_states))
                   for i in range(n_events)]
    event_times = [float(i) for i in range(n_events)]
    policy = rng.uniform(0.0, 1.0, (n_states, n_actions))
    policy = (policy / policy.sum(axis=1, keepdims=True))
    gamma, lamda, lr = 0.85, 0.65, 0.15
    q0 = rng.normal(0.0, 0.2, (n_states, n_actions))
    res = _esl(event_times, states, actions, rewards, next_states,
               n_states=n_states, n_actions=n_actions,
               gamma=gamma, lamda=lamda, learning_rate=lr,
               policy=policy.tolist(), q_initial=q0.tolist())
    q = q0.astype(float).copy()
    traces = np.zeros_like(q)
    deltas = []
    for i in range(n_events):
        s, a, ns = states[i], actions[i], next_states[i]
        target = rewards[i]
        if ns is not None:
            target += gamma * float(np.dot(policy[ns], q[ns]))
        delta = target - q[s, a]
        deltas.append(delta)
        traces[s, a] += 1.0
        q = q + lr * delta * traces
        if ns is None:
            traces[:] = 0.0
        else:
            traces *= gamma * lamda
    _close(res["deltas"], deltas)
    _close(res["q_table"], q)
    _close(res["eligibility_table"], traces)


def test_policy_bad_shape_rejected():
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], n_states=2, n_actions=2,
             policy=[[1.0, 0.0, 0.0]])


def test_policy_negative_rejected():
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], n_states=2, n_actions=2,
             policy=[[1.5, -0.5], [1.0, 0.0]])


def test_policy_rows_must_sum_to_one():
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], n_states=2, n_actions=2,
             policy=[[0.5, 0.2], [1.0, 0.0]])


def test_policy_nonfinite_rejected():
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], n_states=2, n_actions=2,
             policy=[[float("nan"), 1.0], [1.0, 0.0]])


def test_policy_bool_rejected():
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], n_states=2, n_actions=2,
             policy=np.eye(2, dtype=bool))


def test_policy_non_numeric_rejected():
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], n_states=2, n_actions=2,
             policy=[["a", "b"], ["c", "d"]])


@pytest.mark.parametrize("lamda", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_lamda_invalid(lamda):
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], lamda=lamda)


@pytest.mark.parametrize("gamma", [-0.1, 1.1, float("nan"), True])
def test_gamma_invalid(gamma):
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], gamma=gamma)


@pytest.mark.parametrize("lr", [-0.1, 1.1, float("nan"), True])
def test_learning_rate_invalid(lr):
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], learning_rate=lr)


@pytest.mark.parametrize("n_actions", [0, -1, 1.5, True, "2"])
def test_n_actions_invalid(n_actions):
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], n_actions=n_actions)


def test_actions_out_of_range_rejected():
    with pytest.raises(ValueError):
        _esl([0.0], [0], [5], [0.0], [None], n_states=1, n_actions=2)


def test_n_states_invalid():
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], n_states=0)


def test_duration_dt_invalid():
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], duration=0.0)
    with pytest.raises(ValueError):
        _esl([0.0], [0], [0], [0.0], [None], dt=0.0)


def test_all_metrics_finite():
    res = _esl(
        [0.0, 1.0, 2.0], [0, 1, 0], [0, 1, 0], [0.5, -0.2, 1.0], [1, None, None],
        gamma=0.9, lamda=0.5, learning_rate=0.1, policy=[[0.3, 0.7], [0.6, 0.4]],
    )
    for key in ("deltas", "td_targets", "expected_next_values",
                "q_values_before", "q_values_after"):
        assert np.all(np.isfinite(res[key]))
    assert np.all(np.isfinite(res["q_table"]))
    assert np.all(np.isfinite(res["eligibility_table"]))
    assert np.all(np.isfinite(res["dopamine_deltas"]))


# --- integration with the reward-modulated STDP simulators -----------------


def _signal(reward=0.02):
    return _esl(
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
