"""Tests for the tabular off-policy Retrace(lambda) critic.

Reference: Munos, Stepleton, Harutyunyan & Bellemare (2016), "Safe and
Efficient Off-Policy Reinforcement Learning", NeurIPS 29; Sutton & Barto
(2018), Reinforcement Learning: An Introduction, 2nd ed., Section 12.9
"Off-policy Traces with Control Variates".

For each event the target is the coefficient-weighted return

    G_t = Q(s_t, a_t) + delta_t
        + sum_{k>=1} gamma^k (prod_{i=1..k} c_{t+i}) delta_{t+k}

with delta_j = r_j + gamma * sum_a' pi(a'|s_{j+1}) Q(s_{j+1}, a')
              - Q(s_j, a_j)                       (0 at a terminal state)
and c_j = lamda * min(1, pi(a_j|s_j) / mu(a_j|s_j)).

Episodes are delimited by terminal next states. All Q values in the backward
return are taken from the table before the current event's update; delta =
G_t - Q(s_t, a_t) updates Q and feeds the step-level dopamine increment path.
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
    retrace_lambda_rpe,
    sarsa_lambda_rpe,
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
    "q_values_before",
    "q_values_after",
    "q_table",
    "target_policy_table",
    "behavior_policy_table",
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


def _rt(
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
    return retrace_lambda_rpe(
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
    q0,
    states,
    actions,
    rewards,
    next_states,
    target_policy,
    behavior_policy,
    gamma,
    lamda,
    lr,
):
    q = np.array(q0, dtype=float)
    pi = np.asarray(target_policy, dtype=float)
    mu = np.asarray(behavior_policy, dtype=float)
    deltas = []
    targets = []
    before = []
    after = []

    def value(state):
        return 0.0 if state is None else float(np.dot(pi[state], q[state]))

    for t, (s, a, r, ns) in enumerate(
        zip(states, actions, rewards, next_states)
    ):
        before.append(q[s, a])
        last = t
        while last + 1 < len(states) and next_states[last] is not None:
            last += 1
        g = rewards[last] + gamma * value(next_states[last])
        for j in range(last - 1, t - 1, -1):
            sj, aj, rj = states[j], actions[j], rewards[j]
            delta_j = rj + gamma * value(next_states[j]) - q[sj, aj]
            sn, an = states[j + 1], actions[j + 1]
            c_next = lamda * min(1.0, pi[sn, an] / mu[sn, an])
            g = q[sj, aj] + delta_j + gamma * c_next * (
                g - q[sn, an]
            )
        targets.append(g)
        delta = g - q[s, a]
        deltas.append(delta)
        q[s, a] += lr * delta
        after.append(q[s, a])
    return q, np.asarray(deltas), np.asarray(targets), before, after


# ---------------------------------------------------------------------------
# Hand-derived updates
# ---------------------------------------------------------------------------


def test_single_terminal_event_hand_derivation():
    res = _rt([50.0], [0], [1], [1.0], [None], n_actions=2)
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.1], [0.0, 0.0]])
    assert res["states"] == [0]
    assert res["actions"] == [1]
    assert res["next_states"] == [None]
    assert res["rewards"] == pytest.approx([1.0], abs=1e-12)


def test_single_nonterminal_event_hand_derivation():
    res = _rt(
        [50.0], [0], [1], [1.0], [1], n_actions=2,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    # Delta G = r + gamma * V(s') with V(s') = uniform mean of Q(s', .).
    # V(1) = 0.35 -> G = 1.0 + 0.9 * 0.35 = 1.315; delta = 1.315 - 0.2 = 1.115.
    assert res["td_targets"] == pytest.approx([1.315], abs=1e-12)
    assert res["deltas"] == pytest.approx([1.115], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.2], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.3115], abs=1e-12)
    _close(res["q_table"], [[0.1, 0.3115], [0.3, 0.4]])


def test_two_step_chain_hand_derivation():
    # Events: (s0,a0,r=0 -> s1), (s1,a0,r=1 -> terminal). Uniform policies,
    # n_actions=1, gamma=0.5, lamda=1.0, lr=0.1, zero initial Q.
    res = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        n_states=2, n_actions=1, lamda=1.0, gamma=0.5, learning_rate=0.1,
    )
    # Event 0: frozen Q=0 -> G = 0 + 0.5 * (G1 - Q1) = 0.5.
    # Q(0,0) <- 0.1 * 0.5 = 0.05. Event 1: G = 1.0, Q(1,0) <- 0.1.
    assert res["td_targets"] == pytest.approx([0.5, 1.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.5, 1.0], abs=1e-12)
    _close(res["q_table"], [[0.05], [0.1]])
    assert res["target_policy_table"] == [[1.0], [1.0]]
    assert res["behavior_policy_table"] == [[1.0], [1.0]]


def test_three_step_chain_weights_trace_products():
    # Three one-action events r=[0,0,1], gamma=0.5, lamda=0.5 -> c=0.5.
    # Frozen Q=0. Event 0: G2=1; G1 = 0 + 0.5*0.5*(1-0)=0.25;
    # G0 = 0 + 0.5*0.5*(0.25-0)=0.0625.
    res = _rt(
        [30.0, 90.0, 150.0], [0, 1, 2], [0, 0, 0], [0.0, 0.0, 1.0],
        [1, 2, None], n_states=3, n_actions=1,
        lamda=0.5, gamma=0.5, learning_rate=0.1,
    )
    # Event 1 (Q frozen before its own update, after event 0's Q update):
    # Q(1,0) still 0, Q(2,0) still 0 -> G1 = 0.25, G2 = 1.0.
    assert res["td_targets"] == pytest.approx([0.0625, 0.25, 1.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.0625, 0.25, 1.0], abs=1e-12)
    _close(res["q_table"], [[0.00625], [0.025], [0.1]])


def test_lamda_zero_reduces_to_expected_sarsa():
    kwargs = dict(
        q_initial=[[0.1, 0.0], [0.3, 0.4]],
        policy=[[0.7, 0.3], [0.2, 0.8]],
        gamma=0.9, learning_rate=0.1,
    )
    events = dict(
        event_times=[30.0, 90.0, 150.0],
        states=[0, 1, 0], actions=[1, 0, 0],
        rewards=[1.0, 0.0, 0.5], next_states=[1, 0, None],
        n_states=2, n_actions=2, duration=300.0, dt=0.1,
    )
    rt = _rt(
        **events, lamda=0.0, target_policy=kwargs["policy"],
        q_initial=kwargs["q_initial"], gamma=kwargs["gamma"],
        learning_rate=kwargs["learning_rate"],
    )
    es = expected_sarsa_rpe(**events, **kwargs)
    assert rt["td_targets"] == pytest.approx(es["td_targets"], abs=1e-12)
    assert rt["deltas"] == pytest.approx(es["deltas"], abs=1e-12)
    _close(rt["q_table"], es["q_table"])
    _close(rt["q_values_before"], es["q_values_before"])
    _close(rt["q_values_after"], es["q_values_after"])


def test_gamma_zero_returns_immediate_reward():
    res = _rt(
        [30.0, 90.0], [0, 1], [0, 1], [0.7, -0.2], [1, None],
        gamma=0.0, lamda=0.9, q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    assert res["td_targets"] == pytest.approx([0.7, -0.2], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.6, -0.6], abs=1e-12)
    _close(res["q_table"], [[0.16, 0.2], [0.3, 0.34]])


def test_lamda_one_terminal_chain_is_monte_carlo_return():
    # On-policy deterministic: pi = mu = one-hot on the sampled action.
    res = _rt(
        [30.0, 90.0, 150.0], [0, 1, 2], [0, 0, 0], [1.0, 2.0, 3.0],
        [1, 2, None], n_states=3, n_actions=1,
        lamda=1.0, gamma=0.5, learning_rate=1.0,
    )
    # G0 = 1 + 0.5*2 + 0.25*3 = 2.75; G1 = 2 + 0.5*3 = 3.5; G2 = 3.0.
    assert res["td_targets"] == pytest.approx([2.75, 3.5, 3.0], abs=1e-12)
    # Q updates in the given order: Q(0) <- 2.75, Q(1) <- 3.5, Q(2) <- 3.0.
    _close(res["q_table"], [[2.75], [3.5], [3.0]])


# ---------------------------------------------------------------------------
# Off-policy corrections
# ---------------------------------------------------------------------------


def test_behavior_to_target_ratio_scales_trace():
    # Two-step chain; target pi = mu at s1 -> rho = 1 -> c = lamda.
    on = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        n_states=2, n_actions=1, lamda=0.5, gamma=0.5,
    )
    # G1 = 1.0; Q1 = 0; delta0 = 0 -> G0 = 0.5 * 0.5 * 1.0 = 0.25.
    assert on["td_targets"] == pytest.approx([0.25, 1.0], abs=1e-12)
    # Off-policy: behavior 0.8 vs target 0.4 at (s1, a0) -> rho = 0.5 ->
    # c = lamda * rho = 0.25 -> G0 = 0.5 * 0.25 * 1.0 = 0.125.
    off = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        n_states=2, n_actions=2,
        target_policy=[[0.5, 0.5], [0.4, 0.6]],
        behavior_policy=[[0.5, 0.5], [0.8, 0.2]],
        lamda=0.5, gamma=0.5,
    )
    assert off["td_targets"] == pytest.approx([0.125, 1.0], abs=1e-12)
    assert off["behavior_policy_table"] == [[0.5, 0.5], [0.8, 0.2]]
    assert off["target_policy_table"] == [[0.5, 0.5], [0.4, 0.6]]


def test_ratio_clamped_at_one_when_target_exceeds_behavior():
    # rho = pi/mu = 0.9/0.3 = 3 > 1 -> c = lamda * 1 = lamda (no boost).
    res = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        n_states=2, n_actions=2,
        target_policy=[[0.5, 0.5], [0.9, 0.1]],
        behavior_policy=[[0.5, 0.5], [0.3, 0.7]],
        lamda=0.5, gamma=0.5, q_initial=[[0.0, 0.0], [0.4, 0.2]],
    )
    # At s1: V = 0.9*0.4 + 0.1*0.2 = 0.38; delta0 = 0.5*0.38 = 0.19.
    # G1 = 1.0; G0 = Q0 + delta0 + 0.5*0.5*(1.0 - Q(s1,a0)=0.4)
    #     = 0.19 + 0.25*0.6 = 0.34.
    assert res["td_targets"][0] == pytest.approx(0.34, abs=1e-12)
    assert res["td_targets"][1] == pytest.approx(1.0, abs=1e-12)


def test_zero_target_probability_zeroes_trace():
    res = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        n_states=2, n_actions=2,
        target_policy=[[0.5, 0.5], [0.0, 1.0]],
        behavior_policy=[[0.5, 0.5], [0.5, 0.5]],
        lamda=1.0, gamma=0.5, q_initial=[[0.0, 0.0], [0.4, 0.2]],
    )
    # rho at (s1, a0) = 0 -> c = 0 -> G0 = Q0 + delta0 = 0.5*V(s1)=0.1.
    assert res["td_targets"][0] == pytest.approx(0.1, abs=1e-12)


def test_off_policy_return_matches_reference_on_random_chain():
    rng = np.random.default_rng(7)
    n_states, n_actions, n_events = 4, 3, 9
    states, actions, next_states = [], [], []
    for t in range(n_events):
        s = int(rng.integers(0, n_states))
        a = int(rng.integers(0, n_actions))
        states.append(s)
        actions.append(a)
        ns = None if t == n_events - 1 else int(rng.integers(0, n_states))
        next_states.append(ns)
    rewards = rng.normal(size=n_events)
    target = rng.uniform(0.05, 1.0, size=(n_states, n_actions))
    target /= target.sum(axis=1, keepdims=True)
    behavior = rng.uniform(0.05, 1.0, size=(n_states, n_actions))
    behavior /= behavior.sum(axis=1, keepdims=True)
    q0 = rng.normal(size=(n_states, n_actions))
    times = np.arange(n_events, dtype=float) * 10.0
    res = _rt(
        times, states, actions, rewards, next_states,
        n_states=n_states, n_actions=n_actions, duration=200.0, dt=0.1,
        lamda=0.6, gamma=0.8, learning_rate=0.1, q_initial=q0,
        target_policy=target, behavior_policy=behavior,
    )
    (
        q, deltas, targets, before, after
    ) = _reference(
        q0, states, actions, rewards, next_states, target, behavior,
        0.8, 0.6, 0.1,
    )
    assert res["td_targets"] == pytest.approx(targets, abs=1e-12)
    assert res["deltas"] == pytest.approx(deltas, abs=1e-12)
    _close(res["q_table"], q)
    assert res["q_values_before"] == pytest.approx(before, abs=1e-12)
    assert res["q_values_after"] == pytest.approx(after, abs=1e-12)
    assert set(res) == EXPECTED_KEYS


# ---------------------------------------------------------------------------
# Episodes and terminal handling
# ---------------------------------------------------------------------------


def test_terminal_next_state_separates_episodes():
    res = _rt(
        [30.0, 90.0, 150.0, 210.0], [0, 1, 2, 2], [0, 0, 0, 0],
        [0.0, 1.0, 5.0, 7.0], [1, None, None, None],
        n_states=3, n_actions=1, lamda=0.5, gamma=0.5, learning_rate=0.1,
    )
    # Episode 1 events 0-1: G0=0.25, G1=1.0. Episode 2 event 2 is terminal:
    # G2=5.0. Episode 3 event 3: G3=7.0.
    assert res["td_targets"] == pytest.approx([0.25, 1.0, 5.0, 7.0], abs=1e-12)
    # Event 3 reuses s2 whose Q(2,0) was updated to 0.5 by event 2:
    # delta3 = 7.0 - 0.5 = 6.5 -> Q(2,0) = 0.5 + 0.65 = 1.15.
    _close(res["q_table"], [[0.025], [0.1], [1.15]])


def test_episode_end_of_list_closes_trace():
    # No terminal marker: the trace window stops at the last event.
    res = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, 0],
        n_states=2, n_actions=1, lamda=0.5, gamma=0.25,
    )
    # Event 0: frozen Q=0 -> G1 = 1.0 and G0 = 0.25*0.5*1.0 = 0.125;
    # Q(0,0) <- 0.0125. Event 1 then bootstraps from the updated value:
    # G1 = 1.0 + 0.25 * Q(0,0) = 1.003125.
    assert res["td_targets"] == pytest.approx([0.125, 1.003125], abs=1e-12)
    _close(res["q_table"], [[0.0125], [0.1003125]])


def test_later_events_use_updated_q_table():
    # Q(s1,a0) starts at 0.4 and is updated by event 1 before event 0's
    # target is computed; event 0 sees the *pre-update* value 0.4, while
    # event 1's own target is based on the table after event 0's update.
    res = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        n_states=2, n_actions=1, lamda=1.0, gamma=0.5, learning_rate=0.5,
        q_initial=[[0.0], [0.4]],
    )
    # Event 0: Q0=0, Q(s1,a0)=0.4, V(s1)=0.4 -> delta0=0.5*0.4=0.2;
    # G0 = 0 + 0.2 + 0.5*(1.0 - 0.4) = 0.5; Q(0,0) <- 0.25.
    assert res["td_targets"][0] == pytest.approx(0.5, abs=1e-12)
    # Event 1: Q(1,0) still 0.4 (event 0 only touched Q(0,0)) -> delta1=0.6.
    assert res["td_targets"][1] == pytest.approx(1.0, abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0, 0.4], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.25, 0.7], abs=1e-12)


def test_episode_that_starts_after_terminal_ignores_earlier_events():
    res = _rt(
        [30.0, 90.0, 150.0], [0, 1, 0], [0, 0, 0],
        [0.0, 0.0, 2.0], [None, 1, None],
        n_states=2, n_actions=1, lamda=1.0, gamma=0.5, learning_rate=0.1,
    )
    # next_states[0] is None -> episode {0} is terminal on its own:
    # G0 = 0. Event 1 opens a new episode {1, 2}: G2 = 2.0 and
    # G1 = 0 + 0.5 * 1.0 * (2.0 - 0) = 1.0; the earlier episode never leaks in.
    assert res["td_targets"] == pytest.approx([0.0, 1.0, 2.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.0, 1.0, 2.0], abs=1e-12)


# ---------------------------------------------------------------------------
# Dopamine delta mapping
# ---------------------------------------------------------------------------


def test_step_level_dopamine_mapping_bins_events():
    res = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        n_states=2, n_actions=1, duration=120.0, dt=0.1,
        lamda=1.0, gamma=0.5, learning_rate=0.1,
    )
    assert res["event_steps"] == [300, 900]
    assert res["dopamine_deltas"].shape == (1200,)
    assert res["dopamine_deltas"][300] == pytest.approx(0.5, abs=1e-12)
    assert res["dopamine_deltas"][900] == pytest.approx(1.0, abs=1e-12)
    assert np.count_nonzero(res["dopamine_deltas"]) == 2


def test_two_events_on_same_step_accumulate():
    res = _rt(
        [30.0, 30.0], [0, 0], [0, 1], [1.0, 2.0], [None, None],
        duration=120.0, dt=0.1, learning_rate=0.1,
    )
    assert res["event_steps"] == [300, 300]
    assert res["dopamine_deltas"][300] == pytest.approx(3.0, abs=1e-12)


def test_histories_consistent():
    res = _rt(
        [30.0, 90.0, 150.0], [0, 1, 0], [0, 0, 0], [0.5, 0.0, 1.0],
        [1, None, 1], n_states=2, n_actions=1, lamda=0.5, gamma=0.5,
        learning_rate=0.1,
    )
    after = np.asarray(res["q_values_after"])
    before = np.asarray(res["q_values_before"])
    assert after == pytest.approx(before + 0.1 * np.asarray(res["deltas"]), abs=1e-12)
    # The final table entry for the last visited (s, a) equals its last update.
    last_s = res["states"][-1]
    last_a = res["actions"][-1]
    assert res["q_table"][last_s][last_a] == pytest.approx(after[-1], abs=1e-12)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_keys_and_metadata():
    res = _rt(
        [30.0, 90.0], [0, 1], [0, 1], [0.0, 1.0], [1, None],
        n_states=2, n_actions=2, duration=150.0, dt=0.1,
        lamda=0.4, gamma=0.7, learning_rate=0.2,
    )
    assert set(res) == EXPECTED_KEYS
    assert res["n_states"] == 2
    assert res["n_actions"] == 2
    assert res["duration"] == pytest.approx(150.0)
    assert res["dt"] == pytest.approx(0.1)
    assert res["gamma"] == pytest.approx(0.7)
    assert res["lamda"] == pytest.approx(0.4)
    assert res["learning_rate"] == pytest.approx(0.2)


def test_empty_events_return_zero_outputs():
    res = _rt([], [], [], [], [], duration=100.0, dt=0.1)
    assert res["deltas"] == []
    assert res["td_targets"] == []
    assert np.count_nonzero(res["dopamine_deltas"]) == 0
    assert res["q_table"] == [[0.0, 0.0], [0.0, 0.0]]


@pytest.mark.parametrize(
    "bad_lamda",
    [-0.1, 1.1, float("nan"), float("inf"), True, "0.5", None, [0.5]],
)
def test_invalid_lamda_rejected(bad_lamda):
    with pytest.raises(ValueError, match="lamda"):
        _rt([0.0], [0], [0], [1.0], [None], lamda=bad_lamda)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_invalid_gamma_rejected(bad):
    with pytest.raises(ValueError, match="gamma"):
        _rt([0.0], [0], [0], [1.0], [None], gamma=bad)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_invalid_learning_rate_rejected(bad):
    with pytest.raises(ValueError, match="learning_rate"):
        _rt([0.0], [0], [0], [1.0], [None], learning_rate=bad)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2", None, [2]])
def test_invalid_n_actions_rejected(bad):
    with pytest.raises(ValueError, match="n_actions"):
        _rt([0.0], [0], [0], [1.0], [None], n_actions=bad)


@pytest.mark.parametrize(
    "bad_actions", [[2], [-1], [0.5], [True], ["0"], [None]]
)
def test_invalid_actions_rejected(bad_actions):
    with pytest.raises(ValueError, match="actions"):
        _rt([0.0], [0], bad_actions, [1.0], [None])


def test_actions_length_mismatch_rejected():
    with pytest.raises(ValueError, match="actions"):
        _rt([0.0, 50.0], [0, 1], [0], [1.0, 0.0], [1, None])


def test_actions_not_sequence_rejected():
    with pytest.raises(ValueError, match="actions"):
        _rt([0.0], [0], 0, [1.0], [None])


def test_invalid_q_initial_rejected():
    with pytest.raises(ValueError):
        _rt([0.0], [0], [0], [1.0], [None], q_initial=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        _rt([0.0], [0], [0], [1.0], [None], q_initial=float("nan"))
    with pytest.raises(ValueError):
        _rt([0.0], [0], [0], [1.0], [None], q_initial="x")


@pytest.mark.parametrize(
    "q_initial",
    [0.5, [0.1, 0.2, 0.3, 0.4], [[0.1, 0.2], [0.3, 0.4]],
     np.zeros((2, 2))],
)
def test_valid_q_initial_forms_accepted(q_initial):
    res = _rt([0.0], [0], [0], [1.0], [None], q_initial=q_initial)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)


@pytest.mark.parametrize(
    "bad_policy",
    [
        [[0.5, 0.5]],               # wrong n_states
        [[0.5, 0.6], [0.5, 0.5]],   # row does not sum to 1
        [[-0.1, 1.1], [0.5, 0.5]],  # negative
        [[float("nan"), 0.5], [0.5, 0.5]],
        [0.5, 0.5],
        "uniform",
        [[True, False], [False, True]],
    ],
)
def test_invalid_target_policy_rejected(bad_policy):
    with pytest.raises(ValueError, match="target_policy"):
        _rt(
            [0.0], [0], [0], [1.0], [None], n_states=2, n_actions=2,
            target_policy=bad_policy,
        )


@pytest.mark.parametrize(
    "bad_policy",
    [
        [[0.5, 0.5]],
        [[0.5, 0.6], [0.5, 0.5]],
        [[-0.1, 1.1], [0.5, 0.5]],
        [[float("nan"), 0.5], [0.5, 0.5]],
    ],
)
def test_invalid_behavior_policy_rejected(bad_policy):
    with pytest.raises(ValueError, match="behavior_policy"):
        _rt(
            [0.0], [0], [0], [1.0], [None], n_states=2, n_actions=2,
            behavior_policy=bad_policy,
        )


def test_behavior_policy_must_be_positive_on_visited_pair():
    with pytest.raises(ValueError, match="behavior_policy must be positive"):
        _rt(
            [0.0], [0], [0], [1.0], [None], n_states=2, n_actions=2,
            behavior_policy=[[0.0, 1.0], [0.5, 0.5]],
        )
    # A zero entry on an unvisited pair is fine.
    res = _rt(
        [0.0], [1], [1], [1.0], [None], n_states=2, n_actions=2,
        behavior_policy=[[0.0, 1.0], [0.5, 0.5]],
    )
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)


def test_integer_valued_floats_and_numpy_ints_accepted():
    res = _rt(
        [np.float64(0.0)], [np.float64(0.0)], [np.int64(0)], [1.0],
        [np.int64(1)], n_states=2, n_actions=2, q_initial=[[0.0, 0.0], [0.4, 0.2]],
    )
    assert res["td_targets"] == pytest.approx([1.0 + 0.9 * 0.3], abs=1e-12)
    assert res["states"] == [0]
    assert res["actions"] == [0]
    assert res["next_states"] == [1]


def test_tuple_and_numpy_sequences_accepted():
    res = _rt(
        (0.0, 50.0), np.array([0, 1]), np.array([0, 1]),
        np.array([1.0, 0.5]), [None, None], n_states=2, n_actions=2,
        duration=150.0,
    )
    assert res["deltas"] == pytest.approx([1.0, 0.5], abs=1e-12)
    assert res["actions"] == [0, 1]


# ---------------------------------------------------------------------------
# Dopamine deltas driving the spiking STDP simulator
# ---------------------------------------------------------------------------


def _zero_signal():
    return _rt(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None],
        learning_rate=0.5, duration=150.0,
    )


def _positive_signal(reward=0.02):
    return _rt(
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
    signal = _rt(
        [50.0], [0], [0], [-0.02], [None],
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
        return _rt(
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
    return _rt(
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


def test_conductance_stdp_accepts_retrace_deltas():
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
