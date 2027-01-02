"""Tests for tabular actor-critic with eligibility traces and its dopamine deltas."""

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
    actor_critic_lambda_rpe,
    actor_critic_rpe,
    td_lambda_rpe,
)

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)

EXPECTED_KEYS = {
    "event_times", "event_steps", "states", "actions", "next_states",
    "rewards", "deltas", "td_targets", "values_before", "values_after",
    "value_table", "dopamine_deltas", "action_probs", "policy_before",
    "policy_after", "policy_table", "preference_table", "value_trace_table",
    "actor_trace_table", "n_states", "n_actions", "duration", "dt", "gamma",
    "lamda", "actor_lr", "critic_lr", "value_initial", "preference_initial",
}


def _softmax(values):
    values = np.asarray(values, dtype=float)
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _close(actual, expected, atol=1e-12):
    assert np.allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=0.0,
        atol=atol,
    )


def _acl(
    event_times, states, actions, rewards, next_states,
    n_states=2, n_actions=2, duration=300.0, dt=0.1, **kwargs,
):
    return actor_critic_lambda_rpe(
        event_times, states, actions, rewards, next_states,
        n_states, n_actions, duration, dt, **kwargs,
    )


def _ref(
    event_times, states, actions, rewards, next_states,
    n_states=2, n_actions=2, duration=300.0, dt=0.1, *,
    gamma=0.9, lamda=0.9, actor_lr=0.1, critic_lr=0.1,
    value_initial=0.0, preference_initial=0.0,
):
    V = np.full(n_states, float(value_initial))
    H = np.full((n_states, n_actions), float(preference_initial))
    ev = np.zeros(n_states)
    eh = np.zeros((n_states, n_actions))
    deltas = []
    after = []
    for s, a, r, sn in zip(states, actions, rewards, next_states):
        pi = _softmax(H[s])
        target = r + (0.0 if sn is None else gamma * V[sn])
        d = target - V[s]
        grad = -pi.copy()
        grad[a] += 1.0
        ev[s] += 1.0
        eh[s, :] += grad
        H = H + actor_lr * d * eh
        V = V + critic_lr * d * ev
        deltas.append(float(d))
        after.append(float(V[s]))
        if sn is None:
            ev[:] = 0.0
            eh[:, :] = 0.0
        else:
            ev *= gamma * lamda
            eh *= gamma * lamda
    return dict(
        deltas=deltas,
        values_after=after,
        value_table=[float(v) for v in V],
        preference_table=[[float(v) for v in row] for row in H],
        value_trace_table=[float(v) for v in ev],
        actor_trace_table=[[float(v) for v in row] for row in eh],
    )


# ---------------------------------------------------------------------------
# Hand-derived update rules
# ---------------------------------------------------------------------------


def test_single_terminal_event_hand_derivation():
    res = _acl([50.0], [0], [1], [1.0], [None])
    _close(res["deltas"], [1.0])
    _close(res["td_targets"], [1.0])
    _close(res["values_before"], [0.0])
    _close(res["values_after"], [0.1])
    _close(res["value_table"], [0.1, 0.0])
    _close(res["action_probs"], [0.5])
    _close(res["policy_before"][0], [0.5, 0.5])
    _close(res["policy_after"][0], _softmax([-0.05, 0.05]))
    _close(res["preference_table"], [[-0.05, 0.05], [0.0, 0.0]])
    _close(res["value_trace_table"], [0.0, 0.0])
    _close(res["actor_trace_table"], [[0.0, 0.0], [0.0, 0.0]])
    assert res["event_steps"] == [500]
    assert len(res["dopamine_deltas"]) == 3000
    assert res["dopamine_deltas"][500] == pytest.approx(1.0, abs=1e-12)
    assert np.count_nonzero(res["dopamine_deltas"]) == 1


def test_single_nonterminal_event_leaves_decayed_traces():
    res = _acl([50.0], [0], [1], [1.0], [1], gamma=0.9, lamda=0.9)
    _close(res["deltas"], [1.0])
    _close(res["values_after"], [0.1])
    _close(res["value_trace_table"], [0.81, 0.0])
    _close(res["actor_trace_table"], [[-0.405, 0.405], [0.0, 0.0]])


def test_two_event_chain_hand_derivation():
    res = _acl(
        [50.0, 100.0], [0, 0], [0, 1], [1.0, 0.0], [1, 0],
        gamma=0.9, lamda=0.9,
    )
    # event 1: delta 1.0; V0 = 0.1; prefs0 = [0.05, -0.05];
    # traces decay by 0.81: ev = [0.81, 0], eh[0] = [0.405, -0.405]
    # event 2: pi(0) = softmax([0.05, -0.05]); target = 0.9*0.1 = 0.09;
    # delta = 0.09 - 0.1 = -0.01
    assert res["deltas"][0] == pytest.approx(1.0, abs=1e-12)
    assert res["deltas"][1] == pytest.approx(-0.01, abs=1e-12)
    _close(res["values_after"], [0.1, 0.09819])
    pi0 = _softmax([0.05, -0.05])
    grad = np.array([0.0, 1.0]) - pi0
    eh2 = np.array([0.405, -0.405]) + grad
    expected_prefs = np.array([0.05, -0.05]) + 0.1 * (-0.01) * eh2
    _close(res["preference_table"][0], expected_prefs)
    _close(res["policy_before"][1], pi0)
    _close(res["policy_after"][1], _softmax(expected_prefs))
    _close(res["value_trace_table"], [0.81 * (0.81 + 1.0), 0.0])
    _close(res["actor_trace_table"][0], 0.81 * eh2)


def test_preference_initial_changes_policy_before_and_after():
    res = _acl(
        [50.0], [0], [0], [1.0], [None],
        actor_lr=0.5, critic_lr=0.0,
        preference_initial=[[0.0, 1.0], [0.0, 0.0]],
    )
    pi0 = _softmax([0.0, 1.0])
    _close(res["policy_before"][0], pi0)
    _close(res["action_probs"], [pi0[0]])
    updated = [0.0 + 0.5 * (1 - pi0[0]), 1.0 + 0.5 * (0 - pi0[1])]
    _close(res["policy_after"][0], _softmax(updated))
    _close(res["policy_table"][1], [0.5, 0.5])


def test_policy_row_is_softmax_of_preference():
    res = _acl(
        [50.0], [1], [0], [0.5], [None], n_states=2, n_actions=3,
        preference_initial=[0.0, 1.0, 2.0, -1.0, 0.5, 0.25],
        actor_lr=0.2, critic_lr=0.0,
    )
    _close(res["policy_before"][0], _softmax([-1.0, 0.5, 0.25]))


def test_delta_uses_pre_update_values_and_policy():
    res = _acl(
        [50.0, 100.0], [0, 0], [0, 0], [1.0, 0.0], [0, 1],
        actor_lr=0.5, critic_lr=0.1, lamda=0.0,
    )
    # event 1: delta = 1; V0 = 0.1; prefs0 = [0.25, -0.25]
    # event 2: target = 0.9*V1(=0); delta = 0 - 0.1 = -0.1
    _close(res["deltas"], [1.0, -0.1])
    _close(res["values_before"], [0.0, 0.1])
    _close(res["policy_before"][1], _softmax([0.25, -0.25]))


def test_gamma_zero_uses_immediate_reward():
    res = _acl(
        [50.0, 100.0], [0, 0], [0, 1], [1.0, -0.5], [1, None],
        gamma=0.0, lamda=0.0,
    )
    ref = actor_critic_rpe(
        [50.0, 100.0], [0, 0], [0, 1], [1.0, -0.5], [1, None], 2, 2, 300.0, 0.1,
        gamma=0.0,
    )
    _close(res["td_targets"], [1.0, -0.5])
    _close(res["deltas"], ref["deltas"])
    _close(res["value_table"], ref["value_table"])
    _close(res["preference_table"], ref["preference_table"])


@pytest.mark.parametrize("gamma,lamda", [(0.0, 0.0), (0.5, 0.5), (0.9, 0.9), (1.0, 1.0)])
def test_lamda_zero_matches_actor_critic(gamma, lamda):
    args = (
        [50.0, 100.0, 150.0], [0, 1, 0], [1, 0, 1], [1.0, 0.0, 0.5], [1, 0, None],
    )
    res = _acl(*args, gamma=gamma, lamda=0.0)
    ref = actor_critic_rpe(*args, 2, 2, 300.0, 0.1, gamma=gamma)
    for key in (
        "deltas", "td_targets", "values_before", "values_after", "value_table",
        "action_probs", "policy_before", "policy_after", "policy_table",
        "preference_table", "dopamine_deltas",
    ):
        _close(res[key], ref[key])


def test_actor_lr_zero_keeps_policy():
    res = _acl(
        [50.0, 100.0], [0, 0], [0, 1], [1.0, 0.0], [1, None],
        actor_lr=0.0, lamda=0.9, critic_lr=0.1,
        preference_initial=[[0.1, 0.2], [0.0, 0.0]],
    )
    _close(res["preference_table"], [[0.1, 0.2], [0.0, 0.0]])
    assert res["values_after"][0] != 0.0


def test_critic_lr_zero_keeps_values():
    res = _acl(
        [50.0, 100.0], [0, 1], [0, 1], [1.0, 0.0], [1, None],
        critic_lr=0.0, lamda=0.9, actor_lr=0.1,
    )
    _close(res["value_table"], [0.0, 0.0])
    _close(res["deltas"], [1.0, 0.0])
    assert not np.allclose(res["preference_table"], 0.0)


def test_both_rates_zero_deltas_are_immediate_errors():
    res = _acl(
        [50.0, 100.0], [0, 1], [0, 0], [1.0, -1.0], [1, None],
        actor_lr=0.0, critic_lr=0.0, lamda=0.9,
    )
    _close(res["deltas"], [1.0, -1.0])
    _close(res["value_table"], [0.0, 0.0])


def test_value_only_actor_lr_zero_matches_td_lambda():
    args = (
        [50.0, 100.0, 150.0], [0, 1, 0], [0, 1, 0], [1.0, 0.0, 0.5], [1, 0, 1],
    )
    res = _acl(*args, actor_lr=0.0, lamda=0.9, critic_lr=0.1)
    ref = td_lambda_rpe(args[0], args[1], args[3], args[4], 2, 300.0, 0.1, lamda=0.9)
    for key in ("deltas", "td_targets", "value_table", "values_before", "values_after"):
        _close(res[key], ref[key])


def test_lamda_one_accumulates_traces():
    res = _acl(
        [10.0, 20.0, 30.0], [0, 0, 0], [0, 0, 0], [0.0, 0.0, 1.0], [0, 0, None],
        gamma=1.0, lamda=1.0, critic_lr=0.1, actor_lr=0.0,
    )
    # traces are 1, 2, 3 on the three events; only the last delta is 1
    _close(res["deltas"], [0.0, 0.0, 1.0])
    _close(res["value_table"], [0.3, 0.0])
    _close(res["value_trace_table"], [0.0, 0.0])


def test_decay_factors_accumulate():
    res = _acl(
        [10.0, 20.0], [0, 1], [0, 1], [1.0, 0.0], [1, 0],
        gamma=0.5, lamda=0.5, critic_lr=1.0, actor_lr=0.0,
    )
    # event 1: V0 = 1; traces decayed -> ev = [0.25, 0]
    # event 2: target = 0.5*V0 = 0.5; delta = 0.5; V updated by ev=[0.25, 1]
    _close(res["deltas"], [1.0, 0.5])
    _close(res["value_table"], [1.125, 0.5])


def test_terminal_event_does_not_bootstrap():
    res = _acl(
        [50.0], [0], [0], [1.0], [None], critic_lr=0.1, gamma=0.9,
        value_initial=[0.4, 0.7],
    )
    _close(res["td_targets"], [1.0])
    _close(res["deltas"], [0.6])
    _close(res["values_after"], [0.46])


def test_nonterminal_event_bootstraps_next_state_value():
    res = _acl(
        [50.0], [0], [0], [1.0], [1], gamma=0.9, lamda=0.0,
        value_initial=[0.4, 0.7],
    )
    _close(res["td_targets"], [1.0 + 0.9 * 0.7])
    _close(res["deltas"], [1.63 - 0.4])
    _close(res["values_after"], [0.4 + 0.1 * 1.23])
    _close(res["value_table"], [0.4 + 0.1 * 1.23, 0.7])


def test_terminal_reset_traces_between_episodes():
    res = _acl(
        [10.0, 20.0, 30.0], [0, 0, 1], [0, 1, 1], [1.0, 0.0, 1.0],
        [None, 0, None], gamma=0.9, lamda=0.9, critic_lr=0.1, actor_lr=0.0,
    )
    # event 1 terminal: V0 = 0.1, traces reset
    # event 2 nonterminal at state 0: target = 0.9*V0 = 0.09; delta = -0.01
    # event 3 terminal at state 1: delta = 1.0; V1 = 0.1
    _close(res["deltas"], [1.0, -0.01, 1.0])
    _close(res["values_before"], [0.0, 0.1, 0.0])
    _close(res["value_trace_table"], [0.0, 0.0])
    _close(res["actor_trace_table"], [[0.0, 0.0], [0.0, 0.0]])


def test_episode_boundary_does_not_leak_into_next_episode():
    # two identical single-terminal episodes at state 0 (different actions)
    res = _acl(
        [10.0, 20.0], [0, 0], [0, 1], [1.0, 1.0], [None, None],
        gamma=0.9, lamda=0.9, critic_lr=0.1, actor_lr=0.1,
    )
    assert res["deltas"][0] == pytest.approx(1.0, abs=1e-12)
    assert res["deltas"][1] == pytest.approx(0.9, abs=1e-12)
    _close(res["value_table"], [0.19, 0.0])
    # actor traces from episode 1 are cleared before episode 2
    # event 2's grad only: pi after event 1 = softmax([0.05, -0.05])
    pi_after_1 = _softmax([0.05, -0.05])
    assert res["policy_before"][1] == pytest.approx(pi_after_1, abs=1e-12)
    expected_row = np.array([0.05, -0.05])
    grad = np.array([0.0, 1.0]) - pi_after_1
    expected_row = expected_row + 0.1 * 0.9 * grad
    _close(res["preference_table"][0], expected_row)


def test_later_events_use_updated_values_and_preferences():
    res = _acl(
        [10.0, 20.0], [0, 0], [0, 1], [0.0, 1.0], [0, None],
        gamma=0.9, lamda=0.0, critic_lr=0.5, actor_lr=0.5,
    )
    # event 1: delta = 0 => nothing changes
    _close(res["values_before"], [0.0, 0.0])
    assert res["deltas"][0] == 0.0
    assert res["deltas"][1] == pytest.approx(1.0, abs=1e-12)
    _close(res["policy_before"][1], [0.5, 0.5])
    _close(res["value_table"], [0.5, 0.0])


def test_action_probs_equal_chosen_probability():
    res = _acl(
        [10.0, 20.0, 30.0], [0, 1, 0], [0, 1, 1], [1.0, 0.0, 0.5], [1, 0, None],
        actor_lr=0.3, critic_lr=0.2, lamda=0.5,
        preference_initial=[[0.2, -0.1], [-0.3, 0.4]],
    )
    for i, a in enumerate([0, 1, 1]):
        assert res["action_probs"][i] == pytest.approx(res["policy_before"][i][a], abs=1e-12)
        assert sum(res["policy_before"][i]) == pytest.approx(1.0, abs=1e-12)


def test_policy_after_is_softmax_of_updated_row():
    res = _acl(
        [10.0, 20.0], [0, 0], [0, 1], [1.0, 0.5], [1, None],
        actor_lr=0.4, critic_lr=0.2, lamda=0.7,
    )
    _close(res["policy_after"][1], _softmax(res["preference_table"][0]))
    # second event updates the same row further
    assert not np.allclose(res["policy_after"][1], res["policy_after"][0])


def test_policy_table_rows_sum_to_one_and_are_finite():
    res = _acl(
        [10.0, 20.0], [0, 1], [0, 1], [1.0, -0.5], [1, None],
        n_states=3, n_actions=4, actor_lr=0.5, critic_lr=0.5, lamda=0.5,
        preference_initial=[[0.1, -0.2, 0.3, 0.0], [0.5, 0.5, -0.5, -0.5], [0.0, 0.0, 0.0, 0.0]],
    )
    for row in res["policy_table"]:
        assert np.all(np.isfinite(row))
        assert sum(row) == pytest.approx(1.0, abs=1e-12)
        assert all(p >= 0.0 for p in row)


def test_metadata_fields():
    res = _acl(
        [10.0], [0], [0], [1.0], [None],
        actor_lr=0.3, critic_lr=0.4, lamda=0.6, gamma=0.8,
        value_initial=0.5, preference_initial=0.2,
    )
    assert res["n_states"] == 2
    assert res["n_actions"] == 2
    assert res["duration"] == pytest.approx(300.0)
    assert res["dt"] == pytest.approx(0.1)
    assert res["gamma"] == pytest.approx(0.8)
    assert res["lamda"] == pytest.approx(0.6)
    assert res["actor_lr"] == pytest.approx(0.3)
    assert res["critic_lr"] == pytest.approx(0.4)
    assert res["value_initial"] == pytest.approx(0.5)
    assert res["preference_initial"] == pytest.approx(0.2)


def test_lamda_default_is_point_nine():
    args = ([10.0], [0], [0], [1.0], [None])
    default = _acl(*args)
    explicit = _acl(*args, lamda=0.9)
    assert default["lamda"] == pytest.approx(0.9)
    for key in ("deltas", "value_table", "preference_table", "value_trace_table"):
        _close(default[key], explicit[key])


# ---------------------------------------------------------------------------
# Trace decay / episode bookkeeping behaviour
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lamda", [0.0, 0.3, 0.9, 1.0])
def test_larger_lamda_keeps_larger_traces(lamda):
    res = _acl(
        [10.0, 20.0], [0, 1], [0, 1], [1.0, 0.0], [1, 0],
        gamma=0.5, lamda=lamda, critic_lr=0.0,
    )
    decay = 0.5 * lamda
    # after both nonterminal events: state 0 trace decayed twice,
    # state 1 trace decayed once
    assert res["value_trace_table"][0] == pytest.approx(decay * decay, abs=1e-12)
    assert res["value_trace_table"][1] == pytest.approx(decay, abs=1e-12)


def test_episode_start_after_terminal_ignores_earlier_events():
    res = _acl(
        [10.0, 20.0], [1, 1], [0, 0], [2.0, 0.5], [None, None],
        lamda=0.9, actor_lr=0.2, critic_lr=0.2,
    )
    # event 1 terminal: delta 2.0, V1 = 0.4, traces reset.
    # event 2 terminal at the same state: target 0.5, delta 0.1,
    # V1 = 0.4 + 0.2*0.1 = 0.42 (trace after reset is 1, not 1+decay).
    _close(res["deltas"], [2.0, 0.1])
    _close(res["values_after"], [0.4, 0.42])
    _close(res["value_trace_table"], [0.0, 0.0])


def test_traces_not_reset_without_terminal():
    res = _acl(
        [10.0, 20.0], [0, 1], [0, 1], [1.0, 0.0], [1, 0],
        gamma=0.9, lamda=0.9, critic_lr=0.0, actor_lr=0.0,
    )
    assert res["value_trace_table"][0] > 0.0
    assert res["value_trace_table"][1] > 0.0
    assert np.any(res["actor_trace_table"] != 0.0)


def test_trace_decay_applies_to_actor_traces():
    res = _acl(
        [10.0, 20.0], [0, 1], [0, 1], [1.0, 0.0], [1, 0],
        gamma=0.5, lamda=0.4, critic_lr=0.0, actor_lr=0.0,
    )
    decay = 0.2
    # event 1 at state 0, action 0: grad = [0.5, -0.5]
    assert res["actor_trace_table"][0] == pytest.approx(
        [decay * decay * 0.5, decay * decay * -0.5], abs=1e-12
    )
    # event 2 at state 1, action 1: grad = [-0.5, 0.5], then decayed by 0.2
    assert res["actor_trace_table"][1] == pytest.approx(
        [decay * -0.5, decay * 0.5], abs=1e-12
    )


def test_terminal_traces_zero_but_other_states_traces_cleared():
    res = _acl(
        [10.0, 20.0], [0, 1], [0, 1], [1.0, 1.0], [1, None],
        gamma=0.9, lamda=0.9, critic_lr=0.0, actor_lr=0.0,
    )
    _close(res["value_trace_table"], [0.0, 0.0])
    _close(res["actor_trace_table"], [[0.0, 0.0], [0.0, 0.0]])


# ---------------------------------------------------------------------------
# Step-level dopamine output
# ---------------------------------------------------------------------------


def test_step_level_dopamine_mapping_bins_events():
    res = _acl(
        [50.0, 100.0], [0, 1], [0, 1], [1.0, -1.0], [1, None],
        n_states=2, n_actions=2, duration=300.0, dt=0.1, lamda=0.5,
    )
    assert res["event_steps"] == [500, 1000]
    assert len(res["dopamine_deltas"]) == 3000
    assert res["dopamine_deltas"][500] == pytest.approx(res["deltas"][0], abs=1e-12)
    assert res["dopamine_deltas"][1000] == pytest.approx(res["deltas"][1], abs=1e-12)
    assert res["dopamine_deltas"].sum() == pytest.approx(sum(res["deltas"]), abs=1e-12)


def test_two_events_on_same_step_accumulate():
    res = _acl(
        [50.0, 50.0], [0, 1], [0, 1], [1.0, -0.5], [1, None],
        duration=100.0, dt=1.0, gamma=0.0, lamda=0.0,
    )
    assert res["event_steps"] == [50, 50]
    assert res["dopamine_deltas"][50] == pytest.approx(
        res["deltas"][0] + res["deltas"][1], abs=1e-12
    )
    assert np.count_nonzero(res["dopamine_deltas"]) == 1


def test_step_mapping_rounds_and_clips():
    res = _acl(
        [9.0, 9.4], [0, 0], [0, 0], [1.0, 0.0], [None, None],
        duration=10.0, dt=1.0, lamda=0.0,
    )
    # 9.0/1.0 = 9, 9.4/1.0 = 9.4 -> round to 9 (np.rint)
    assert res["event_steps"] == [9, 9]


# ---------------------------------------------------------------------------
# Reference cross-check on random trajectories
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lamda,gamma", [(0.0, 0.9), (0.5, 0.9), (0.9, 0.9), (1.0, 0.8), (0.7, 0.0)])
def test_matches_reference_implementation(lamda, gamma):
    rng = np.random.default_rng(7)
    n = 12
    states = [int(v) for v in rng.integers(0, 3, size=n)]
    actions = [int(v) for v in rng.integers(0, 3, size=n)]
    rewards = [float(v) for v in rng.normal(0.0, 1.0, size=n)]
    next_states = [int(v) for v in rng.integers(0, 3, size=n)]
    next_states[-1] = None
    next_states[5] = None
    res_scalar = actor_critic_lambda_rpe(
        [10.0 * (i + 1) for i in range(n)], states, actions, rewards, next_states,
        3, 3, 200.0, 0.1, gamma=gamma, lamda=lamda, actor_lr=0.2, critic_lr=0.15,
    )
    ref_scalar = _ref(
        [10.0 * (i + 1) for i in range(n)], states, actions, rewards, next_states,
        3, 3, 200.0, 0.1, gamma=gamma, lamda=lamda, actor_lr=0.2, critic_lr=0.15,
    )
    _close(res_scalar["deltas"], ref_scalar["deltas"])
    _close(res_scalar["value_table"], ref_scalar["value_table"])
    _close(res_scalar["preference_table"], ref_scalar["preference_table"])
    _close(res_scalar["value_trace_table"], ref_scalar["value_trace_table"])
    _close(res_scalar["actor_trace_table"], ref_scalar["actor_trace_table"])


# ---------------------------------------------------------------------------
# Learning behaviour
# ---------------------------------------------------------------------------


def _run_contextual_bandit(episodes, seed=0, lamda=0.9):
    rng = np.random.default_rng(seed)
    prefs = np.zeros((2, 2))
    values = np.zeros(2)
    for _ in range(episodes):
        states = [0, 1, 0, 1]
        actions = []
        rewards = []
        nexts = []
        for i, s in enumerate(states):
            probs = _softmax(prefs[s])
            a = int(rng.choice(2, p=probs))
            actions.append(a)
            rewards.append(1.0 if a == s else 0.0)
            nexts.append(None if i == len(states) - 1 else states[i + 1])
        res = actor_critic_lambda_rpe(
            [10.0 * (i + 1) for i in range(len(states))], states, actions,
            rewards, nexts, 2, 2, 100.0, 0.1, gamma=0.9, lamda=lamda,
            actor_lr=0.2, critic_lr=0.1,
            value_initial=values.tolist(), preference_initial=prefs.tolist(),
        )
        prefs = np.asarray(res["preference_table"])
        values = np.asarray(res["value_table"])
    return res


@pytest.mark.parametrize("lamda", [0.0, 0.5, 0.9])
def test_contextual_bandit_prefers_good_action(lamda):
    res = _run_contextual_bandit(40, lamda=lamda)
    pi = np.asarray(res["policy_table"])
    assert pi[0, 0] > 0.5
    assert pi[1, 1] > 0.5
    assert np.all(np.isfinite(pi))


def test_policy_probabilities_shift_after_training():
    res = _run_contextual_bandit(40)
    pi = np.asarray(res["policy_table"])
    assert pi[0, 0] > 0.5 and pi[1, 1] > 0.5


# ---------------------------------------------------------------------------
# Initial conditions and validation
# ---------------------------------------------------------------------------


def test_preference_initial_scalar_fills_all_entries():
    res = _acl([10.0], [0], [0], [1.0], [None], preference_initial=0.3, critic_lr=0.0)
    _close(res["preference_table"], [[0.35, 0.25], [0.3, 0.3]])


def test_preference_initial_flat_matches_nested():
    flat = [0.1, -0.2, 0.3, 0.4]
    nested = [[0.1, -0.2], [0.3, 0.4]]
    a = _acl([10.0], [0], [0], [1.0], [None], preference_initial=flat)
    b = _acl([10.0], [0], [0], [1.0], [None], preference_initial=nested)
    _close(a["preference_table"], b["preference_table"])
    _close(a["policy_table"], b["policy_table"])


def test_preference_initial_large_values_are_stable():
    res = _acl([10.0], [0], [0], [1.0], [None], preference_initial=[[500.0, 0.0], [0.0, 0.0]])
    assert np.all(np.isfinite(res["policy_before"][0]))
    assert res["policy_before"][0][0] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("bad", [
    [0.0, 0.0, 0.0], [[0.0, 0.0]], [[[0.0]]], [0.0, np.nan, 0.0, 0.0],
    [np.inf, 0.0, 0.0, 0.0], "abc", [0.0, "x", 0.0, 0.0],
])
def test_invalid_preference_initial_raises(bad):
    with pytest.raises(ValueError):
        _acl([10.0], [0], [0], [1.0], [None], preference_initial=bad)


@pytest.mark.parametrize("bad", [[0.1], np.nan, [0.0, np.inf]])
def test_invalid_value_initial_raises(bad):
    with pytest.raises(ValueError):
        _acl([10.0], [0], [0], [1.0], [None], value_initial=bad)


def test_value_initial_sequence_used_by_critic():
    res = _acl([10.0], [1], [0], [1.0], [None], value_initial=[0.2, 0.5], lamda=0.0)
    _close(res["values_before"], [0.5])
    _close(res["deltas"], [0.5])
    _close(res["values_after"], [0.55])


@pytest.mark.parametrize("n_actions", [0, -1, 1.5, True, "2"])
def test_invalid_n_actions_rejected(n_actions):
    with pytest.raises(ValueError):
        _acl([10.0], [0], [0], [1.0], [None], n_actions=n_actions)


@pytest.mark.parametrize("bad_lamda", [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_invalid_lamda_rejected(bad_lamda):
    with pytest.raises(ValueError, match="lamda must be finite and lie in"):
        _acl([10.0], [0], [0], [1.0], [None], lamda=bad_lamda)


@pytest.mark.parametrize("rate_name", ["actor_lr", "critic_lr"])
@pytest.mark.parametrize("bad", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_learning_rates_rejected(rate_name, bad):
    with pytest.raises(ValueError):
        _acl([10.0], [0], [0], [1.0], [None], **{rate_name: bad})


@pytest.mark.parametrize("bad_gamma", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_gamma_rejected(bad_gamma):
    with pytest.raises(ValueError):
        _acl([10.0], [0], [0], [1.0], [None], gamma=bad_gamma)


@pytest.mark.parametrize("bad_actions", [[2], [-1], [True], [0.5], ["0"], [None]])
def test_invalid_actions_rejected(bad_actions):
    with pytest.raises(ValueError):
        _acl([10.0], [0], bad_actions, [1.0], [None], n_actions=2)


def test_invalid_actions_length_mismatch():
    with pytest.raises(ValueError):
        _acl([10.0, 20.0], [0, 1], [0], [1.0, 0.0], [None, None])


def test_invalid_actions_not_sequence():
    with pytest.raises(ValueError):
        _acl([10.0], [0], 5, [1.0], [None])


def test_invalid_n_states_rejected():
    with pytest.raises(ValueError):
        _acl([10.0], [0], [0], [1.0], [None], n_states=0)


@pytest.mark.parametrize("bad_time", [-1.0, 300.0, np.nan, np.inf])
def test_invalid_event_times_rejected(bad_time):
    with pytest.raises(ValueError):
        _acl([bad_time], [0], [0], [1.0], [None])


@pytest.mark.parametrize("rewards", [[np.nan], [np.inf], "x"])
def test_invalid_rewards_rejected(rewards):
    with pytest.raises(ValueError):
        _acl([10.0], [0], [0], rewards, [None])


def test_invalid_duration_or_dt_rejected():
    with pytest.raises(ValueError):
        _acl([10.0], [0], [0], [1.0], [None], duration=0.0)
    with pytest.raises(ValueError):
        _acl([10.0], [0], [0], [1.0], [None], dt=0.0)


def test_invalid_states_or_next_states_rejected():
    with pytest.raises(ValueError):
        _acl([10.0], [2], [0], [1.0], [None], n_states=2)
    with pytest.raises(ValueError):
        _acl([10.0], [0], [0], [1.0], [2], n_states=2)
    with pytest.raises(ValueError):
        _acl([10.0], [True], [0], [1.0], [None])


def test_integer_valued_floats_and_numpy_ints_accepted():
    res = _acl(
        [10.0], np.array([0, 1])[:1], [np.int64(0)], np.array([1.0])[:1], [None],
    )
    assert res["states"] == [0]
    assert res["actions"] == [0]


def test_tuple_and_numpy_sequences_accepted():
    res = _acl(
        np.array([10.0]), (0,), np.array([1]), (1.0,), (None,),
        n_states=2, n_actions=2,
    )
    _close(res["deltas"], [1.0])


# ---------------------------------------------------------------------------
# Output structure
# ---------------------------------------------------------------------------


def test_empty_events_return_zero_outputs():
    res = _acl([], [], [], [], [])
    assert res["deltas"] == []
    assert res["value_table"] == pytest.approx([0.0, 0.0])
    _close(res["value_trace_table"], [0.0, 0.0])
    _close(res["actor_trace_table"], [[0.0, 0.0], [0.0, 0.0]])
    _close(res["policy_table"], [[0.5, 0.5], [0.5, 0.5]])
    assert np.count_nonzero(res["dopamine_deltas"]) == 0
    assert len(res["dopamine_deltas"]) == 3000


def test_result_keys_exact():
    res = _acl([10.0], [0], [0], [1.0], [None])
    assert set(res) == EXPECTED_KEYS


def test_result_is_deterministic():
    args = ([10.0, 20.0, 30.0], [0, 1, 0], [0, 1, 1], [1.0, 0.0, -0.5], [1, 0, None])
    a = _acl(*args, lamda=0.7)
    b = _acl(*args, lamda=0.7)
    assert a["deltas"] == b["deltas"]
    _close(a["value_table"], b["value_table"])
    _close(a["preference_table"], b["preference_table"])
    _close(a["dopamine_deltas"], b["dopamine_deltas"])


# ---------------------------------------------------------------------------
# Dopamine deltas driving the spiking STDP simulator
# ---------------------------------------------------------------------------


def _zero_signal():
    return _acl(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None],
        n_states=2, n_actions=2, duration=150.0, dt=0.1, lamda=0.9,
        actor_lr=0.5, critic_lr=0.0,
    )


def _positive_signal(reward=0.02):
    return _acl(
        [50.0], [0], [0], [reward], [None],
        n_states=1, n_actions=2, duration=150.0, dt=0.1, lamda=0.9,
        actor_lr=0.0, critic_lr=0.0,
    )


def _negative_signal(reward=-0.02):
    return _acl(
        [50.0], [0], [0], [reward], [None],
        n_states=1, n_actions=2, duration=150.0, dt=0.1, lamda=0.9,
        actor_lr=0.0, critic_lr=0.0,
    )


def _dense(value):
    if sparse.issparse(value):
        return value.toarray()
    return np.asarray(value, dtype=float)


def test_zero_delta_gates_all_plasticity():
    signal = _zero_signal()
    assert np.count_nonzero(signal["dopamine_deltas"]) == 0
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    assert result["weight_updates"] == 0
    assert np.allclose(_dense(result["weights"]), _dense(result["initial_weights"]))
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
        _dense(result["weights"]), _dense(explicit["weights"]), rtol=1e-12, atol=1e-12
    )


def test_negative_reward_drives_ltd():
    signal = _negative_signal(-0.02)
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
    return _sample_network_weights(20, 5, 0.2, 0.1, 0.5, 3, sparse_weights=False)


def test_negative_delta_mirrors_positive():
    base = _base_weights()

    def _signal(reward):
        return _acl(
            [30.0], [0], [0], [reward], [None],
            n_states=1, n_actions=1, duration=120.0, dt=0.1, lamda=0.9,
            actor_lr=0.0, critic_lr=0.0,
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
    return _acl(
        [30.0, 70.0], [0, 0], [0, 1], [0.02, 0.0], [None, None],
        n_states=2, n_actions=2, duration=duration, dt=0.1, lamda=0.9,
        actor_lr=0.0, critic_lr=0.0,
    )


def test_dense_csr_core_equivalent():
    base = _base_weights()
    signal = _core_signal()
    kwargs = dict(_CORE_COMMON, dopamine_deltas=signal["dopamine_deltas"])
    dense = _simulate_stdp_dynamics(base.copy(), **kwargs)
    csr = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **kwargs)
    assert dense["weight_updates"] > 0
    assert dense["weight_updates"] == csr["weight_updates"]
    assert np.allclose(_dense(dense["weights"]), _dense(csr["weights"]), rtol=1e-12, atol=1e-12)
    assert np.allclose(_dense(dense["weight_delta"]), _dense(csr["weight_delta"]), rtol=1e-12, atol=1e-12)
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
    assert np.allclose(_dense(dense["weights"]), _dense(csr["weights"]), rtol=1e-12, atol=1e-12)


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
    assert np.allclose(_dense(core["weights"]), _dense(wrapper["weights"]), rtol=1e-12, atol=1e-12)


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


def test_conductance_stdp_accepts_deltas():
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
