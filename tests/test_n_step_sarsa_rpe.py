"""Tests for the tabular on-policy n-step SARSA RPE signal.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 7.1 "n-step Return" and Section 7.3 "n-step Control"
(n-step Sarsa): the update target is the discounted sum of the next ``n``
rewards plus the discounted action value ``Q(S_{t+n}, A_{t+n})`` of the
state reached after the last reward used, where ``A_{t+n}`` is the action
actually taken in the next event (on-policy). ``n_step = 1`` reproduces
``sarsa_rpe``; ``gamma = 0`` ignores all bootstrapping regardless of n.
The resulting deltas feed the same step-level dopamine increment path as
``td0_rpe`` and ``sarsa_rpe``.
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
from spiking_lab.reward import n_step_sarsa_rpe, sarsa_rpe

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


def _nsarsa(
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
    return n_step_sarsa_rpe(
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


# ---------------------------------------------------------------------------
# Hand-derived value updates
# ---------------------------------------------------------------------------


def test_single_terminal_event_hand_derivation():
    res = _nsarsa([50.0], [0], [1], [1.0], [None], [None], n_step=3)
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.1], [0.0, 0.0]])
    assert res["actions"] == [1]
    assert res["next_states"] == [None]
    assert res["next_actions"] == [None]


def test_single_terminal_event_two_actions_zero():
    res = _nsarsa([50.0], [0], [0], [1.0], [None], [None], n_step=3)
    _close(res["q_table"], [[0.1, 0.0], [0.0, 0.0]])


def test_single_nonterminal_event_truncated_at_list_end_bootstraps():
    res = _nsarsa(
        [50.0], [0], [0], [1.0], [1], [1], n_step=2,
        gamma=0.9, learning_rate=0.1,
    )
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    _close(res["q_table"], [[0.1, 0.0], [0.0, 0.0]])


def test_single_nonterminal_event_bootstrap_uses_initial_q():
    res = _nsarsa(
        [50.0], [0], [0], [1.0], [1], [1], n_step=2,
        gamma=0.9, learning_rate=0.1, q_initial=2.0,
    )
    # Only one reward event exists, so the window ends early and bootstraps
    # with the remaining discount gamma * Q(1, 1) = 0.9 * 2.0.
    assert res["td_targets"] == pytest.approx([2.8], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.8], abs=1e-12)
    assert res["q_table"][0][0] == pytest.approx(2.08, abs=1e-12)


def test_two_event_chain_terminal_at_second_no_bootstrap():
    res = _nsarsa(
        [0.0, 50.0], [0, 1], [0, 1], [1.0, 2.0], [1, None], [1, None],
        n_step=2, gamma=0.9, learning_rate=0.1,
    )
    assert res["td_targets"] == pytest.approx([2.8, 2.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([2.8, 2.0], abs=1e-12)
    _close(res["q_table"], [[0.28, 0.0], [0.0, 0.2]])


def test_three_event_chain_terminal_at_third():
    res = _nsarsa(
        [0.0, 50.0, 100.0], [0, 1, 2], [0, 0, 1], [1.0, 2.0, 3.0],
        [1, 2, None], [0, 1, None], n_states=3, n_step=2, gamma=0.9,
        learning_rate=0.1,
    )
    assert res["td_targets"] == pytest.approx([2.8, 4.7, 3.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([2.8, 4.7, 3.0], abs=1e-12)
    _close(res["q_table"], [[0.28, 0.0], [0.47, 0.0], [0.0, 0.3]])


def test_three_event_chain_with_nonzero_initial_bootstraps_gamma_n():
    res = _nsarsa(
        [0.0, 50.0, 100.0], [0, 1, 2], [0, 0, 1], [1.0, 2.0, 3.0],
        [1, 2, None], [0, 1, None], n_states=3, n_step=2, gamma=0.9,
        learning_rate=0.1, q_initial=2.0,
    )
    # Event 0: 1 + 0.9*2 + 0.81*Q(2, next_action_1 = 1) = 2.8 + 0.81*2 = 4.42
    # Event 1: 2 + 0.9*3, then terminal -> 4.7 (no bootstrap)
    # Event 2: 3 (terminal)
    assert res["td_targets"] == pytest.approx([4.42, 4.7, 3.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([2.42, 2.7, 1.0], abs=1e-12)
    _close(
        res["q_table"],
        [[2.242, 2.0], [2.27, 2.0], [2.0, 2.1]],
    )


def test_n_step_three_hand_derivation():
    res = _nsarsa(
        [0.0, 50.0, 100.0], [0, 1, 0], [0, 1, 0], [1.0, 2.0, 3.0],
        [1, 0, None], [1, 0, None], n_step=3, gamma=0.9, learning_rate=0.1,
    )
    # Event 0: 1 + 0.9*2 + 0.81*3, terminal after event 2 -> 5.23
    # Event 1: 2 + 0.9*3, terminal after event 2 -> 4.7
    # Event 2: 3 - Q(0,0) where Q(0,0) was updated to 0.523 by event 0.
    assert res["td_targets"] == pytest.approx([5.23, 4.7, 3.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([5.23, 4.7, 2.477], abs=1e-12)
    _close(res["q_table"], [[0.7707, 0.0], [0.0, 0.47]])


def test_terminal_event_does_not_bootstrap():
    res = _nsarsa(
        [0.0], [0], [0], [1.0], [None], [None], n_step=3,
        gamma=0.9, learning_rate=0.5, q_initial=[[5.0, 5.0], [5.0, 5.0]],
    )
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([-4.0], abs=1e-12)
    assert res["q_table"][0][0] == pytest.approx(3.0, abs=1e-12)


def test_early_terminal_truncates_window():
    res = _nsarsa(
        [0.0, 50.0, 100.0], [0, 1, 0], [0, 0, 0], [1.0, 2.0, 100.0],
        [1, None, None], [0, None, None], n_step=3, gamma=0.9,
        learning_rate=0.1,
    )
    # Event 0 sees reward 2 at event 1, whose next state is terminal:
    # the window is truncated there and event 2's reward is not included.
    assert res["td_targets"] == pytest.approx([2.8, 2.0, 100.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([2.8, 2.0, 99.72], abs=1e-12)


def test_event_list_end_bootstraps_with_remaining_discount():
    res = _nsarsa(
        [0.0, 50.0], [0, 1], [0, 1], [1.0, 2.0], [1, 0], [1, 0],
        n_step=5, gamma=0.9, learning_rate=0.1, q_initial=1.0,
    )
    # Event 0: 1 + 0.9*2 + 0.81*Q(0, next_action_1 = 0) = 2.8 + 0.81*1 = 3.61
    # Event 1: 2 + 0.9*Q(0, 0) where Q(0,0) was updated to 1.261 -> 3.1349
    assert res["td_targets"] == pytest.approx([3.61, 3.1349], abs=1e-12)
    assert res["deltas"] == pytest.approx([2.61, 2.1349], abs=1e-12)
    _close(res["q_table"], [[1.261, 1.0], [1.0, 1.21349]])


def test_bootstrap_uses_next_action_taken_not_max():
    a = _nsarsa(
        [0.0], [0], [0], [1.0], [1], [0], n_step=2, gamma=0.9,
        learning_rate=0.1, q_initial=[[0.0, 0.0], [1.0, 5.0]],
    )
    b = _nsarsa(
        [0.0], [0], [0], [1.0], [1], [1], n_step=2, gamma=0.9,
        learning_rate=0.1, q_initial=[[0.0, 0.0], [1.0, 5.0]],
    )
    assert a["td_targets"] == pytest.approx([1.9], abs=1e-12)
    assert b["td_targets"] == pytest.approx([5.5], abs=1e-12)


def test_answer_uses_pre_update_values_for_self_loop():
    res = _nsarsa(
        [0.0], [0], [0], [1.0], [0], [0], n_step=1, gamma=0.9,
        learning_rate=0.1, q_initial=[[1.0, 0.0], [0.0, 0.0]],
    )
    # target = 1 + 0.9*Q_old(0,0) = 1.9, delta = 0.9, Q(0,0) = 1 + 0.09
    assert res["td_targets"] == pytest.approx([1.9], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.9], abs=1e-12)
    assert res["q_table"][0][0] == pytest.approx(1.09, abs=1e-12)

    res2 = _nsarsa(
        [0.0], [0], [0], [1.0], [0], [0], n_step=1, gamma=0.9,
        learning_rate=0.1, q_initial=[[0.0, 0.0], [0.0, 0.0]],
    )
    assert res2["deltas"] == pytest.approx([1.0], abs=1e-12)


def test_negative_reward_terminal():
    res = _nsarsa([50.0], [0], [1], [-1.0], [None], [None], n_step=2)
    assert res["deltas"] == pytest.approx([-1.0], abs=1e-12)
    assert res["q_table"][0][1] == pytest.approx(-0.1, abs=1e-12)


def test_event_order_matters():
    first = _nsarsa(
        [0.0, 50.0], [0, 1], [0, 0], [1.0, 2.0], [1, None], [0, None],
        n_step=2, duration=150.0,
    )
    second = _nsarsa(
        [0.0, 50.0], [1, 0], [0, 0], [1.0, 2.0], [None, None],
        [None, None], n_step=2, duration=150.0,
    )
    assert first["deltas"] == pytest.approx([2.8, 2.0], abs=1e-12)
    assert second["deltas"] == pytest.approx([1.0, 2.0], abs=1e-12)
    assert not np.allclose(first["q_table"], second["q_table"])


def test_duplicate_events_at_same_step_sum_dopamine():
    res = _nsarsa(
        [50.0, 50.0, 50.0], [0, 0, 0], [0, 1, 0],
        [1.0, 2.0, 0.5], [None, None, None], [None, None, None],
        learning_rate=0.0, n_step=2,
    )
    assert res["deltas"] == pytest.approx([1.0, 2.0, 0.5], abs=1e-12)
    assert res["event_steps"] == [500, 500, 500]
    assert res["dopamine_deltas"][500] == pytest.approx(3.5, abs=1e-12)
    assert np.count_nonzero(res["dopamine_deltas"]) == 1


def test_step_mapping_rounds_and_clips():
    res = _nsarsa(
        [0.04, 0.06, 299.9], [0, 0, 0], [0, 0, 0], [0.0, 0.0, 0.0],
        [None, None, None], [None, None, None], n_step=2,
    )
    assert res["event_steps"] == [0, 1, 2999]
    assert res["dopamine_deltas"].shape == (3000,)


def test_empty_events():
    res = _nsarsa(
        [], [], [], [], [], [],
        q_initial=[[1.0, 2.0], [3.0, 4.0]], n_step=4,
    )
    assert res["deltas"] == []
    assert res["event_steps"] == []
    assert res["next_actions"] == []
    _close(res["q_table"], [[1.0, 2.0], [3.0, 4.0]])
    assert np.count_nonzero(res["dopamine_deltas"]) == 0


# ---------------------------------------------------------------------------
# Learning rate, discount and n_step properties
# ---------------------------------------------------------------------------


def test_learning_rate_zero_still_computes_error_but_no_update():
    initial = [[0.5, 0.5], [1.0, 1.0]]
    res = _nsarsa(
        [0.0], [0], [0], [1.0], [1], [0], learning_rate=0.0,
        q_initial=initial, n_step=2,
    )
    assert res["deltas"] == pytest.approx([1.0 + 0.9 * 1.0 - 0.5], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.5], abs=1e-12)
    _close(res["q_table"], initial)


def test_learning_rate_one_assigns_target():
    initial = [[0.5, 0.5], [1.0, 1.0]]
    res = _nsarsa(
        [0.0], [0], [0], [1.0], [1], [0], learning_rate=1.0,
        q_initial=initial, n_step=1,
    )
    assert res["q_values_after"] == pytest.approx([1.9], abs=1e-12)
    assert res["q_table"][0][0] == pytest.approx(1.9, abs=1e-12)
    assert res["q_table"][0][1] == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize("rate", [0.25, 0.5, 0.75])
def test_learning_rate_moves_q_by_alpha_times_error(rate):
    initial = [[0.5, 0.5], [1.0, 1.0]]
    res = _nsarsa(
        [0.0], [0], [0], [1.0], [1], [0], learning_rate=rate,
        q_initial=initial, n_step=2,
    )
    delta = 1.0 + 0.9 * 1.0 - 0.5
    assert res["deltas"] == pytest.approx([delta], abs=1e-12)
    assert res["q_values_after"] == pytest.approx(
        [0.5 + rate * delta], abs=1e-12
    )


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.9, 1.0])
def test_gamma_scales_bootstrap(gamma):
    res = _nsarsa(
        [0.0], [0], [0], [1.0], [1], [1], gamma=gamma, n_step=2,
        q_initial=[[0.0, 0.0], [0.5, 0.2]],
    )
    assert res["td_targets"] == pytest.approx([1.0 + gamma * 0.2], abs=1e-12)
    assert res["deltas"] == pytest.approx([1.0 + gamma * 0.2], abs=1e-12)


def test_gamma_zero_ignores_next_state_and_action():
    initial = [[4.0, 8.0], [4.0, 8.0]]
    a = _nsarsa(
        [0.0, 50.0], [0, 1], [0, 0], [1.0, 2.0], [1, None], [0, None],
        gamma=0.0, n_step=3, q_initial=initial,
    )
    b = _nsarsa(
        [0.0, 50.0], [0, 1], [0, 0], [1.0, 2.0], [None, None],
        [None, None], gamma=0.0, n_step=1, q_initial=initial,
    )
    assert a["td_targets"] == pytest.approx([1.0, 2.0], abs=1e-12)
    _close(a["td_targets"], b["td_targets"])
    _close(a["q_table"], b["q_table"])


def test_n_step_one_matches_sarsa_exactly():
    kwargs = dict(
        event_times=[0.0, 50.0, 100.0], states=[0, 1, 0],
        actions=[0, 1, 0], rewards=[1.0, 2.0, 3.0],
        next_states=[1, 0, None], next_actions=[1, 0, None],
        n_states=2, n_actions=2, duration=150.0, dt=0.1,
        gamma=0.7, learning_rate=0.4,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    nsarsa = _nsarsa(**kwargs, n_step=1)
    sarsa = sarsa_rpe(
        kwargs["event_times"], kwargs["states"], kwargs["actions"],
        kwargs["rewards"], kwargs["next_states"], kwargs["next_actions"],
        kwargs["n_states"], kwargs["n_actions"], kwargs["duration"],
        kwargs["dt"], gamma=kwargs["gamma"],
        learning_rate=kwargs["learning_rate"], q_initial=kwargs["q_initial"],
    )
    for key in sarsa:
        if key in ("q_table", "dopamine_deltas"):
            _close(nsarsa[key], sarsa[key])
        else:
            assert nsarsa[key] == sarsa[key], key


def test_n_step_one_key_set_adds_n_step():
    one = _nsarsa(
        [0.0], [0], [0], [1.0], [None], [None], n_step=1,
    )
    sarsa = sarsa_rpe(
        [0.0], [0], [0], [1.0], [None], [None], 2, 2, 300.0, 0.1,
    )
    assert set(one) == set(sarsa) | {"n_step"}
    assert set(one) == EXPECTED_KEYS


def test_n_step_larger_than_events_terminated_early():
    base = dict(
        event_times=[0.0, 50.0], states=[0, 1], actions=[0, 0],
        rewards=[1.0, 2.0], next_states=[1, None], next_actions=[0, None],
        gamma=0.9, learning_rate=0.1,
    )
    two = _nsarsa(**base, n_step=2)
    ten = _nsarsa(**base, n_step=10)
    _close(two["td_targets"], ten["td_targets"])
    _close(two["q_table"], ten["q_table"])


def test_n_step_ten_equals_five_with_three_events_terminal():
    base = dict(
        event_times=[0.0, 50.0, 100.0], states=[0, 1, 2],
        actions=[0, 0, 1], rewards=[1.0, 2.0, 3.0],
        next_states=[1, 2, None], next_actions=[0, 1, None],
        n_states=3, gamma=0.9, learning_rate=0.1,
    )
    five = _nsarsa(**base, n_step=5)
    ten = _nsarsa(**base, n_step=10)
    _close(five["td_targets"], ten["td_targets"])
    _close(five["q_table"], ten["q_table"])


def test_n_step_two_discounted_rewards_and_bootstrap():
    # n_step=2, three events, list ends before n=2 rewards for the last event
    res = _nsarsa(
        [0.0, 50.0], [0, 1], [0, 1], [1.0, 2.0], [1, 0], [1, 0],
        n_step=2, gamma=0.5, learning_rate=0.1, q_initial=0.0,
    )
    # Event 0: 1 + 0.5*2 + 0.25*Q(0, 0)=0 -> 2.0; event 1: 2 + 0.5*Q(0,1)=0 -> 2.0
    # Event 1 bootstraps from Q(0, 0), which event 0 updated to 0.2.
    assert res["td_targets"] == pytest.approx([2.0, 2.1], abs=1e-12)
    assert res["deltas"] == pytest.approx([2.0, 2.1], abs=1e-12)
    _close(res["q_table"], [[0.2, 0.0], [0.0, 0.21]])


# ---------------------------------------------------------------------------
# q_initial and result structure
# ---------------------------------------------------------------------------


def test_q_initial_scalar_fills_all_entries():
    res = _nsarsa(
        [0.0], [0], [0], [1.0], [None], [None], n_step=1,
        q_initial=3.0, learning_rate=0.1,
    )
    _close(res["q_table"], [[2.8, 3.0], [3.0, 3.0]])
    assert res["q_initial"] == 3.0


def test_q_initial_flat_matches_nested():
    nested = [[0.1, 0.2], [0.3, 0.4]]
    res_nested = _nsarsa(
        [0.0], [0], [1], [1.0], [None], [None], n_step=1,
        q_initial=nested,
    )
    res_flat = _nsarsa(
        [0.0], [0], [1], [1.0], [None], [None], n_step=1,
        q_initial=[0.1, 0.2, 0.3, 0.4],
    )
    _close(res_nested["q_table"], res_flat["q_table"])
    assert res_flat["q_initial"] == [0.1, 0.2, 0.3, 0.4]


def test_q_initial_echoed_in_result_as_lists_or_scalar():
    scalar = _nsarsa([0.0], [0], [0], [1.0], [None], [None], q_initial=0.5)
    assert scalar["q_initial"] == 0.5
    flat = _nsarsa(
        [0.0], [0], [0], [1.0], [None], [None], q_initial=[1.0, 2.0, 3.0, 4.0],
    )
    assert flat["q_initial"] == [1.0, 2.0, 3.0, 4.0]
    nested = _nsarsa(
        [0.0], [0], [0], [1.0], [None], [None],
        q_initial=[[1.0, 2.0], [3.0, 4.0]],
    )
    assert nested["q_initial"] == [[1.0, 2.0], [3.0, 4.0]]


def test_q_initial_accepts_numpy_arrays_and_does_not_mutate_them():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    original = arr.copy()
    res = _nsarsa(
        [0.0], [0], [0], [1.0], [None], [None], q_initial=arr,
    )
    assert np.array_equal(arr, original)
    assert res["q_table"][0][0] == pytest.approx(1.0, abs=1e-12)
    assert res["q_table"][1][1] == pytest.approx(4.0, abs=1e-12)


def test_q_table_is_nested_list_of_floats():
    res = _nsarsa([0.0], [0], [1], [1.0], [None], [None])
    assert isinstance(res["q_table"], list)
    assert all(isinstance(row, list) for row in res["q_table"])
    assert all(isinstance(v, float) for row in res["q_table"] for v in row)


def test_result_keys_exact():
    res = _nsarsa([0.0], [0], [0], [1.0], [None], [None])
    assert set(res) == EXPECTED_KEYS
    assert res["n_step"] == 3


def test_result_field_types():
    res = _nsarsa([0.0, 50.0], [0, 1], [0, 1], [1.0, 2.0], [1, None],
                  [1, None], n_step=2)
    assert isinstance(res["event_times"], list)
    assert isinstance(res["event_steps"], list)
    assert isinstance(res["states"], list)
    assert isinstance(res["actions"], list)
    assert isinstance(res["next_states"], list)
    assert isinstance(res["next_actions"], list)
    assert isinstance(res["rewards"], list)
    assert isinstance(res["deltas"], list)
    assert isinstance(res["td_targets"], list)
    assert isinstance(res["q_values_before"], list)
    assert isinstance(res["q_values_after"], list)
    assert isinstance(res["dopamine_deltas"], np.ndarray)
    assert isinstance(res["n_step"], int)
    assert isinstance(res["n_states"], int)
    assert isinstance(res["n_actions"], int)


def test_result_is_deterministic():
    kwargs = dict(
        event_times=[0.0, 50.0, 100.0], states=[0, 1, 0],
        actions=[0, 1, 0], rewards=[1.0, 2.0, 3.0],
        next_states=[1, 0, None], next_actions=[1, 0, None],
        n_step=2, gamma=0.8, learning_rate=0.3,
    )
    first = _nsarsa(**kwargs)
    second = _nsarsa(**kwargs)
    assert first["q_table"] == second["q_table"]
    assert first["deltas"] == second["deltas"]
    assert np.array_equal(first["dopamine_deltas"], second["dopamine_deltas"])


def test_continuation_with_q_table_matches_single_call():
    # n_step=1: SARSA targets only look one event ahead, so splitting the
    # event list into two calls chained through q_table must reproduce the
    # single-call result.
    first = _nsarsa(
        [50.0], [0], [0], [1.0], [1], [1], n_step=1, q_initial=0.0,
    )
    second = _nsarsa(
        [100.0], [1], [1], [2.0], [None], [None], n_step=1,
        q_initial=first["q_table"],
    )
    single = _nsarsa(
        [50.0, 100.0], [0, 1], [0, 1], [1.0, 2.0], [1, None], [1, None],
        n_step=1, q_initial=0.0,
    )
    _close(second["q_table"], single["q_table"])
    _close(
        [first["deltas"][0], second["deltas"][0]], single["deltas"]
    )


def test_continuation_terminal_split_matches_single_call():
    first = _nsarsa(
        [50.0], [0], [0], [1.0], [None], [None], n_step=2,
        q_initial=[[0.5, 0.0], [0.0, 0.0]],
    )
    second = _nsarsa(
        [100.0], [1], [1], [2.0], [None], [None], n_step=2,
        q_initial=first["q_table"],
    )
    single = _nsarsa(
        [50.0, 100.0], [0, 1], [0, 1], [1.0, 2.0], [None, None],
        [None, None], n_step=2, q_initial=[[0.5, 0.0], [0.0, 0.0]],
    )
    _close(second["q_table"], single["q_table"])
    assert first["deltas"][0] == single["deltas"][0]


# ---------------------------------------------------------------------------
# Convergence: on-policy n-step SARSA on the 3-state chain
# ---------------------------------------------------------------------------


def _run_chain_episodes(episodes, gamma, n_step, learning_rate=0.5):
    table = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    for _ in range(episodes):
        res = _nsarsa(
            [0.0, 50.0, 100.0], [0, 1, 2], [1, 0, 0],
            [0.0, 0.0, 1.0], [1, 2, None], [0, 0, None],
            n_states=3, duration=150.0, gamma=gamma, n_step=n_step,
            learning_rate=learning_rate, q_initial=table,
        )
        table = res["q_table"]
    return table


@pytest.mark.parametrize("n_step", [1, 2, 3])
@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.9, 1.0])
def test_n_step_sarsa_chain_converges_to_discounted_returns(n_step, gamma):
    table = _run_chain_episodes(200, gamma, n_step)
    assert table[2][0] == pytest.approx(1.0, abs=1e-9)
    assert table[1][0] == pytest.approx(gamma, abs=1e-9)
    assert table[0][1] == pytest.approx(gamma * gamma, abs=1e-9)


@pytest.mark.parametrize("n_step", [1, 2, 3])
def test_n_step_sarsa_greedy_policy_is_optimal(n_step):
    table = _run_chain_episodes(200, 0.9, n_step)
    assert [int(np.argmax(row)) for row in table] == [1, 0, 0]
    assert [max(row) for row in table] == pytest.approx(
        [0.81, 0.9, 1.0], abs=1e-9
    )


@pytest.mark.parametrize("n_step", [1, 2])
def test_n_step_sarsa_reward_scaling_is_linear(n_step):
    low = _run_chain_episodes(200, 0.9, n_step)
    table = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    for _ in range(200):
        res = _nsarsa(
            [0.0, 50.0, 100.0], [0, 1, 2], [1, 0, 0],
            [0.0, 0.0, 2.0], [1, 2, None], [0, 0, None],
            n_states=3, duration=150.0, gamma=0.9, n_step=n_step,
            learning_rate=0.5, q_initial=table,
        )
        table = res["q_table"]
    for r_low, r_high in zip(low, table):
        _close([2.0 * v for v in r_low], r_high, atol=1e-9)


def test_n_step_sarsa_gamma_zero_chain_converges_to_immediate_rewards():
    table = _run_chain_episodes(200, 0.0, 2)
    assert table[2][0] == pytest.approx(1.0, abs=1e-9)
    assert table[1][0] == pytest.approx(0.0, abs=1e-9)
    assert table[0][1] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_step", [0, -1, True, False, 1.5, "3", None])
def test_invalid_n_step(n_step):
    with pytest.raises(ValueError, match="n_step must be an integer >= 1"):
        _nsarsa([0.0], [0], [0], [1.0], [None], [None], n_step=n_step)


@pytest.mark.parametrize("n_actions", [0, -1, True, False, 1.5, "2", None])
def test_invalid_n_actions(n_actions):
    with pytest.raises(ValueError, match="n_actions must be an integer >= 1"):
        _nsarsa([0.0], [0], [0], [1.0], [None], [None], n_actions=n_actions)


@pytest.mark.parametrize(
    "bad_rate", [-0.1, 1.1, float("nan"), float("inf"), True, "0.1", None]
)
def test_invalid_learning_rate(bad_rate):
    with pytest.raises(
        ValueError, match="learning_rate must be finite and lie in \\[0, 1\\]"
    ):
        _nsarsa(
            [0.0], [0], [0], [1.0], [None], [None], learning_rate=bad_rate
        )


@pytest.mark.parametrize(
    "bad_gamma", [-0.1, 1.1, float("nan"), float("inf"), True, "0.9", None]
)
def test_invalid_gamma(bad_gamma):
    with pytest.raises(
        ValueError, match="gamma must be finite and lie in \\[0, 1\\]"
    ):
        _nsarsa([0.0], [0], [0], [1.0], [None], [None], gamma=bad_gamma)


@pytest.mark.parametrize(
    "duration,dt", [(0.0, 0.1), (-1.0, 0.1), (1.0, 0.0), (1.0, -0.1)]
)
def test_invalid_duration_or_dt(duration, dt):
    with pytest.raises(ValueError):
        _nsarsa(
            [0.0], [0], [0], [1.0], [None], [None],
            duration=duration, dt=dt,
        )


@pytest.mark.parametrize("n_states", [0, -1, True, 1.5, "2", None])
def test_invalid_n_states(n_states):
    with pytest.raises(ValueError, match="n_states must be an integer >= 1"):
        _nsarsa([0.0], [0], [0], [1.0], [None], [None], n_states=n_states)


@pytest.mark.parametrize("bad_time", [-0.1, 300.0, float("nan"), None])
def test_invalid_event_times(bad_time):
    with pytest.raises(ValueError):
        _nsarsa([bad_time], [0], [0], [1.0], [None], [None])


@pytest.mark.parametrize(
    "bad_rewards", [[float("nan")], [float("inf")], 1.0]
)
def test_invalid_rewards(bad_rewards):
    with pytest.raises(ValueError):
        _nsarsa([0.0], [0], [0], bad_rewards, [None], [None])


def test_invalid_reward_length_raises():
    with pytest.raises(ValueError):
        _nsarsa([0.0, 50.0], [0], [0], [1.0], [None], [None])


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
        _nsarsa([0.0], states, [0], [1.0], next_states, next_actions)


@pytest.mark.parametrize(
    "bad_actions", [[2], [-1], [0.5], [True], ["0"], [None]]
)
def test_invalid_actions(bad_actions):
    with pytest.raises(ValueError):
        _nsarsa([0.0], [0], bad_actions, [1.0], [None], [None])


def test_action_length_mismatch_raises():
    with pytest.raises(ValueError):
        _nsarsa([0.0, 50.0], [0, 0], [0], [1.0, 0.0], [None, None], [None, None])


def test_actions_not_sequence_raises():
    with pytest.raises(ValueError):
        _nsarsa([0.0], [0], 1, [1.0], [None], [None])


@pytest.mark.parametrize(
    "bad_next_actions", [[2], [-1], [0.5], [True], ["1"], [None]]
)
def test_invalid_next_actions(bad_next_actions):
    with pytest.raises(ValueError):
        _nsarsa(
            [0.0], [0], [0], [1.0], [1], bad_next_actions
        )


def test_next_actions_length_mismatch_raises():
    with pytest.raises(ValueError):
        _nsarsa([0.0, 50.0], [0, 1], [0, 0], [1.0, 0.0], [1, None], [0])


def test_next_actions_not_sequence_raises():
    with pytest.raises(ValueError):
        _nsarsa([0.0], [0], [0], [1.0], [1], 1)


def test_terminal_next_state_requires_none_next_action():
    with pytest.raises(ValueError, match="must be None"):
        _nsarsa([0.0], [0], [0], [1.0], [None], [0])


def test_nonterminal_next_state_requires_next_action():
    with pytest.raises(ValueError, match="must be an integer"):
        _nsarsa([0.0], [0], [0], [1.0], [1], [None])


@pytest.mark.parametrize(
    "bad_q",
    [
        [1.0, 2.0], [[1.0, 2.0, 3.0]], [[1.0, 2.0], [3.0]],
        [float("nan"), 0.0, 0.0, 0.0], float("inf"),
        [[1.0, float("nan")], [0.0, 0.0]], "x", [[1.0, 2.0]],
    ],
)
def test_invalid_q_initial_raises(bad_q):
    with pytest.raises(ValueError):
        _nsarsa([0.0], [0], [0], [1.0], [1], [0], q_initial=bad_q)


def test_integer_valued_floats_and_numpy_ints_accepted():
    res = _nsarsa(
        [np.float64(0.0), np.float64(50.0)],
        [np.int64(0), np.float64(1.0)],
        [np.int64(0), np.float64(1.0)],
        [1.0, 2.0], [np.float64(1.0), None], [np.int64(1), None],
        n_step=np.int64(2),
    )
    assert res["states"] == [0, 1]
    assert res["actions"] == [0, 1]
    assert res["next_actions"] == [1, None]
    assert res["n_step"] == 2


def test_tuple_and_numpy_sequences_accepted():
    res = _nsarsa(
        (0.0, 50.0), (0, 1), (0, 1), np.array([1.0, 2.0]),
        (1, None), (1, None), n_step=np.int64(2),
    )
    assert res["event_times"] == [0.0, 50.0]
    assert res["rewards"] == [1.0, 2.0]
    assert res["deltas"][0] == pytest.approx(2.8, abs=1e-12)


# ---------------------------------------------------------------------------
# Dopamine deltas driving the spiking STDP simulator
# ---------------------------------------------------------------------------


def _zero_signal():
    return _nsarsa(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None],
        [None, None], learning_rate=0.5, duration=150.0, n_step=2,
    )


def _positive_signal(reward=0.02):
    return _nsarsa(
        [50.0], [0], [0], [reward], [None], [None],
        learning_rate=0.1, duration=150.0, n_step=2,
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
        return _nsarsa(
            [30.0], [0], [0], [reward], [None], [None],
            learning_rate=0.0, duration=120.0, dt=0.1, n_step=2,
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


def test_multi_event_n_step_signal_changes_delta_pattern():
    # n_step=2 with a terminal second event: the first event's target includes
    # the second reward with gamma; n_step=1 does not.
    base = dict(
        event_times=[0.0, 50.0], states=[0, 1], actions=[0, 1],
        rewards=[1.0, 2.0], next_states=[1, None], next_actions=[1, None],
        learning_rate=0.1, gamma=0.9,
    )
    one = _nsarsa(**base, n_step=1)
    two = _nsarsa(**base, n_step=2)
    assert one["deltas"] == pytest.approx([1.0, 2.0], abs=1e-12)
    assert two["deltas"] == pytest.approx([2.8, 2.0], abs=1e-12)
    assert one["dopamine_deltas"][0] == pytest.approx(1.0, abs=1e-12)
    assert two["dopamine_deltas"][0] == pytest.approx(2.8, abs=1e-12)


def _core_signal(duration=120.0):
    return _nsarsa(
        [30.0, 70.0], [0, 0], [0, 1], [0.02, 0.0], [None, None],
        [None, None], learning_rate=0.1, duration=duration, dt=0.1,
        n_step=2,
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


def test_conductance_stdp_accepts_n_step_sarsa_deltas():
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
