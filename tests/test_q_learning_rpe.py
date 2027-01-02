"""Tests for the tabular off-policy Q-learning RPE.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 6.5 "Q-learning: Off-policy TD Control" (p. 131):

    Q(S_t, A_t) <- Q(S_t, A_t) + alpha * [R_{t+1} + gamma * max_a Q(S_{t+1}, a)
                                          - Q(S_t, A_t)]

chosen action's action value only, the bootstrap maximum uses the next
state's row before the update, and the terminal next state contributes zero.
The function under test maps each event's TD error into the same step-level
dopamine increment path as ``td0_rpe``.
"""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import _sample_network_weights
from spiking_lab.plasticity import (
    _simulate_stdp_dynamics,
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_stdp,
)
from spiking_lab.reward import q_learning_rpe, td0_rpe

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


def _ql(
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
    return q_learning_rpe(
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


def test_single_event_hand_derivation():
    res = _ql([50.0], [0], [1], [1.0], [None])
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.1], [0.0, 0.0]])
    assert res["states"] == [0]
    assert res["actions"] == [1]
    assert res["next_states"] == [None]
    assert res["rewards"] == pytest.approx([1.0], abs=1e-12)


def test_single_event_action_zero_hand_derivation():
    res = _ql([50.0], [0], [0], [1.0], [None])
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    _close(res["q_table"], [[0.1, 0.0], [0.0, 0.0]])


def test_single_event_three_actions_hand_derivation():
    res = _ql([50.0], [0], [2], [1.0], [None], n_actions=3)
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.0, 0.1], [0.0, 0.0, 0.0]])
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)


def test_terminal_event_does_not_bootstrap():
    res = _ql(
        [50.0], [0], [0], [0.2], [None], q_initial=[[0.0, 0.0], [5.0, 5.0]]
    )
    assert res["td_targets"] == pytest.approx([0.2], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.2], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.02], abs=1e-12)


def test_nonterminal_event_bootstraps_next_state_max():
    res = _ql(
        [50.0],
        [0],
        [0],
        [0.0],
        [1],
        q_initial=[[0.0, 0.0], [0.5, 0.2]],
    )
    assert res["td_targets"] == pytest.approx([0.45], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.45], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.045], abs=1e-12)
    # The next state's row is read for the max but never written.
    _close(res["q_table"], [[0.045, 0.0], [0.5, 0.2]])


def test_bootstrap_uses_row_max_not_same_action():
    a = _ql(
        [50.0], [0], [0], [0.0], [1], q_initial=[[0.0, 0.0], [0.1, 0.5]]
    )
    b = _ql(
        [50.0], [0], [0], [0.0], [1], q_initial=[[0.0, 0.0], [0.5, 0.1]]
    )
    assert a["deltas"] == pytest.approx([0.45], abs=1e-12)
    assert b["deltas"] == pytest.approx([0.45], abs=1e-12)


def test_target_uses_pre_update_values_self_loop():
    res = _ql(
        [50.0], [0], [0], [0.0], [0], q_initial=[[0.3, 0.0], [0.0, 0.0]]
    )
    # target = 0 + 0.9 * 0.3 = 0.27; delta = 0.27 - 0.3 = -0.03
    assert res["td_targets"] == pytest.approx([0.27], abs=1e-12)
    assert res["deltas"] == pytest.approx([-0.03], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.297], abs=1e-12)
    _close(res["q_table"], [[0.297, 0.0], [0.0, 0.0]])


def test_max_tie_breaking_is_deterministic():
    first = _ql(
        [50.0], [0], [0], [0.0], [1], q_initial=[[0.0, 0.0], [0.4, 0.4]]
    )
    second = _ql(
        [50.0], [0], [0], [0.0], [1], q_initial=[[0.0, 0.0], [0.4, 0.4]]
    )
    assert first["td_targets"] == pytest.approx([0.36], abs=1e-12)
    assert first["q_table"] == second["q_table"]


def test_off_policy_bootstrap_uses_max_regardless_of_behaviour_action():
    res = _ql(
        [20.0, 60.0],
        [0, 1],
        [0, 0],
        [0.0, 1.0],
        [1, None],
        gamma=0.5,
        learning_rate=0.5,
        q_initial=[[0.0, 0.0], [4.0, 8.0]],
    )
    # Q-learning is off-policy: event 1's target uses max(Q[1]) = 8.0,
    # so the target is 0.5 * 8.0 = 4.0.  An on-policy SARSA target would
    # follow the next event's behaviour action 0 and use 0.5 * 4.0 = 2.0.
    # event 2: s=1, a=0, r=1.0, terminal: target = 1.0, delta = 1.0 - 4.0.
    assert res["td_targets"] == pytest.approx([4.0, 1.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([4.0, -3.0], abs=1e-12)
    _close(res["q_table"], [[2.0, 0.0], [2.5, 8.0]])


def test_event_order_matters():
    forward = _ql(
        [20.0, 40.0], [0, 0], [0, 0], [1.0, 0.0], [None, None],
        learning_rate=0.5,
    )
    backward = _ql(
        [20.0, 40.0], [0, 0], [0, 0], [0.0, 1.0], [None, None],
        learning_rate=0.5,
    )
    assert forward["deltas"] == pytest.approx([1.0, -0.5], abs=1e-12)
    assert forward["q_table"][0][0] == pytest.approx(0.25, abs=1e-12)
    assert backward["deltas"] == pytest.approx([0.0, 1.0], abs=1e-12)
    assert backward["q_table"][0][0] == pytest.approx(0.5, abs=1e-12)


def test_duplicate_events_at_same_step_sum_dopamine():
    res = _ql(
        [50.0, 50.0],
        [0, 0],
        [0, 1],
        [1.0, 0.5],
        [None, None],
        duration=150.0,
        dt=0.1,
    )
    assert res["event_steps"] == [500, 500]
    assert res["deltas"] == pytest.approx([1.0, 0.5], abs=1e-12)
    assert len(res["dopamine_deltas"]) == 1500
    assert np.count_nonzero(res["dopamine_deltas"]) == 1
    assert res["dopamine_deltas"][500] == pytest.approx(1.5, abs=1e-12)


def test_step_mapping_rounds_and_clips():
    res = _ql(
        [0.0, 0.04, 99.94, 99.96],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0.0, 0.0, 0.0, 0.0],
        [None, None, None, None],
        duration=100.0,
        dt=0.1,
    )
    assert res["event_steps"] == [0, 0, 999, 999]


def test_empty_events():
    res = _ql([], [], [], [], [])
    assert res["event_times"] == []
    assert res["event_steps"] == []
    assert res["states"] == []
    assert res["actions"] == []
    assert res["rewards"] == []
    assert res["deltas"] == []
    assert res["td_targets"] == []
    assert res["q_values_before"] == []
    assert res["q_values_after"] == []
    assert res["q_table"] == [[0.0, 0.0], [0.0, 0.0]]
    assert len(res["dopamine_deltas"]) == 3000
    assert np.count_nonzero(res["dopamine_deltas"]) == 0


# ---------------------------------------------------------------------------
# Learning-rate and discount-factor behaviour
# ---------------------------------------------------------------------------


def test_learning_rate_zero_still_computes_error_but_no_update():
    res = _ql(
        [50.0], [0], [0], [1.0], [None], learning_rate=0.0,
        q_initial=[[0.2, 0.0], [0.0, 0.0]],
    )
    assert res["deltas"] == pytest.approx([0.8], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.2], abs=1e-12)
    assert res["q_table"] == [[0.2, 0.0], [0.0, 0.0]]
    assert res["dopamine_deltas"][500] == pytest.approx(0.8, abs=1e-12)


def test_learning_rate_one_assigns_target():
    res = _ql(
        [50.0], [0], [0], [1.0], [None], learning_rate=1.0,
        q_initial=[[0.2, 0.0], [0.0, 0.0]],
    )
    assert res["deltas"] == pytest.approx([0.8], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_table"] == [[1.0, 0.0], [0.0, 0.0]]


@pytest.mark.parametrize("rate", [0.0, 0.25, 0.5, 1.0])
def test_learning_rate_moves_q_by_alpha_times_error(rate):
    res = _ql(
        [50.0], [0], [0], [1.0], [None], learning_rate=rate,
        q_initial=[[0.2, 0.0], [0.0, 0.0]],
    )
    assert res["deltas"] == pytest.approx([0.8], abs=1e-12)
    expected = 0.2 + rate * 0.8
    assert res["q_values_after"] == pytest.approx([expected], abs=1e-12)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.9, 1.0])
def test_gamma_scales_bootstrap(gamma):
    res = _ql(
        [50.0], [0], [0], [0.1], [1], gamma=gamma,
        q_initial=[[0.0, 0.0], [0.5, 0.2]],
    )
    target = 0.1 + gamma * 0.5
    assert res["td_targets"] == pytest.approx([target], abs=1e-12)
    assert res["deltas"] == pytest.approx([target], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1 * target], abs=1e-12)


def test_gamma_zero_uses_immediate_reward_only():
    res = _ql(
        [50.0], [0], [0], [0.25], [1], gamma=0.0,
        q_initial=[[0.0, 0.0], [0.5, 0.5]],
    )
    assert res["td_targets"] == pytest.approx([0.25], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.25], abs=1e-12)


def test_gamma_zero_delta_is_reward_minus_visited_q():
    res = _ql(
        [50.0], [0], [1], [0.4], [None], gamma=0.0,
        q_initial=[[0.0, 0.1], [0.0, 0.0]],
    )
    assert res["deltas"] == pytest.approx([0.4 - 0.1], abs=1e-12)


def test_multi_event_backward_order_hand_derivation():
    res = _ql(
        [100.0, 50.0, 0.0],
        [2, 1, 0],
        [0, 0, 1],
        [1.0, 0.0, 0.0],
        [None, 2, 1],
        n_states=3,
        gamma=0.9,
        learning_rate=0.5,
    )
    assert res["deltas"] == pytest.approx([1.0, 0.45, 0.2025], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0, 0.45, 0.2025], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.10125], [0.225, 0.0], [0.5, 0.0]])


# ---------------------------------------------------------------------------
# q_initial handling and result types
# ---------------------------------------------------------------------------


def test_q_initial_scalar_fills_all_entries():
    res = _ql(
        [50.0], [0], [0], [0.0], [None], learning_rate=0.0, q_initial=0.5
    )
    assert res["q_values_before"] == pytest.approx([0.5], abs=1e-12)
    assert res["q_table"] == [[0.5, 0.5], [0.5, 0.5]]
    assert res["q_initial"] == 0.5


def test_q_initial_flat_matches_nested():
    flat = _ql(
        [50.0], [0], [0], [0.0], [None], learning_rate=0.0,
        q_initial=[0.1, 0.2, 0.3, 0.4],
    )
    nested = _ql(
        [50.0], [0], [0], [0.0], [None], learning_rate=0.0,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    flat_table = _ql(
        [50.0], [1], [1], [0.0], [None], learning_rate=0.0,
        q_initial=[0.1, 0.2, 0.3, 0.4],
    )
    nested_table = _ql(
        [50.0], [1], [1], [0.0], [None], learning_rate=0.0,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    assert flat["q_values_before"] == pytest.approx([0.1], abs=1e-12)
    assert nested["q_values_before"] == pytest.approx([0.1], abs=1e-12)
    assert flat_table["q_values_before"] == pytest.approx([0.4], abs=1e-12)
    assert nested_table["q_values_before"] == pytest.approx([0.4], abs=1e-12)
    assert flat["q_table"] == nested["q_table"]
    assert flat_table["q_table"] == nested_table["q_table"]


def test_q_initial_echoed_in_result_as_lists_or_scalar():
    res = _ql([50.0], [0], [0], [0.0], [None], q_initial=[0.1, 0.2, 0.3, 0.4])
    assert res["q_initial"] == [0.1, 0.2, 0.3, 0.4]
    res2 = _ql([50.0], [0], [0], [0.0], [None], q_initial=[[0.1, 0.2], [0.3, 0.4]])
    assert res2["q_initial"] == [[0.1, 0.2], [0.3, 0.4]]
    res3 = _ql([50.0], [0], [0], [0.0], [None])
    assert res3["q_initial"] == 0.0


def test_q_initial_accepts_numpy_arrays_and_does_not_mutate_them():
    initial = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=float)
    snapshot = initial.copy()
    res = _ql([50.0], [0], [0], [1.0], [None], q_initial=initial)
    assert np.array_equal(initial, snapshot)
    _close(res["q_table"], [[0.1 + 0.1 * 0.9, 0.2], [0.3, 0.4]])


def test_q_table_is_nested_list_of_floats():
    res = _ql([50.0], [0], [0], [1.0], [None])
    assert isinstance(res["q_table"], list)
    assert len(res["q_table"]) == 2
    for row in res["q_table"]:
        assert isinstance(row, list)
        assert all(isinstance(v, float) for v in row)


def test_result_keys_exact():
    res = _ql([50.0], [0], [0], [1.0], [None])
    assert set(res.keys()) == EXPECTED_KEYS


def test_result_field_types():
    res = _ql([50.0], [0], [1], [1.0], [None])
    assert all(isinstance(t, float) for t in res["event_times"])
    assert all(isinstance(s, int) for s in res["event_steps"])
    assert all(isinstance(s, int) for s in res["states"])
    assert all(isinstance(a, int) for a in res["actions"])
    assert res["next_states"] == [None]
    assert all(isinstance(r, float) for r in res["rewards"])
    assert all(isinstance(d, float) for d in res["deltas"])
    assert all(isinstance(t, float) for t in res["td_targets"])
    assert isinstance(res["dopamine_deltas"], np.ndarray)
    assert res["dopamine_deltas"].dtype == np.float64
    assert res["gamma"] == 0.9
    assert res["learning_rate"] == 0.1


def test_result_is_deterministic():
    first = _ql(
        [20.0, 60.0], [0, 1], [1, 0], [0.4, 0.2], [1, None],
        q_initial=[[0.1, 0.0], [0.0, 0.2]],
    )
    second = _ql(
        [20.0, 60.0], [0, 1], [1, 0], [0.4, 0.2], [1, None],
        q_initial=[[0.1, 0.0], [0.0, 0.2]],
    )
    assert first["deltas"] == second["deltas"]
    assert first["q_table"] == second["q_table"]
    assert np.array_equal(
        first["dopamine_deltas"], second["dopamine_deltas"]
    )


def test_continuation_with_q_table_matches_single_call():
    kwargs = dict(
        n_states=2, gamma=0.9, learning_rate=0.5,
        q_initial=[[0.1, 0.0], [0.0, 0.2]],
    )
    times = [10.0, 40.0, 70.0]
    states = [0, 1, 0]
    actions = [1, 0, 1]
    rewards = [0.0, 0.5, 0.2]
    next_states = [1, 0, None]
    full = _ql(times, states, actions, rewards, next_states, **kwargs)
    first = _ql(
        times[:1], states[:1], actions[:1], rewards[:1], next_states[:1],
        **kwargs,
    )
    second = _ql(
        times[1:], states[1:], actions[1:], rewards[1:], next_states[1:],
        q_initial=first["q_table"], n_states=2, gamma=0.9, learning_rate=0.5,
    )
    assert first["deltas"] + second["deltas"] == pytest.approx(
        full["deltas"], abs=1e-12
    )
    _close(second["q_table"], full["q_table"])


def test_td0_call_does_not_change_q_learning_result_shape():
    td_res = td0_rpe([50.0], [0], [1.0], [None], 2, 100.0, 0.1)
    ql_res = _ql([50.0], [0], [0], [1.0], [None])
    shared = {
        "event_times", "event_steps", "states", "rewards", "next_states",
        "deltas", "td_targets", "dopamine_deltas",
    }
    assert shared <= set(td_res.keys())
    assert shared <= EXPECTED_KEYS
    assert "actions" in ql_res and "actions" not in td_res
    assert "q_table" in ql_res and "value_table" not in ql_res


# ---------------------------------------------------------------------------
# Convergence: Q-learning learns optimal action values
# ---------------------------------------------------------------------------


def _run_chain_episodes(episodes, gamma, learning_rate=0.5):
    table = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    for _ in range(episodes):
        res = _ql(
            [0.0, 50.0, 100.0], [0, 1, 2], [1, 0, 0],
            [0.0, 0.0, 1.0], [1, 2, None],
            n_states=3, duration=150.0, gamma=gamma,
            learning_rate=learning_rate, q_initial=table,
        )
        table = res["q_table"]
    return table


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.9, 1.0])
def test_q_learning_chain_converges_to_discounted_returns(gamma):
    table = _run_chain_episodes(200, gamma)
    assert table[2][0] == pytest.approx(1.0, abs=1e-9)
    assert table[1][0] == pytest.approx(gamma, abs=1e-9)
    assert table[0][1] == pytest.approx(gamma * gamma, abs=1e-9)


def test_q_learning_greedy_policy_is_optimal():
    table = _run_chain_episodes(200, 0.9)
    assert [int(np.argmax(row)) for row in table] == [1, 0, 0]
    assert [max(row) for row in table] == pytest.approx(
        [0.81, 0.9, 1.0], abs=1e-9
    )


def test_q_learning_reward_scaling_is_linear():
    low = _run_chain_episodes(200, 0.9)
    table = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    for _ in range(200):
        res = _ql(
            [0.0, 50.0, 100.0], [0, 1, 2], [1, 0, 0],
            [0.0, 0.0, 2.0], [1, 2, None],
            n_states=3, duration=150.0, gamma=0.9,
            learning_rate=0.5, q_initial=table,
        )
        table = res["q_table"]
    for r_low, r_high in zip(low, table):
        _close([2.0 * v for v in r_low], r_high, atol=1e-9)


def test_q_learning_gamma_zero_chain_converges_to_immediate_rewards():
    table = _run_chain_episodes(200, 0.0)
    assert table[2][0] == pytest.approx(1.0, abs=1e-9)
    assert table[1][0] == pytest.approx(0.0, abs=1e-9)
    assert table[0][1] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_actions", [0, -2, 1.0, 2.5, True, False, "2", None]
)
def test_invalid_n_actions(n_actions):
    with pytest.raises(ValueError, match="n_actions must be an integer >= 1"):
        _ql([50.0], [0], [0], [1.0], [None], n_actions=n_actions)


@pytest.mark.parametrize(
    "bad_actions",
    [
        [2],
        [-1],
        [1.5],
        [True],
        [None],
        ["0"],
    ],
)
def test_invalid_actions(bad_actions):
    with pytest.raises(
        ValueError, match=r"actions\[0\] must be an integer in \[0, 2\)"
    ):
        _ql([50.0], [0], bad_actions, [1.0], [None])


def test_action_length_mismatch_raises():
    with pytest.raises(ValueError, match="actions must have the same length"):
        _ql([50.0, 80.0], [0, 0], [0], [1.0, 0.0], [None, None])


def test_actions_not_sequence_raises():
    with pytest.raises(ValueError, match="actions must be a sequence"):
        _ql([50.0], [0], 1, [1.0], [None])


@pytest.mark.parametrize(
    "bad_rate", [-0.1, 1.0001, np.nan, np.inf, -np.inf, "0.1", True, None]
)
def test_invalid_learning_rate(bad_rate):
    with pytest.raises(
        ValueError, match="learning_rate must be finite and lie in \\[0, 1\\]"
    ):
        _ql([50.0], [0], [0], [1.0], [None], learning_rate=bad_rate)


@pytest.mark.parametrize(
    "bad_initial",
    [
        [0.1],
        [0.1, 0.2, 0.3],
        [0.1, np.nan, 0.3, 0.4],
        [[0.1, 0.2, 0.3]],
        [[0.1], [0.2]],
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        np.zeros((2, 2, 2)),
        np.nan,
        np.inf,
        "x",
    ],
)
def test_invalid_q_initial_raises(bad_initial):
    with pytest.raises(ValueError, match="q_initial"):
        _ql([50.0], [0], [0], [1.0], [None], q_initial=bad_initial)


@pytest.mark.parametrize("bad_gamma", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_gamma(bad_gamma):
    with pytest.raises(ValueError, match="gamma"):
        _ql([50.0], [0], [0], [1.0], [None], gamma=bad_gamma)


@pytest.mark.parametrize(
    "duration, dt",
    [(0.0, 0.1), (-10.0, 0.1), (200.0, 0.0), (200.0, -0.1)],
)
def test_invalid_duration_or_dt(duration, dt):
    with pytest.raises(ValueError):
        _ql([50.0], [0], [0], [1.0], [None], duration=duration, dt=dt)


@pytest.mark.parametrize("n_states", [0, -1, 1.5, True, "2"])
def test_invalid_n_states(n_states):
    with pytest.raises(ValueError):
        _ql([50.0], [0], [0], [1.0], [None], n_states=n_states)


@pytest.mark.parametrize("bad_time", [-1.0, 200.0, 250.0, np.nan])
def test_invalid_event_times(bad_time):
    with pytest.raises(ValueError):
        _ql([bad_time], [0], [0], [1.0], [None], duration=200.0)


@pytest.mark.parametrize("rewards", [[], [1.0, 0.0], [np.nan], [np.inf], "x"])
def test_invalid_rewards(rewards):
    with pytest.raises(ValueError):
        _ql([50.0], [0], [0], rewards, [None])


def test_invalid_reward_length_raises():
    with pytest.raises(ValueError, match="rewards must have the same length"):
        _ql([50.0, 80.0], [0, 0], [0, 0], [1.0], [None, None])


@pytest.mark.parametrize(
    "states, next_states",
    [
        ([2], [None]),
        ([-1], [None]),
        ([0], [2]),
        ([0], [-1]),
        ([0.5], [None]),
        ([True], [None]),
        (["x"], [None]),
    ],
)
def test_invalid_states_or_next_states(states, next_states):
    with pytest.raises(ValueError):
        _ql([50.0], states, [0], [1.0], next_states)


def test_integer_valued_floats_and_numpy_ints_accepted():
    res = _ql(
        [50.0], [np.int64(1)], [1.0], [0.5], [0],
    )
    assert res["states"] == [1]
    assert res["actions"] == [1]
    assert res["next_states"] == [0]


# ---------------------------------------------------------------------------
# Dopamine deltas driving the spiking STDP simulator
# ---------------------------------------------------------------------------


def _zero_signal():
    return _ql(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None],
        learning_rate=0.5, duration=150.0,
    )


def _positive_signal(reward=0.02):
    return _ql(
        [50.0], [0], [0], [reward], [None], learning_rate=0.1, duration=150.0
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
        return _ql(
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


def test_critic_learning_rate_does_not_change_delta_for_terminal_event():
    trained = _ql(
        [50.0], [0], [0], [0.02], [None], learning_rate=0.9, duration=150.0
    )
    untrained = _ql(
        [50.0], [0], [0], [0.02], [None], learning_rate=0.0, duration=150.0
    )
    assert np.array_equal(
        trained["dopamine_deltas"], untrained["dopamine_deltas"]
    )


def _core_signal(duration=120.0):
    return _ql(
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


def test_all_metrics_finite():
    signal = _core_signal(150.0)
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    for key in ("weights", "weight_delta", "v_final", "rates", "counts"):
        assert np.all(np.isfinite(_dense(result[key]))), key
    assert np.isfinite(result["weight_updates"])


def test_conductance_stdp_accepts_q_learning_deltas():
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
