"""Tests for the tabular on-policy SARSA RPE.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 6.4 "SARSA: On-policy TD Control" (p. 129):

    Q(S_t, A_t) <- Q(S_t, A_t)
        + alpha * [R_{t+1} + gamma * Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)]

The bootstrap uses the action actually taken in the next event, not the
greedy maximum; non-terminal next states require an integer next action and
terminal next states require ``None``. The function under test maps each
event's TD error into the same step-level dopamine increment path as
``td0_rpe`` and ``q_learning_rpe``.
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
from spiking_lab.reward import q_learning_rpe, sarsa_rpe, td0_rpe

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


def _sarsa(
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
    return sarsa_rpe(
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
# Hand-derived value update
# ---------------------------------------------------------------------------


def test_single_event_hand_derivation():
    res = _sarsa([50.0], [0], [1], [1.0], [None], [None])
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.1], [0.0, 0.0]])
    assert res["states"] == [0]
    assert res["actions"] == [1]
    assert res["next_states"] == [None]
    assert res["next_actions"] == [None]
    assert res["rewards"] == pytest.approx([1.0], abs=1e-12)


def test_single_event_action_zero_hand_derivation():
    res = _sarsa([50.0], [0], [0], [1.0], [None], [None])
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    _close(res["q_table"], [[0.1, 0.0], [0.0, 0.0]])


def test_single_event_three_actions_hand_derivation():
    res = _sarsa([50.0], [0], [2], [1.0], [None], [None], n_actions=3)
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.0, 0.1], [0.0, 0.0, 0.0]])
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)


def test_terminal_event_does_not_bootstrap():
    res = _sarsa(
        [50.0], [0], [0], [0.2], [None], [None],
        q_initial=[[0.0, 0.0], [5.0, 5.0]],
    )
    assert res["td_targets"] == pytest.approx([0.2], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.2], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.02], abs=1e-12)


def test_nonterminal_event_bootstraps_next_action_value():
    res = _sarsa(
        [50.0], [0], [0], [0.0], [1], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.2]],
    )
    assert res["td_targets"] == pytest.approx([0.18], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.18], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.018], abs=1e-12)
    # The next state's chosen action value is read but never written.
    _close(res["q_table"], [[0.018, 0.0], [0.5, 0.2]])


def test_bootstrap_uses_next_action_not_max():
    initial = [[0.0, 0.0], [4.0, 8.0]]
    sarsa_res = _sarsa(
        [0.0], [0], [0], [1.0], [1], [0], q_initial=initial
    )
    qlearn_res = q_learning_rpe(
        [0.0], [0], [0], [1.0], [1], 2, 2, 300.0, 0.1, q_initial=initial
    )
    assert sarsa_res["td_targets"] == pytest.approx([1.0 + 0.9 * 4.0], abs=1e-12)
    assert qlearn_res["td_targets"] == pytest.approx([1.0 + 0.9 * 8.0], abs=1e-12)
    assert (
        qlearn_res["td_targets"][0] - sarsa_res["td_targets"][0]
    ) == pytest.approx(3.6, abs=1e-12)


def test_next_action_choice_changes_target():
    initial = [[0.0, 0.0], [4.0, 8.0]]
    a0 = _sarsa([0.0], [0], [0], [1.0], [1], [0], q_initial=initial)
    a1 = _sarsa([0.0], [0], [0], [1.0], [1], [1], q_initial=initial)
    assert a0["td_targets"] == pytest.approx([4.6], abs=1e-12)
    assert a1["td_targets"] == pytest.approx([8.2], abs=1e-12)


def test_target_uses_pre_update_values_self_loop():
    res = _sarsa(
        [0.0], [0], [0], [0.0], [0], [0],
        q_initial=[[1.0, 0.0], [0.0, 0.0]],
    )
    assert res["td_targets"] == pytest.approx([0.9], abs=1e-12)
    assert res["deltas"] == pytest.approx([-0.1], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.99], abs=1e-12)


def test_event_order_matters():
    first = _sarsa(
        [0.0, 50.0], [0, 1], [0, 0], [1.0, 0.0], [None, None], [None, None],
        duration=150.0,
    )
    second = _sarsa(
        [0.0, 50.0], [1, 0], [0, 0], [0.0, 1.0], [None, None], [None, None],
        duration=150.0,
    )
    assert first["deltas"] == pytest.approx([1.0, 0.0], abs=1e-12)
    assert second["deltas"] == pytest.approx([0.0, 1.0], abs=1e-12)


def test_duplicate_events_at_same_step_sum_dopamine():
    res = _sarsa(
        [50.0, 50.0, 50.0], [0, 0, 0], [0, 1, 0],
        [1.0, 2.0, 0.5], [None, None, None], [None, None, None],
        learning_rate=0.0,
    )
    assert res["deltas"] == pytest.approx([1.0, 2.0, 0.5], abs=1e-12)
    assert res["event_steps"] == [500, 500, 500]
    assert res["dopamine_deltas"][500] == pytest.approx(3.5, abs=1e-12)
    assert np.count_nonzero(res["dopamine_deltas"]) == 1


def test_step_mapping_rounds_and_clips():
    res = _sarsa(
        [0.04, 0.06, 299.9], [0, 0, 0], [0, 0, 0], [0.0, 0.0, 0.0],
        [None, None, None], [None, None, None],
    )
    assert res["event_steps"] == [0, 1, 2999]
    assert res["dopamine_deltas"].shape == (3000,)


def test_empty_events():
    res = _sarsa(
        [], [], [], [], [], [],
        q_initial=[[1.0, 2.0], [3.0, 4.0]],
    )
    assert res["deltas"] == []
    assert res["next_actions"] == []
    _close(res["q_table"], [[1.0, 2.0], [3.0, 4.0]])
    assert np.count_nonzero(res["dopamine_deltas"]) == 0


# ---------------------------------------------------------------------------
# Learning rate and discount
# ---------------------------------------------------------------------------


def test_learning_rate_zero_still_computes_error_but_no_update():
    initial = [[0.5, 0.5], [1.0, 1.0]]
    res = _sarsa(
        [0.0], [0], [0], [1.0], [1], [0], learning_rate=0.0,
        q_initial=initial,
    )
    assert res["deltas"] == pytest.approx([1.0 + 0.9 * 1.0 - 0.5], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.5], abs=1e-12)
    _close(res["q_table"], initial)


def test_learning_rate_one_assigns_target():
    initial = [[0.5, 0.5], [1.0, 1.0]]
    res = _sarsa(
        [0.0], [0], [0], [1.0], [1], [0], learning_rate=1.0,
        q_initial=initial,
    )
    assert res["q_values_after"] == pytest.approx([1.9], abs=1e-12)
    assert res["q_table"][0][0] == pytest.approx(1.9, abs=1e-12)
    assert res["q_table"][0][1] == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize("rate", [0.25, 0.5, 0.75])
def test_learning_rate_moves_q_by_alpha_times_error(rate):
    initial = [[0.5, 0.5], [1.0, 1.0]]
    res = _sarsa(
        [0.0], [0], [0], [1.0], [1], [0], learning_rate=rate,
        q_initial=initial,
    )
    delta = 1.0 + 0.9 * 1.0 - 0.5
    assert res["deltas"] == pytest.approx([delta], abs=1e-12)
    assert res["q_values_after"] == pytest.approx(
        [0.5 + rate * delta], abs=1e-12
    )


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.9, 1.0])
def test_gamma_scales_bootstrap(gamma):
    res = _sarsa(
        [0.0], [0], [0], [1.0], [1], [1], gamma=gamma,
        q_initial=[[0.0, 0.0], [0.5, 0.2]],
    )
    assert res["td_targets"] == pytest.approx([1.0 + gamma * 0.2], abs=1e-12)
    assert res["deltas"] == pytest.approx([1.0 + gamma * 0.2], abs=1e-12)


def test_gamma_zero_ignores_next_state_and_action():
    initial = [[0.0, 0.0], [4.0, 8.0]]
    a = _sarsa(
        [0.0], [0], [0], [1.0], [1], [0], gamma=0.0,
        q_initial=initial,
    )
    b = _sarsa(
        [0.0], [0], [0], [1.0], [None], [None], gamma=0.0,
        q_initial=initial,
    )
    assert a["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert b["td_targets"] == pytest.approx([1.0], abs=1e-12)
    _close(a["q_table"], b["q_table"])


# ---------------------------------------------------------------------------
# Multi-event hand-derived sequence
# ---------------------------------------------------------------------------


def test_backward_chain_hand_derivation():
    res = _sarsa(
        [0.0, 50.0, 100.0],
        [2, 1, 0],
        [0, 0, 1],
        [1.0, 0.0, 0.0],
        [None, 2, 1],
        [None, 0, 0],
        n_states=3,
        duration=150.0,
        learning_rate=0.5,
        gamma=0.9,
    )
    assert res["deltas"] == pytest.approx([1.0, 0.45, 0.2025], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0, 0.45, 0.2025], abs=1e-12)
    _close(
        res["q_table"],
        [[0.0, 0.10125], [0.225, 0.0], [0.5, 0.0]],
    )


def test_forward_chain_hand_derivation():
    res = _sarsa(
        [0.0, 50.0, 100.0],
        [0, 1, 2],
        [1, 0, 0],
        [0.0, 0.0, 1.0],
        [1, 2, None],
        [0, 0, None],
        n_states=3,
        duration=150.0,
        learning_rate=0.5,
        gamma=0.9,
    )
    # Only the final event bootstraps from zero, so the earlier errors are 0.
    assert res["deltas"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-12)
    _close(
        res["q_table"],
        [[0.0, 0.0], [0.0, 0.0], [0.5, 0.0]],
    )


def test_forward_chain_with_nonzero_initial_values():
    res = _sarsa(
        [0.0, 50.0, 100.0],
        [0, 1, 2],
        [1, 0, 0],
        [0.0, 0.0, 1.0],
        [1, 2, None],
        [0, 0, None],
        n_states=3,
        duration=150.0,
        learning_rate=0.5,
        gamma=0.9,
        q_initial=[[0.0, 0.2], [0.4, 0.0], [0.0, 0.0]],
    )
    # event 0: target = 0.9 * Q[1,0] = 0.36, delta = 0.36 - 0.2 = 0.16
    assert res["deltas"][0] == pytest.approx(0.16, abs=1e-12)
    # event 1: target = 0.9 * Q[2,0] = 0, delta = 0 - 0.4 = -0.4
    assert res["deltas"][1] == pytest.approx(-0.4, abs=1e-12)
    # event 2: target = 1.0, delta = 1.0
    assert res["deltas"][2] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Initial values and returned structure
# ---------------------------------------------------------------------------


def test_q_initial_scalar_fills_all_entries():
    res = _sarsa(
        [0.0], [0], [0], [0.0], [None], [None], q_initial=2.5
    )
    _close(res["q_table"], [[2.25, 2.5], [2.5, 2.5]])
    assert res["deltas"] == pytest.approx([-2.5], abs=1e-12)
    assert res["q_table"][0][0] == pytest.approx(2.25, abs=1e-12)


def test_q_initial_flat_matches_nested():
    flat = _sarsa(
        [0.0], [0], [1], [1.0], [None], [None],
        q_initial=[1.0, 2.0, 3.0, 4.0],
    )
    nested = _sarsa(
        [0.0], [0], [1], [1.0], [None], [None],
        q_initial=[[1.0, 2.0], [3.0, 4.0]],
    )
    _close(flat["q_table"], nested["q_table"])
    assert flat["deltas"] == nested["deltas"]


def test_q_initial_echoed_in_result_as_lists_or_scalar():
    scalar = _sarsa([0.0], [0], [0], [0.0], [None], [None], q_initial=0.5)
    assert scalar["q_initial"] == pytest.approx(0.5)
    nested = _sarsa(
        [0.0], [0], [0], [0.0], [None], [None],
        q_initial=[[1.0, 2.0], [3.0, 4.0]],
    )
    _close(nested["q_initial"], [[1.0, 2.0], [3.0, 4.0]])


def test_q_initial_accepts_numpy_arrays_and_does_not_mutate_them():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    flat = np.array([1.0, 2.0, 3.0, 4.0])
    res = _sarsa([0.0], [0], [0], [1.0], [None], [None], q_initial=arr)
    _sarsa([0.0], [0], [0], [1.0], [None], [None], q_initial=flat)
    _close(arr, [[1.0, 2.0], [3.0, 4.0]])
    _close(flat, [1.0, 2.0, 3.0, 4.0])
    assert res["q_table"][0][0] == pytest.approx(1.0, abs=1e-12)
    assert res["q_table"][0][1] == pytest.approx(2.0, abs=1e-12)


def test_q_table_is_nested_list_of_floats():
    res = _sarsa([0.0], [0], [0], [1.0], [None], [None])
    assert isinstance(res["q_table"], list)
    assert all(isinstance(row, list) for row in res["q_table"])
    assert all(isinstance(v, float) for row in res["q_table"] for v in row)


def test_result_keys_exact():
    res = _sarsa([0.0], [0], [0], [1.0], [None], [None])
    assert set(res) == EXPECTED_KEYS


def test_result_field_types():
    res = _sarsa([0.0, 50.0], [0, 1], [0, 1], [1.0, 0.0], [None, None],
                 [None, None], duration=150.0, n_states=3)
    assert res["event_times"] == [0.0, 50.0]
    assert res["event_steps"] == [0, 500]
    assert res["states"] == [0, 1]
    assert res["actions"] == [0, 1]
    assert res["next_states"] == [None, None]
    assert res["next_actions"] == [None, None]
    assert res["dopamine_deltas"].dtype == float
    assert res["n_states"] == 3
    assert res["n_actions"] == 2
    assert isinstance(res["gamma"], float)
    assert isinstance(res["learning_rate"], float)


def test_result_is_deterministic():
    kwargs = dict(
        event_times=[0.0, 50.0], states=[0, 1], actions=[0, 1],
        rewards=[1.0, 0.5], next_states=[1, None], next_actions=[1, None],
        duration=150.0,
    )
    first = _sarsa(**kwargs)
    second = _sarsa(**kwargs)
    assert first["deltas"] == second["deltas"]
    _close(first["q_table"], second["q_table"])
    assert np.array_equal(first["dopamine_deltas"], second["dopamine_deltas"])


def test_continuation_with_q_table_matches_single_call():
    single = _sarsa(
        [0.0, 50.0], [0, 1], [0, 1], [0.5, 1.0], [1, None], [0, None],
        duration=150.0, learning_rate=0.3,
    )
    first = _sarsa(
        [0.0], [0], [0], [0.5], [1], [0],
        duration=150.0, learning_rate=0.3,
    )
    second = _sarsa(
        [50.0], [1], [1], [1.0], [None], [None],
        duration=150.0, learning_rate=0.3, q_initial=first["q_table"],
    )
    assert second["deltas"] == pytest.approx(
        [single["deltas"][1]], abs=1e-12
    )
    _close(second["q_table"], single["q_table"], atol=1e-12)


def test_q_learning_and_sarsa_share_keys_except_next_actions():
    sarsa_res = _sarsa(
        [0.0], [0], [0], [1.0], [1], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.2]],
    )
    ql_res = q_learning_rpe(
        [0.0], [0], [0], [1.0], [1], 2, 2, 300.0, 0.1,
        q_initial=[[0.0, 0.0], [0.5, 0.2]],
    )
    assert set(sarsa_res) - set(ql_res) == {"next_actions"}
    assert set(ql_res) - set(sarsa_res) == set()


def test_td0_rpe_unchanged_shape():
    res = td0_rpe([0.0], [0], [1.0], [None], 2, 300.0, 0.1)
    assert "actions" not in res
    assert "q_table" not in res


# ---------------------------------------------------------------------------
# Convergence: on-policy SARSA on the 3-state chain
# ---------------------------------------------------------------------------


def _run_chain_episodes(episodes, gamma, learning_rate=0.5):
    table = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    for _ in range(episodes):
        res = _sarsa(
            [0.0, 50.0, 100.0], [0, 1, 2], [1, 0, 0],
            [0.0, 0.0, 1.0], [1, 2, None], [0, 0, None],
            n_states=3, duration=150.0, gamma=gamma,
            learning_rate=learning_rate, q_initial=table,
        )
        table = res["q_table"]
    return table


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.9, 1.0])
def test_sarsa_chain_converges_to_discounted_returns(gamma):
    table = _run_chain_episodes(200, gamma)
    assert table[2][0] == pytest.approx(1.0, abs=1e-9)
    assert table[1][0] == pytest.approx(gamma, abs=1e-9)
    assert table[0][1] == pytest.approx(gamma * gamma, abs=1e-9)


def test_sarsa_greedy_policy_is_optimal():
    table = _run_chain_episodes(200, 0.9)
    assert [int(np.argmax(row)) for row in table] == [1, 0, 0]
    assert [max(row) for row in table] == pytest.approx(
        [0.81, 0.9, 1.0], abs=1e-9
    )


def test_sarsa_reward_scaling_is_linear():
    low = _run_chain_episodes(200, 0.9)
    table = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    for _ in range(200):
        res = _sarsa(
            [0.0, 50.0, 100.0], [0, 1, 2], [1, 0, 0],
            [0.0, 0.0, 2.0], [1, 2, None], [0, 0, None],
            n_states=3, duration=150.0, gamma=0.9,
            learning_rate=0.5, q_initial=table,
        )
        table = res["q_table"]
    for r_low, r_high in zip(low, table):
        _close([2.0 * v for v in r_low], r_high, atol=1e-9)


def test_sarsa_gamma_zero_chain_converges_to_immediate_rewards():
    table = _run_chain_episodes(200, 0.0)
    assert table[2][0] == pytest.approx(1.0, abs=1e-9)
    assert table[1][0] == pytest.approx(0.0, abs=1e-9)
    assert table[0][1] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_actions", [0, -1, True, False, 1.5, "2", None])
def test_invalid_n_actions(n_actions):
    with pytest.raises(ValueError, match="n_actions must be an integer >= 1"):
        _sarsa([0.0], [0], [0], [1.0], [None], [None], n_actions=n_actions)


@pytest.mark.parametrize(
    "bad_rate", [-0.1, 1.1, float("nan"), float("inf"), True, "0.1", None]
)
def test_invalid_learning_rate(bad_rate):
    with pytest.raises(
        ValueError, match="learning_rate must be finite and lie in \\[0, 1\\]"
    ):
        _sarsa(
            [0.0], [0], [0], [1.0], [None], [None], learning_rate=bad_rate
        )


@pytest.mark.parametrize(
    "bad_gamma", [-0.1, 1.1, float("nan"), float("inf"), True, "0.9", None]
)
def test_invalid_gamma(bad_gamma):
    with pytest.raises(
        ValueError, match="gamma must be finite and lie in \\[0, 1\\]"
    ):
        _sarsa([0.0], [0], [0], [1.0], [None], [None], gamma=bad_gamma)


@pytest.mark.parametrize("duration,dt", [(0.0, 0.1), (-1.0, 0.1), (1.0, 0.0), (1.0, -0.1)])
def test_invalid_duration_or_dt(duration, dt):
    with pytest.raises(ValueError):
        _sarsa(
            [0.0], [0], [0], [1.0], [None], [None],
            duration=duration, dt=dt,
        )


@pytest.mark.parametrize("n_states", [0, -1, True, 1.5, "2", None])
def test_invalid_n_states(n_states):
    with pytest.raises(ValueError, match="n_states must be an integer >= 1"):
        _sarsa(
            [0.0], [0], [0], [1.0], [None], [None], n_states=n_states
        )


@pytest.mark.parametrize("bad_time", [-0.1, 300.0, float("nan"), None])
def test_invalid_event_times(bad_time):
    with pytest.raises(ValueError):
        _sarsa(
            [bad_time], [0], [0], [1.0], [None], [None]
        )


@pytest.mark.parametrize(
    "bad_rewards", [[float("nan")], [float("inf")], 1.0]
)
def test_invalid_rewards(bad_rewards):
    with pytest.raises(ValueError):
        _sarsa([0.0], [0], [0], bad_rewards, [None], [None])


def test_invalid_reward_length_raises():
    with pytest.raises(ValueError):
        _sarsa([0.0, 50.0], [0], [0], [1.0], [None], [None])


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
        _sarsa([0.0], states, [0], [1.0], next_states, next_actions)


@pytest.mark.parametrize(
    "bad_actions", [[2], [-1], [0.5], [True], ["0"], [None]]
)
def test_invalid_actions(bad_actions):
    with pytest.raises(ValueError):
        _sarsa([0.0], [0], bad_actions, [1.0], [None], [None])


def test_action_length_mismatch_raises():
    with pytest.raises(ValueError):
        _sarsa([0.0, 50.0], [0, 0], [0], [1.0, 0.0], [None, None], [None, None])


def test_actions_not_sequence_raises():
    with pytest.raises(ValueError):
        _sarsa([0.0], [0], 0, [1.0], [None], [None])


@pytest.mark.parametrize(
    "bad_next_actions", [[2], [-1], [0.5], [True], ["0"]]
)
def test_invalid_next_actions(bad_next_actions):
    with pytest.raises(ValueError):
        _sarsa([0.0], [0], [0], [1.0], [1], bad_next_actions)


def test_next_actions_length_mismatch_raises():
    with pytest.raises(ValueError):
        _sarsa([0.0, 50.0], [0, 0], [0, 0], [1.0, 0.0], [1, None], [0])


def test_next_actions_not_sequence_raises():
    with pytest.raises(ValueError):
        _sarsa([0.0], [0], [0], [1.0], [None], 0)


def test_terminal_next_state_requires_none_next_action():
    with pytest.raises(ValueError, match="must be None"):
        _sarsa([0.0], [0], [0], [1.0], [None], [0])


def test_nonterminal_next_state_requires_next_action():
    with pytest.raises(ValueError, match="non-terminal"):
        _sarsa([0.0], [0], [0], [1.0], [1], [None])


def test_invalid_q_initial_raises():
    with pytest.raises(ValueError):
        _sarsa([0.0], [0], [0], [1.0], [None], [None], q_initial=[1.0, 2.0])
    with pytest.raises(ValueError):
        _sarsa(
            [0.0], [0], [0], [1.0], [None], [None],
            q_initial=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        )
    with pytest.raises(ValueError):
        _sarsa(
            [0.0], [0], [0], [1.0], [None], [None],
            q_initial=float("nan"),
        )
    with pytest.raises(ValueError):
        _sarsa([0.0], [0], [0], [1.0], [None], [None], q_initial="x")


def test_integer_valued_floats_and_numpy_ints_accepted():
    res = _sarsa(
        [np.float64(0.0)], [np.float64(0.0)], [np.float64(0.0)], [1.0],
        [np.int64(1)], [np.int64(1)],
        q_initial=[[0.0, 0.0], [0.5, 0.2]],
    )
    assert res["td_targets"] == pytest.approx([1.0 + 0.9 * 0.2], abs=1e-12)
    assert res["states"] == [0]
    assert res["next_states"] == [1]
    assert res["next_actions"] == [1]


def test_tuple_and_numpy_sequences_accepted():
    res = _sarsa(
        (0.0, 50.0), np.array([0, 1]), np.array([0, 1]),
        np.array([1.0, 0.5]), [1, None], (0, None),
        duration=150.0,
    )
    assert res["deltas"] == pytest.approx([1.0 + 0.9 * 0.0, 0.5], abs=1e-12)


# ---------------------------------------------------------------------------
# Dopamine deltas driving the spiking STDP simulator
# ---------------------------------------------------------------------------


def _zero_signal():
    return _sarsa(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None], [None, None],
        learning_rate=0.5, duration=150.0,
    )


def _positive_signal(reward=0.02):
    return _sarsa(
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
        return _sarsa(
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


def test_learning_rate_does_not_change_delta_for_terminal_event():
    trained = _sarsa(
        [50.0], [0], [0], [0.02], [None], [None],
        learning_rate=0.9, duration=150.0,
    )
    untrained = _sarsa(
        [50.0], [0], [0], [0.02], [None], [None],
        learning_rate=0.0, duration=150.0,
    )
    assert np.array_equal(
        trained["dopamine_deltas"], untrained["dopamine_deltas"]
    )


def _core_signal(duration=120.0):
    return _sarsa(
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


def test_conductance_stdp_accepts_sarsa_deltas():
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
