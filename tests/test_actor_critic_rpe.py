"""Tests for the tabular one-step actor-critic and its dopamine deltas."""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import _sample_network_weights
from spiking_lab.plasticity import _simulate_stdp_dynamics, simulate_lif_network_stdp
from spiking_lab.reward import actor_critic_rpe, td0_rpe

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)

EXPECTED_KEYS = {
    "event_times", "event_steps", "states", "actions", "next_states",
    "rewards", "deltas", "td_targets", "values_before", "values_after",
    "value_table", "dopamine_deltas", "action_probs", "policy_before",
    "policy_after", "policy_table", "preference_table", "n_states",
    "n_actions", "duration", "dt", "gamma", "actor_lr", "critic_lr",
    "value_initial", "preference_initial",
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


def _ac(
    event_times, states, actions, rewards, next_states,
    n_states=2, n_actions=2, duration=300.0, dt=0.1, **kwargs,
):
    return actor_critic_rpe(
        event_times, states, actions, rewards, next_states,
        n_states, n_actions, duration, dt, **kwargs,
    )


# ---------------------------------------------------------------------------
# Hand-derived update rules
# ---------------------------------------------------------------------------


def test_single_event_hand_derivation():
    res = _ac([50.0], [0], [1], [1.0], [None])
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["values_after"] == pytest.approx([0.1], abs=1e-12)
    assert res["value_table"] == pytest.approx([0.1, 0.0], abs=1e-12)
    assert res["action_probs"] == pytest.approx([0.5], abs=1e-12)
    assert res["policy_before"][0] == pytest.approx([0.5, 0.5], abs=1e-12)
    # grad log pi(a=1) = [0, 1] - [0.5, 0.5] = [-0.5, 0.5]
    assert res["policy_after"][0] == pytest.approx(
        _softmax([-0.05, 0.05]), abs=1e-12
    )
    assert res["policy_table"][1] == pytest.approx([0.5, 0.5], abs=1e-12)
    _close(res["preference_table"], [[-0.05, 0.05], [0.0, 0.0]])
    assert res["event_steps"] == [500]
    assert len(res["dopamine_deltas"]) == 3000
    assert res["dopamine_deltas"][500] == pytest.approx(1.0, abs=1e-12)
    assert np.count_nonzero(res["dopamine_deltas"]) == 1


def test_single_event_action_zero_hand_derivation():
    res = _ac([50.0], [0], [0], [1.0], [None])
    assert res["policy_after"][0] == pytest.approx(
        _softmax([0.05, -0.05]), abs=1e-12
    )
    assert res["preference_table"][0] == pytest.approx([0.05, -0.05], abs=1e-12)
    assert res["action_probs"] == pytest.approx([0.5], abs=1e-12)


def test_single_event_three_actions_hand_derivation():
    res = _ac([50.0], [0], [2], [1.0], [None], n_actions=3, actor_lr=0.3)
    assert res["action_probs"] == pytest.approx([1.0 / 3.0], abs=1e-12)
    assert res["preference_table"][0] == pytest.approx(
        [-0.1, -0.1, 0.2], abs=1e-12
    )
    assert res["policy_after"][0] == pytest.approx(
        _softmax([-0.1, -0.1, 0.2]), abs=1e-12
    )


def test_preference_initial_changes_policy_before_and_after():
    res = _ac(
        [50.0], [0], [0], [1.0], [None],
        actor_lr=0.5, critic_lr=0.0,
        preference_initial=[[0.0, 1.0], [0.0, 0.0]],
    )
    pi0 = _softmax([0.0, 1.0])
    assert res["policy_before"][0] == pytest.approx(pi0, abs=1e-12)
    assert res["action_probs"] == pytest.approx([pi0[0]], abs=1e-12)
    updated = [0.0 + 0.5 * (1 - pi0[0]), 1.0 + 0.5 * (0 - pi0[1])]
    assert res["policy_after"][0] == pytest.approx(_softmax(updated), abs=1e-12)
    assert res["policy_table"][1] == pytest.approx([0.5, 0.5], abs=1e-12)


def test_policy_row_is_softmax_of_preference():
    res = _ac(
        [50.0], [1], [0], [0.5], [None], n_states=2, n_actions=3,
        preference_initial=[0.0, 1.0, 2.0, -1.0, 0.5, 0.25],
        actor_lr=0.2, critic_lr=0.0,
    )
    assert res["policy_before"][0] == pytest.approx(
        _softmax([-1.0, 0.5, 0.25]), abs=1e-12
    )


def test_delta_uses_pre_update_values():
    res = _ac(
        [50.0, 100.0], [0, 0], [0, 0], [1.0, 0.0], [0, 1],
        actor_lr=0.0, critic_lr=0.1,
    )
    # event 1: V0 = 0 -> delta = 1 + 0.9*V0 - 0 = 1; V0 = 0.1
    # event 2: target = 0 + 0.9*V1 = 0; delta = 0 - 0.1 = -0.1; V0 = 0.09
    assert res["deltas"] == pytest.approx([1.0, -0.1], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0, 0.0], abs=1e-12)
    assert res["values_before"] == pytest.approx([0.0, 0.1], abs=1e-12)
    assert res["values_after"] == pytest.approx([0.1, 0.09], abs=1e-12)
    assert res["value_table"] == pytest.approx([0.09, 0.0], abs=1e-12)


def test_terminal_event_does_not_bootstrap():
    res = _ac(
        [50.0], [0], [0], [1.0], [None],
        actor_lr=0.0, critic_lr=0.1, value_initial=[0.5, 0.2],
    )
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.5], abs=1e-12)
    assert res["values_after"] == pytest.approx([0.55], abs=1e-12)


def test_nonterminal_event_bootstraps_next_state_value():
    res = _ac(
        [50.0], [0], [0], [1.0], [1],
        actor_lr=0.0, critic_lr=0.1, value_initial=[0.5, 0.2],
    )
    assert res["td_targets"] == pytest.approx([1.18], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.68], abs=1e-12)
    assert res["values_after"] == pytest.approx([0.568], abs=1e-12)
    assert res["value_table"] == pytest.approx([0.568, 0.2], abs=1e-12)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("critic_lr", [0.0, 0.1, 0.5, 1.0])
def test_actor_lr_zero_matches_td0(gamma, critic_lr):
    times = [50.0, 120.0, 200.0]
    states = [0, 1, 0]
    actions = [1, 0, 1]
    rewards = [0.02, 0.02, 0.0]
    next_states = [1, 0, None]
    ac = _ac(
        times, states, actions, rewards, next_states,
        actor_lr=0.0, critic_lr=critic_lr, gamma=gamma,
    )
    td = td0_rpe(
        times, states, rewards, next_states, 2, 300.0, 0.1,
        gamma=gamma, value_lr=critic_lr,
    )
    assert np.allclose(ac["deltas"], td["deltas"], rtol=0, atol=1e-15)
    assert np.allclose(ac["td_targets"], td["td_targets"], rtol=0, atol=1e-15)
    assert np.allclose(ac["values_before"], td["values_before"], rtol=0, atol=1e-15)
    assert np.allclose(ac["values_after"], td["values_after"], rtol=0, atol=1e-15)
    assert np.allclose(ac["value_table"], td["value_table"], rtol=0, atol=1e-15)
    assert np.allclose(
        ac["dopamine_deltas"], td["dopamine_deltas"], rtol=0, atol=1e-15
    )


def test_actor_lr_zero_keeps_policy():
    res = _ac(
        [50.0, 120.0], [0, 1], [1, 0], [1.0, -0.5], [None, None],
        actor_lr=0.0, critic_lr=0.5,
        preference_initial=[[0.0, 1.0], [0.3, -0.2]],
    )
    assert res["policy_table"][0] == pytest.approx(_softmax([0.0, 1.0]), abs=1e-12)
    assert res["policy_table"][1] == pytest.approx(_softmax([0.3, -0.2]), abs=1e-12)
    _close(res["preference_table"], [[0.0, 1.0], [0.3, -0.2]])


def test_critic_lr_zero_keeps_values():
    res = _ac(
        [50.0, 120.0], [0, 1], [1, 0], [1.0, 0.25], [None, None],
        actor_lr=0.5, critic_lr=0.0,
        value_initial=[0.2, 0.4],
        preference_initial=[[0.0, 1.0], [0.3, -0.2]],
    )
    assert res["value_table"] == pytest.approx([0.2, 0.4], abs=1e-12)
    assert res["deltas"] == pytest.approx([1.0 - 0.2, 0.25 - 0.4], abs=1e-12)
    assert res["values_after"] == pytest.approx([0.2, 0.4], abs=1e-12)
    # policy still moved using those deltas
    assert res["policy_table"][0] != pytest.approx([0.0, 1.0], abs=1e-12)
    assert res["policy_table"][1] != pytest.approx(_softmax([0.3, -0.2]), abs=1e-12)


def test_both_rates_zero_deltas_are_immediate_errors():
    res = _ac(
        [50.0, 120.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        actor_lr=0.0, critic_lr=0.0, gamma=0.9,
        value_initial=[0.5, 0.2],
    )
    # event 1: target = 0 + 0.9*0.2 = 0.18, delta = 0.18 - 0.5 = -0.32
    # event 2: target = 1.0, delta = 1.0 - 0.2 = 0.8
    assert res["deltas"] == pytest.approx([-0.32, 0.8], abs=1e-12)
    assert res["td_targets"] == pytest.approx([0.18, 1.0], abs=1e-12)
    assert res["value_table"] == pytest.approx([0.5, 0.2], abs=1e-12)
    _close(res["preference_table"], [[0.0, 0.0], [0.0, 0.0]])


def test_value_update_only_visited_state():
    res = _ac(
        [50.0], [1], [0], [1.0], [None],
        actor_lr=0.0, critic_lr=0.1, value_initial=[0.3, 0.4],
    )
    assert res["value_table"] == pytest.approx([0.3, 0.46], abs=1e-12)


def test_policy_update_only_visited_state_and_zero_delta_no_update():
    res = _ac(
        [50.0, 150.0], [0, 1], [1, 0], [1.0, 0.0], [None, None],
        actor_lr=0.2, critic_lr=0.0,
    )
    # event 1 at state 0: delta = 1.0 -> state 0 moves; state 1 untouched
    # event 2 at state 1: delta = 0.0 - V(1)=0 -> no update
    assert res["policy_table"][0] == pytest.approx(_softmax([-0.1, 0.1]), abs=1e-12)
    assert res["policy_table"][1] == pytest.approx([0.5, 0.5], abs=1e-12)
    _close(res["preference_table"], [[-0.1, 0.1], [0.0, 0.0]])


def test_gamma_zero_uses_immediate_reward():
    res = _ac(
        [50.0], [0], [0], [2.0], [1],
        actor_lr=0.0, critic_lr=0.5, gamma=0.0, value_initial=[0.5, 0.9],
    )
    assert res["td_targets"] == pytest.approx([2.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([1.5], abs=1e-12)
    assert res["value_table"] == pytest.approx([1.25, 0.9], abs=1e-12)


def test_event_order_matters():
    forward = _ac(
        [50.0, 150.0], [0, 1], [0, 1], [0.0, 1.0], [1, None],
        actor_lr=0.0, critic_lr=0.5,
    )
    reverse = _ac(
        [50.0, 150.0], [1, 0], [1, 0], [1.0, 0.0], [None, 1],
        actor_lr=0.0, critic_lr=0.5,
    )
    assert forward["deltas"] == pytest.approx([0.0, 1.0], abs=1e-12)
    assert reverse["deltas"] == pytest.approx([1.0, 0.45], abs=1e-12)
    assert forward["value_table"] == pytest.approx([0.0, 0.5], abs=1e-12)
    assert reverse["value_table"] == pytest.approx([0.225, 0.5], abs=1e-12)


def test_duplicate_events_sum_dopamine():
    res = _ac(
        [50.0, 50.0], [0, 0], [0, 1], [0.5, 1.0], [None, None],
        actor_lr=0.0, critic_lr=0.0,
    )
    assert res["deltas"] == pytest.approx([0.5, 1.0], abs=1e-12)
    assert res["dopamine_deltas"][500] == pytest.approx(1.5, abs=1e-12)
    assert np.count_nonzero(res["dopamine_deltas"]) == 1


def test_step_mapping_rounds_and_clips():
    res = _ac(
        [50.04, 50.06, 199.96], [0, 0, 0], [0, 0, 0], [1.0, 2.0, 4.0],
        [None, None, None], actor_lr=0.0, critic_lr=0.0, duration=200.0,
    )
    assert res["event_steps"] == [500, 501, 1999]
    assert res["dopamine_deltas"][500] == pytest.approx(1.0, abs=1e-12)
    assert res["dopamine_deltas"][501] == pytest.approx(2.0, abs=1e-12)
    assert res["dopamine_deltas"][1999] == pytest.approx(4.0, abs=1e-12)


def test_empty_events():
    res = _ac([], [], [], [], [], preference_initial=[[0.0, 1.0], [1.0, 0.0]])
    assert res["deltas"] == []
    assert res["td_targets"] == []
    assert res["values_before"] == []
    assert res["action_probs"] == []
    assert res["policy_before"] == []
    assert res["event_times"] == []
    assert res["event_steps"] == []
    assert res["states"] == []
    assert res["actions"] == []
    assert res["policy_table"][0] == pytest.approx(_softmax([0.0, 1.0]), abs=1e-12)
    assert res["value_table"] == [0.0, 0.0]
    assert len(res["dopamine_deltas"]) == 3000
    assert np.count_nonzero(res["dopamine_deltas"]) == 0
    assert res["n_actions"] == 2


def test_rows_sum_to_one_and_are_finite():
    res = _ac(
        [10.0, 40.0, 90.0, 130.0], [0, 1, 0, 1], [1, 1, 0, 1],
        [0.5, -0.2, 0.1, 1.0], [None, None, None, None],
        actor_lr=0.4, critic_lr=0.4,
    )
    table = np.asarray(res["policy_table"], dtype=float)
    assert np.all(np.isfinite(table))
    assert np.allclose(table.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(table >= 0.0)
    for before, after in zip(res["policy_before"], res["policy_after"]):
        assert np.allclose(np.sum(before), 1.0, atol=1e-12)
        assert np.allclose(np.sum(after), 1.0, atol=1e-12)
    for index in range(4):
        a = res["actions"][index]
        assert res["action_probs"][index] == pytest.approx(
            res["policy_before"][index][a], abs=1e-12
        )


def test_result_is_deterministic():
    first = _ac(
        [50.0, 120.0], [0, 1], [1, 0], [1.0, -0.25], [1, None],
        actor_lr=0.3, critic_lr=0.2, preference_initial=[[0.2, -0.1], [0.0, 0.4]],
    )
    second = _ac(
        [50.0, 120.0], [0, 1], [1, 0], [1.0, -0.25], [1, None],
        actor_lr=0.3, critic_lr=0.2, preference_initial=[[0.2, -0.1], [0.0, 0.4]],
    )
    for key in EXPECTED_KEYS:
        if isinstance(first[key], np.ndarray):
            assert np.array_equal(first[key], second[key]), key
        else:
            assert first[key] == second[key], key


def test_result_keys_exact():
    res = _ac([50.0], [0], [1], [1.0], [None])
    assert set(res.keys()) == EXPECTED_KEYS


# ---------------------------------------------------------------------------
# Policy gradient direction, contextual bandit convergence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reward", [1.0, -1.0, 0.0], ids=["positive", "negative", "zero"]
)
def test_reward_moves_chosen_action_probability(reward):
    res = _ac(
        [50.0], [0], [1], [reward], [None],
        actor_lr=0.5, critic_lr=0.0,
    )
    before = res["policy_before"][0][1]
    after = res["policy_after"][0][1]
    if reward > 0:
        assert after > before
    elif reward < 0:
        assert after < before
    else:
        assert after == pytest.approx(before, abs=1e-12)


BANDIT_REWARD = [[0.0, 1.0], [1.0, 0.0]]


def _run_bandit(episodes, actor_lr=0.3, critic_lr=0.3, gamma=0.9):
    preferences = 0.0
    values = 0.0
    result = None
    for _ in range(episodes):
        times = [50.0, 100.0, 150.0, 200.0]
        states = [0, 0, 1, 1]
        actions = [0, 1, 0, 1]
        rewards = [BANDIT_REWARD[s][a] for s, a in zip(states, actions)]
        result = actor_critic_rpe(
            times, states, actions, rewards, [None] * 4,
            2, 2, 300.0, 0.1,
            gamma=gamma, actor_lr=actor_lr, critic_lr=critic_lr,
            value_initial=values, preference_initial=preferences,
        )
        preferences = result["preference_table"]
        values = result["value_table"]
    return result


@pytest.mark.parametrize(
    "episodes, actor_lr, critic_lr",
    [
        (50, 0.3, 0.3),
        (100, 0.3, 0.3),
        (300, 0.3, 0.3),
        (300, 0.5, 0.5),
    ],
)
def test_contextual_bandit_prefers_good_action(episodes, actor_lr, critic_lr):
    result = _run_bandit(episodes, actor_lr=actor_lr, critic_lr=critic_lr)
    table = result["policy_table"]
    assert 0.0 <= table[0][0] <= 1.0
    assert table[0][1] > table[0][0]
    assert table[1][0] > table[1][1]
    assert table[0][1] > 0.75
    assert table[1][0] > 0.75


def test_contextual_bandit_policy_probabilities_shift_after_training():
    early = _run_bandit(1)
    late = _run_bandit(300)
    assert late["policy_table"][0][1] > early["policy_table"][0][1]
    assert late["policy_table"][1][0] > early["policy_table"][1][0]


# ---------------------------------------------------------------------------
# Preference initial: ABI forms and validation
# ---------------------------------------------------------------------------


def test_preference_initial_scalar_fills_all_entries():
    res = _ac(
        [50.0], [0], [0], [0.0], [None], preference_initial=2.0,
        actor_lr=0.0, critic_lr=0.0,
    )
    _close(res["preference_table"], [[2.0, 2.0], [2.0, 2.0]])
    assert res["policy_table"][0] == pytest.approx([0.5, 0.5], abs=1e-12)
    assert res["preference_initial"] == pytest.approx(2.0, abs=1e-12)


def test_preference_initial_flat_matches_nested():
    flat = _ac(
        [50.0], [0], [0], [0.0], [None], actor_lr=0.0, critic_lr=0.0,
        preference_initial=[0.0, 1.0, 2.0, 0.0],
    )
    nested = _ac(
        [50.0], [0], [0], [0.0], [None], actor_lr=0.0, critic_lr=0.0,
        preference_initial=[[0.0, 1.0], [2.0, 0.0]],
    )
    _close(flat["policy_table"], nested["policy_table"])
    _close(flat["preference_table"], [[0.0, 1.0], [2.0, 0.0]])
    assert isinstance(flat["preference_initial"], list)
    assert len(flat["preference_initial"]) == 4
    assert isinstance(nested["preference_initial"], list)
    assert isinstance(nested["preference_initial"][0], list)
    _close(nested["preference_initial"], [[0.0, 1.0], [2.0, 0.0]])


def test_preference_initial_large_values_are_stable():
    res = _ac(
        [50.0], [0], [0], [0.0], [None], actor_lr=0.0, critic_lr=0.0,
        preference_initial=[[1000.0, 0.0], [0.0, 1000.0]],
    )
    table = np.asarray(res["policy_table"], dtype=float)
    assert np.all(np.isfinite(table))
    assert table[0] == pytest.approx([1.0, 0.0], abs=1e-12)
    assert table[1] == pytest.approx([0.0, 1.0], abs=1e-12)


@pytest.mark.parametrize(
    "bad",
    [
        [0.0, 1.0, 2.0],            # flat wrong length for 2x2
        [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]],  # wrong 2-D shape
        [[[0.0, 1.0], [1.0, 0.0]]],  # 3-D
        [0.0, np.inf, 0.0, 1.0],     # non-finite flat
        [0.0, np.nan, 0.0, 1.0],     # NaN flat
        np.nan,                     # non-finite scalar
        [[0.0, np.inf], [0.0, 0.0]],  # non-finite 2-D
        "x",                        # non-numeric
        [0.0, 1.0, "a", 0.0],       # non-numeric element
    ],
)
def test_invalid_preference_initial_raises(bad):
    with pytest.raises(ValueError):
        _ac([50.0], [0], [0], [0.0], [None], preference_initial=bad)


# ---------------------------------------------------------------------------
# Value initial forms and validation
# ---------------------------------------------------------------------------


def test_value_initial_sequence_used_by_critic():
    res = _ac(
        [50.0], [0], [1], [1.0], [None],
        actor_lr=0.0, critic_lr=0.5, value_initial=[0.5, 0.2],
    )
    assert res["deltas"] == pytest.approx([0.5], abs=1e-12)
    assert res["value_table"] == pytest.approx([0.75, 0.2], abs=1e-12)


@pytest.mark.parametrize(
    "bad",
    [
        [0.0],                    # wrong sequence length
        [0.0, 0.0, 0.0],
        [0.0, np.nan],
        [0.0, np.inf],
        "x",
    ],
)
def test_invalid_value_initial_raises(bad):
    with pytest.raises(ValueError):
        _ac(
            [50.0], [0], [1], [1.0], [None],
            value_initial=bad, critic_lr=0.1,
        )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_actions", [0, -2, 1.0, 2.5, True, False, "2", None])
def test_invalid_n_actions(n_actions):
    with pytest.raises(ValueError):
        actor_critic_rpe(
            [50.0], [0], [0], [1.0], [None], 2, n_actions, 200.0, 0.1
        )


@pytest.mark.parametrize("rate_name", ["actor_lr", "critic_lr"])
@pytest.mark.parametrize("bad", [-0.1, 1.0001, np.nan, np.inf, -np.inf])
def test_invalid_learning_rates(rate_name, bad):
    with pytest.raises(ValueError):
        _ac([50.0], [0], [0], [1.0], [None], **{rate_name: bad})


@pytest.mark.parametrize(
    "bad_actions",
    [
        [2],            # out of range
        [-1],           # negative
        [1.5],          # non-integer
        [True],         # bool rejected
        [None],         # non-integer
        ["0"],          # string rejected
    ],
)
def test_invalid_actions(bad_actions):
    with pytest.raises(ValueError):
        _ac(
            [50.0], [0], bad_actions, [1.0], [None],
            n_states=2, n_actions=2,
        )


def test_action_length_mismatch_raises():
    with pytest.raises(ValueError, match="actions must have the same length"):
        _ac([50.0, 80.0], [0, 0], [0], [1.0, 0.0], [None, None])


def test_actions_not_sequence_raises():
    with pytest.raises(ValueError, match="actions must be a sequence"):
        _ac([50.0], [0], 1, [1.0], [None])


@pytest.mark.parametrize("bad_gamma", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_gamma(bad_gamma):
    with pytest.raises(ValueError):
        _ac([50.0], [0], [0], [1.0], [None], gamma=bad_gamma)


@pytest.mark.parametrize(
    "duration, dt",
    [(0.0, 0.1), (-10.0, 0.1), (200.0, 0.0), (200.0, -0.1)],
)
def test_invalid_duration_or_dt(duration, dt):
    with pytest.raises(ValueError):
        _ac([50.0], [0], [0], [1.0], [None], duration=duration, dt=dt)


@pytest.mark.parametrize("n_states", [0, -1, 1.5, True, "2"])
def test_invalid_n_states(n_states):
    with pytest.raises(ValueError):
        _ac([50.0], [0], [0], [1.0], [None], n_states=n_states)


@pytest.mark.parametrize("bad_time", [-1.0, 200.0, 250.0, np.nan])
def test_invalid_event_times(bad_time):
    with pytest.raises(ValueError):
        _ac([bad_time], [0], [0], [1.0], [None], duration=200.0)


@pytest.mark.parametrize(
    "rewards",
    [[], [1.0, 0.0], [np.nan], [np.inf], "x"],
)
def test_invalid_rewards(rewards):
    with pytest.raises(ValueError):
        _ac([50.0], [0], [0], rewards, [None])


def test_invalid_reward_length_raises():
    with pytest.raises(ValueError, match="rewards must have the same length"):
        _ac([50.0, 80.0], [0, 0], [0, 0], [1.0], [None, None])


@pytest.mark.parametrize("states, next_states", [
    ([2], [None]),
    ([-1], [None]),
    ([0], [2]),
    ([0], [-1]),
    ([0.5], [None]),
    ([True], [None]),
    (["x"], [None]),
])
def test_invalid_states_or_next_states(states, next_states):
    with pytest.raises(ValueError):
        _ac([50.0], states, [0], [1.0], next_states)


# ---------------------------------------------------------------------------
# Dopamine deltas driving the spiking STDP simulator
# ---------------------------------------------------------------------------


def _zero_reward_signal():
    return _ac(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None],
        actor_lr=0.5, critic_lr=0.5, duration=150.0,
    )


def _positive_signal(reward=0.02):
    return _ac(
        [50.0], [0], [0], [reward], [None], actor_lr=0.1, critic_lr=0.0,
        duration=150.0,
    )


def _negative_signal(reward=-0.02):
    return _ac(
        [50.0], [0], [0], [reward], [None], actor_lr=0.1, critic_lr=0.0,
        duration=150.0,
    )


def test_zero_delta_gates_all_plasticity():
    signal = _zero_reward_signal()
    assert np.count_nonzero(signal["dopamine_deltas"]) == 0
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    assert result["weight_updates"] == 0
    assert np.allclose(
        result["weights"].toarray() if sparse.issparse(result["weights"]) else result["weights"],
        result["initial_weights"].toarray() if sparse.issparse(result["initial_weights"]) else result["initial_weights"],
    )
    assert result["spike_neurons"].size > 0


def test_positive_reward_drives_updates_and_grows_weights():
    signal = _positive_signal(0.02)
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    assert signal["dopamine_deltas"][500] == pytest.approx(0.02, abs=1e-12)
    assert result["weight_updates"] > 0
    delta = result["weight_delta"]
    assert np.any(_dense(delta) != 0.0)
    assert np.all(np.isfinite(
        result["weights"].toarray() if sparse.issparse(result["weights"]) else result["weights"]
    ))


def test_negative_delta_mirrors_positive():
    base = _base_weights()
    def _signal(reward):
        return _ac(
            [30.0], [0], [0], [reward], [None],
            actor_lr=0.0, critic_lr=0.0, duration=120.0, dt=0.1,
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
    pos_sum = float(np.sum(_dense(positive["weight_delta"])))
    neg_sum = float(np.sum(_dense(negative["weight_delta"])))
    assert pos_sum + neg_sum == pytest.approx(0.0, abs=1e-12)
    assert np.array_equal(positive["spike_neurons"], negative["spike_neurons"])


def test_actor_lr_zero_ac_policy_does_not_affect_network_deltas():
    trained = _ac(
        [50.0], [0], [0], [0.02], [None], actor_lr=0.9, critic_lr=0.0,
        duration=150.0,
    )
    untrained = _ac(
        [50.0], [0], [0], [0.02], [None], actor_lr=0.0, critic_lr=0.0,
        duration=150.0,
    )
    assert np.array_equal(trained["dopamine_deltas"], untrained["dopamine_deltas"])
    first = simulate_lif_network_stdp(**SMALL, dopamine_deltas=trained["dopamine_deltas"])
    second = simulate_lif_network_stdp(**SMALL, dopamine_deltas=untrained["dopamine_deltas"])
    assert first["weight_updates"] == second["weight_updates"]
    assert np.allclose(
        first["weights"].toarray() if sparse.issparse(first["weights"]) else first["weights"],
        second["weights"].toarray() if sparse.issparse(second["weights"]) else second["weights"],
    )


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


def _dense(value):
    return value.toarray() if sparse.issparse(value) else value


def _core_signal(duration=120.0):
    return _ac(
        [30.0, 70.0], [0, 0], [0, 1], [0.02, 0.0], [None, None],
        actor_lr=0.1, critic_lr=0.0, duration=duration, dt=0.1,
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


def test_all_metrics_finite():
    signal = _core_signal(150.0)
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    for key in ("weights", "weight_delta", "v_final", "rates", "counts"):
        arr = _dense(result[key])
        assert np.all(np.isfinite(arr)), key
    for key in ("weight_updates",):
        assert np.isfinite(result[key])
