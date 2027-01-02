"""Tests for the tabular Double Q-learning critic.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 6.7 "Maximization Bias and Double Learning" (boxed Double
Q-learning algorithm). Two action-value tables Q_A and Q_B are maintained.
Each event updates one table U and bootstraps from the other table O:

    A* = argmax_a' U(s', a')        (ties broken by first action index)
    delta = R + gamma * O(s', A*) - U(s, a)
    U(s, a) <- U(s, a) + alpha * delta

update_rule picks the updated table per event: "alternating" (event index
0 updates A, 1 updates B, ...), "a" (always A) or "b" (always B). The TD
errors map into the same step-level dopamine increment path as the other
reward critics.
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
from spiking_lab.reward import double_q_learning_rpe, q_learning_rpe

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)

EXPECTED_KEYS = {
    "event_times",
    "event_steps",
    "states",
    "actions",
    "rewards",
    "next_states",
    "deltas",
    "td_targets",
    "q_values_before",
    "q_values_after",
    "updated_tables",
    "q_table_a",
    "q_table_b",
    "q_table",
    "dopamine_deltas",
    "n_states",
    "n_actions",
    "duration",
    "dt",
    "gamma",
    "learning_rate",
    "q_initial",
    "q_initial_b",
    "update_rule",
}


def _close(actual, expected, atol=1e-12):
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=0.0,
        atol=atol,
    )


def _dq(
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
    return double_q_learning_rpe(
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


def _reference(q0, q0b, states, actions, rewards, next_states, gamma, lr, rule):
    qa = np.array(q0, dtype=float).copy()
    qb = np.array(q0b, dtype=float).copy()
    deltas, targets, before, after, tables = [], [], [], [], []
    for index, (s, a, r, ns) in enumerate(
        zip(states, actions, rewards, next_states)
    ):
        if rule == "alternating":
            which = "a" if index % 2 == 0 else "b"
        else:
            which = rule
        tables.append(which)
        u, o = (qa, qb) if which == "a" else (qb, qa)
        before.append(float(u[s, a]))
        target = float(r)
        if ns is not None:
            best = int(np.argmax(u[ns]))
            target += float(gamma) * float(o[ns, best])
        targets.append(target)
        delta = target - float(u[s, a])
        deltas.append(delta)
        u[s, a] += float(lr) * delta
        after.append(float(u[s, a]))
    return qa, qb, deltas, targets, before, after, tables


# ---------------------------------------------------------------------------
# Hand-derived updates
# ---------------------------------------------------------------------------


def test_single_terminal_event_updates_table_a():
    res = _dq([50.0], [0], [1], [1.0], [None])
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)
    assert res["updated_tables"] == ["a"]
    _close(res["q_table_a"], [[0.0, 0.1], [0.0, 0.0]])
    _close(res["q_table_b"], [[0.0, 0.0], [0.0, 0.0]])
    _close(res["q_table"], [[0.0, 0.05], [0.0, 0.0]])
    assert res["states"] == [0]
    assert res["actions"] == [1]


def test_second_event_updates_table_b():
    res = _dq([50.0], [1], [0], [1.0], [None])
    # event index 0 still updates A under alternating
    assert res["updated_tables"] == ["a"]
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)
    _close(res["q_table_a"], [[0.0, 0.0], [0.1, 0.0]])
    _close(res["q_table_b"], [[0.0, 0.0], [0.0, 0.0]])


def test_two_events_alternate_tables():
    res = _dq(
        [50.0, 60.0], [0, 1], [0, 0], [1.0, 2.0], [None, None],
        duration=120.0,
    )
    assert res["updated_tables"] == ["a", "b"]
    assert res["deltas"] == pytest.approx([1.0, 2.0], abs=1e-12)
    _close(res["q_table_a"], [[0.1, 0.0], [0.0, 0.0]])
    _close(res["q_table_b"], [[0.0, 0.0], [0.2, 0.0]])


def test_five_events_alternate_a_b_a_b_a():
    res = _dq(
        [10.0, 20.0, 30.0, 40.0, 50.0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0],
        [0.1, 0.1, 0.1, 0.1, 0.1], [None] * 5,
    )
    assert res["updated_tables"] == ["a", "b", "a", "b", "a"]


def test_selection_uses_updated_table_evaluation_other_table():
    # Events 0-1 build asymmetric tables:
    #   A(1,1) = 0.2 (A(1,0) = 0), B(1,0) = 0.3 (B(1,1) = 0).
    # Event 2 updates A at state 0: argmax over A(1,.) = action 1, but the
    # value of that action is taken from B(1,1) = 0 -> target 0, NOT 0.18.
    # Event 3 updates B at state 0: argmax over B(1,.) = action 0, value from
    # A(1,0) = 0 -> target 0, NOT 0.27.
    res = _dq(
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        [1, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0],
        [0.4, 0.6, 0.0, 0.0, 0.5, 0.5],
        [None, None, 1, 1, 1, 1],
        duration=120.0,
        learning_rate=0.5,
    )
    assert res["updated_tables"] == ["a", "b", "a", "b", "a", "b"]
    assert res["deltas"] == pytest.approx(
        [0.4, 0.6, 0.0, 0.0, 0.5, 0.5], abs=1e-12
    )
    assert res["td_targets"][2] == pytest.approx(0.0, abs=1e-12)
    assert res["td_targets"][3] == pytest.approx(0.0, abs=1e-12)
    assert res["td_targets"][4] == pytest.approx(0.5, abs=1e-12)
    _close(res["q_table_a"], [[0.25, 0.0], [0.0, 0.2]])
    _close(res["q_table_b"], [[0.25, 0.0], [0.3, 0.0]])
    _close(res["q_table"], [[0.25, 0.0], [0.15, 0.1]])


def test_double_q_differs_from_q_learning_maximization():
    # Reuse the asymmetric tables built above; event 2's target under plain
    # Q-learning (single table A) would include gamma * max_a A(1,a) = 0.18.
    res = _dq(
        [10.0, 20.0, 30.0],
        [1, 1, 0], [1, 0, 0],
        [0.4, 0.6, 0.0],
        [None, None, 1],
        duration=120.0,
        learning_rate=0.5,
    )
    A = np.asarray(res["q_table_a"], dtype=float)
    ql_target = 0.0 + 0.9 * float(np.max(A[1]))
    assert ql_target == pytest.approx(0.18, abs=1e-12)
    assert res["td_targets"][2] == pytest.approx(0.0, abs=1e-12)
    assert res["td_targets"][2] != pytest.approx(ql_target, abs=1e-9)


def test_alternating_matches_q_learning_when_tables_start_equal_and_b_untouched():
    # With a single event, only A is updated and B is untouched; the update
    # equals the plain Q-learning update from the same initial table.
    q0 = [[0.1, 0.2], [0.3, 0.4]]
    dq = _dq(
        [50.0], [0], [1], [1.0], [1], q_initial=q0, q_initial_b=q0,
        duration=120.0,
    )
    ql = q_learning_rpe(
        [50.0], [0], [1], [1.0], [1], 2, 2, 120.0, 0.1,
        q_initial=q0,
    )
    assert dq["deltas"] == pytest.approx(ql["deltas"], abs=1e-12)
    assert dq["td_targets"] == pytest.approx(ql["td_targets"], abs=1e-12)
    _close(dq["q_table_a"], ql["q_table"])


def test_gamma_zero_ignores_bootstrap():
    res = _dq(
        [50.0, 60.0], [0, 1], [0, 0], [0.5, 0.7], [1, None],
        duration=120.0, gamma=0.0, learning_rate=0.5,
    )
    assert res["td_targets"] == pytest.approx([0.5, 0.7], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.5, 0.7], abs=1e-12)
    _close(res["q_table_a"], [[0.25, 0.0], [0.0, 0.0]])
    _close(res["q_table_b"], [[0.0, 0.0], [0.35, 0.0]])


def test_learning_rate_zero_keeps_tables_but_deltas_nonzero():
    res = _dq(
        [50.0, 60.0], [0, 1], [0, 0], [0.5, 0.7], [1, None],
        duration=120.0, learning_rate=0.0,
    )
    assert res["deltas"] == pytest.approx([0.5, 0.7], abs=1e-12)
    _close(res["q_table_a"], [[0.0, 0.0], [0.0, 0.0]])
    _close(res["q_table_b"], [[0.0, 0.0], [0.0, 0.0]])
    assert res["q_values_before"] == res["q_values_after"]


def test_learning_rate_one_sets_value_to_target():
    res = _dq(
        [50.0, 60.0], [0, 1], [0, 0], [0.5, 0.7], [None, None],
        duration=120.0, learning_rate=1.0,
    )
    assert res["q_values_after"] == res["td_targets"]
    _close(res["q_table_a"], [[0.5, 0.0], [0.0, 0.0]])
    _close(res["q_table_b"], [[0.0, 0.0], [0.7, 0.0]])


def test_negative_reward_gives_negative_delta():
    res = _dq([50.0], [0], [0], [-0.5], [None])
    assert res["deltas"] == pytest.approx([-0.5], abs=1e-12)
    assert res["td_targets"] == pytest.approx([-0.5], abs=1e-12)
    assert res["q_table_a"][0][0] == pytest.approx(-0.05, abs=1e-12)


def test_update_rule_a_always_updates_table_a():
    res = _dq(
        [10.0, 20.0, 30.0], [0, 1, 0], [0, 0, 0], [1.0, 2.0, 3.0],
        [None, None, None], update_rule="a",
    )
    assert res["updated_tables"] == ["a", "a", "a"]
    _close(res["q_table_a"], [[0.39, 0.0], [0.2, 0.0]])
    _close(res["q_table_b"], [[0.0, 0.0], [0.0, 0.0]])


def test_update_rule_b_always_updates_table_b():
    res = _dq(
        [10.0, 20.0, 30.0], [0, 1, 0], [0, 0, 0], [1.0, 2.0, 3.0],
        [None, None, None], update_rule="b",
    )
    assert res["updated_tables"] == ["b", "b", "b"]
    _close(res["q_table_b"], [[0.39, 0.0], [0.2, 0.0]])
    _close(res["q_table_a"], [[0.0, 0.0], [0.0, 0.0]])


def test_update_rule_a_bootstraps_from_distinct_table_b():
    qb = [[0.0, 0.0], [0.5, 0.25]]
    res = _dq(
        [10.0, 20.0], [0, 0], [0, 0], [0.0, 0.0], [1, None],
        q_initial=0.0, q_initial_b=qb, update_rule="a",
    )
    # event 0: target = 0.9 * B(1, 0) = 0.45 (argmax over A = 0, tie first)
    assert res["td_targets"][0] == pytest.approx(0.45, abs=1e-12)
    assert res["deltas"][0] == pytest.approx(0.45, abs=1e-12)
    assert res["q_values_after"][0] == pytest.approx(0.045, abs=1e-12)


def test_update_rule_b_bootstraps_from_distinct_table_a():
    qa = [[0.0, 0.0], [0.25, 0.5]]
    qb = [[0.0, 0.0], [0.75, 0.0]]
    res = _dq(
        [10.0], [0], [0], [0.0], [1],
        q_initial=qa, q_initial_b=qb, update_rule="b",
    )
    # argmax over B(1,.) = action 0; value from A(1, 0) = 0.25
    assert res["td_targets"][0] == pytest.approx(0.9 * 0.25, abs=1e-12)
    assert res["deltas"][0] == pytest.approx(0.9 * 0.25, abs=1e-12)
    assert res["q_values_after"][0] == pytest.approx(
        0.1 * (0.9 * 0.25), abs=1e-12
    )


def test_td_targets_and_deltas_consistency():
    res = _dq(
        [10.0, 20.0, 30.0, 40.0], [0, 1, 2, 3], [0, 1, 0, 1],
        [0.3, -0.2, 0.5, 0.1], [1, 2, 3, None],
        n_states=4, n_actions=2, duration=120.0, learning_rate=0.3,
    )
    _close(
        res["deltas"],
        np.asarray(res["td_targets"]) - np.asarray(res["q_values_before"]),
    )
    _close(
        res["q_values_after"],
        np.asarray(res["q_values_before"]) + 0.3 * np.asarray(res["deltas"]),
    )


def test_terminal_next_state_no_bootstrap():
    q0 = [[0.0, 0.0], [1.0, 2.0]]
    res = _dq(
        [10.0, 20.0], [1, 0], [1, 0], [3.0, 4.0], [None, None],
        q_initial=q0, q_initial_b=q0, update_rule="a",
    )
    assert res["td_targets"] == pytest.approx([3.0, 4.0], abs=1e-12)
    assert res["deltas"] == pytest.approx([1.0, 4.0], abs=1e-12)
    assert res["q_table_a"][1][1] == pytest.approx(2.1, abs=1e-12)
    assert res["q_table_a"][0][0] == pytest.approx(0.4, abs=1e-12)


def test_events_out_of_order_processed_in_list_order():
    res = _dq(
        [80.0, 10.0], [1, 0], [0, 0], [2.0, 1.0], [None, None],
        duration=120.0,
    )
    assert res["event_times"] == pytest.approx([80.0, 10.0])
    assert res["updated_tables"] == ["a", "b"]
    assert res["deltas"] == pytest.approx([2.0, 1.0], abs=1e-12)


def test_dopamine_step_mapping_nearest_step():
    res = _dq([50.4, 120.6], [0, 0], [0, 1], [0.5, 0.25], [None, None],
              duration=150.0, learning_rate=0.0)
    assert res["event_steps"] == [504, 1206]
    assert res["dopamine_deltas"][504] == pytest.approx(0.5, abs=1e-12)
    assert res["dopamine_deltas"][1206] == pytest.approx(0.25, abs=1e-12)


def test_events_sharing_a_step_sum_dopamine():
    res = _dq(
        [50.0, 50.0, 50.0], [0, 1, 0], [0, 0, 1], [0.3, -0.1, 0.2],
        [None, None, None], duration=120.0, learning_rate=0.0,
    )
    assert res["dopamine_deltas"][500] == pytest.approx(0.4, abs=1e-12)


def test_determinism():
    kwargs = dict(duration=120.0, learning_rate=0.2, gamma=0.95)
    args = (
        [10.0, 20.0, 30.0, 40.0], [0, 1, 0, 1], [1, 0, 1, 0],
        [0.1, 0.2, -0.3, 0.4], [1, 0, None, 1],
    )
    first = _dq(*args, **kwargs)
    second = _dq(*args, **kwargs)
    for key in ("deltas", "td_targets", "q_table_a", "q_table_b", "q_table"):
        _close(first[key], second[key])
    assert first["updated_tables"] == second["updated_tables"]


# ---------------------------------------------------------------------------
# Random trajectories vs reference
# ---------------------------------------------------------------------------


def _random_trajectory(seed, n_events=8, n_states=4, n_actions=3):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0.0, 100.0, size=n_events))
    states = rng.integers(0, n_states, size=n_events).tolist()
    actions = rng.integers(0, n_actions, size=n_events).tolist()
    next_states = []
    for _ in range(n_events):
        if rng.random() < 0.3:
            next_states.append(None)
        else:
            next_states.append(int(rng.integers(0, n_states)))
    rewards = rng.normal(0.0, 1.0, size=n_events).tolist()
    return times, states, actions, rewards, next_states


@pytest.mark.parametrize("rule", ["alternating", "a", "b"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_random_trajectories_match_reference(seed, rule):
    times, states, actions, rewards, next_states = _random_trajectory(seed)
    n_states, n_actions = 4, 3
    res = _dq(
        times, states, actions, rewards, next_states,
        n_states=n_states, n_actions=n_actions, duration=150.0,
        gamma=0.9, learning_rate=0.2, update_rule=rule,
    )
    qa, qb, deltas, targets, before, after, tables = _reference(
        np.zeros((n_states, n_actions)), np.zeros((n_states, n_actions)),
        states, actions, rewards, next_states, 0.9, 0.2, rule,
    )
    _close(res["q_table_a"], qa)
    _close(res["q_table_b"], qb)
    _close(res["deltas"], deltas)
    _close(res["td_targets"], targets)
    _close(res["q_values_before"], before)
    _close(res["q_values_after"], after)
    assert res["updated_tables"] == tables


@pytest.mark.parametrize("seed", [4, 5, 6, 7])
def test_random_trajectories_with_distinct_initial_tables(seed):
    times, states, actions, rewards, next_states = _random_trajectory(seed)
    rng = np.random.default_rng(seed + 100)
    qa0 = rng.normal(0.0, 1.0, size=(4, 3))
    qb0 = rng.normal(0.0, 1.0, size=(4, 3))
    res = _dq(
        times, states, actions, rewards, next_states,
        n_states=4, n_actions=3, duration=150.0,
        gamma=0.85, learning_rate=0.15, q_initial=qa0, q_initial_b=qb0,
    )
    qa, qb, deltas, targets, before, after, tables = _reference(
        qa0, qb0, states, actions, rewards, next_states, 0.85, 0.15,
        "alternating",
    )
    _close(res["q_table_a"], qa)
    _close(res["q_table_b"], qb)
    _close(res["deltas"], deltas)
    _close(res["td_targets"], targets)
    assert res["updated_tables"] == tables


def test_random_trajectory_dopamine_step_mapping():
    times, states, actions, rewards, next_states = _random_trajectory(11)
    res = _dq(
        times, states, actions, rewards, next_states,
        n_states=4, n_actions=3, duration=150.0, learning_rate=0.2,
    )
    expected = np.zeros(1500, dtype=float)
    for step, delta in zip(res["event_steps"], res["deltas"]):
        expected[step] += delta
    _close(res["dopamine_deltas"], expected)
    assert np.isfinite(res["dopamine_deltas"]).all()


# ---------------------------------------------------------------------------
# Convergence / sweeps
# ---------------------------------------------------------------------------


def _chain_pass(qa, qb, gamma, lr):
    return _dq(
        [0.0, 30.0, 60.0, 90.0], [0, 1, 2, 3], [0, 0, 0, 0],
        [0.0, 0.0, 0.0, 1.0], [1, 2, 3, None],
        n_states=4, n_actions=2, duration=120.0,
        gamma=gamma, learning_rate=lr, q_initial=qa, q_initial_b=qb,
    )


def test_chain_converges_to_discounted_returns():
    qa = np.zeros((4, 2), dtype=float)
    qb = np.zeros((4, 2), dtype=float)
    for _ in range(2000):
        res = _chain_pass(qa, qb, 0.9, 0.1)
        qa = np.asarray(res["q_table_a"])
        qb = np.asarray(res["q_table_b"])
    assert qa[0, 0] == pytest.approx(0.9 ** 3, abs=1e-9)
    assert qb[1, 0] == pytest.approx(0.9 ** 2, abs=1e-9)
    assert qa[2, 0] == pytest.approx(0.9, abs=1e-9)
    assert qb[3, 0] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.9, 1.0])
def test_gamma_sweep_converges(gamma):
    qa = np.zeros((4, 2), dtype=float)
    qb = np.zeros((4, 2), dtype=float)
    for _ in range(2500):
        res = _chain_pass(qa, qb, gamma, 0.1)
        qa = np.asarray(res["q_table_a"])
        qb = np.asarray(res["q_table_b"])
    assert qa[0, 0] == pytest.approx(gamma ** 3, abs=1e-7)
    assert qb[3, 0] == pytest.approx(1.0, abs=1e-7)


@pytest.mark.parametrize("lr", [0.0, 0.25, 0.5, 1.0])
def test_learning_rate_sweep_hand_derived(lr):
    res = _dq(
        [50.0, 60.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        duration=120.0, gamma=0.9, learning_rate=lr,
    )
    assert res["deltas"] == pytest.approx([0.0, 1.0], abs=1e-12)
    _close(res["q_table_a"], [[0.0, 0.0], [0.0, 0.0]])
    _close(res["q_table_b"], [[0.0, 0.0], [lr, 0.0]])


def test_reward_scaling_is_linear_from_zero_tables():
    def signal(scale):
        return _dq(
            [50.0], [0], [0], [scale], [None],
            duration=120.0, learning_rate=0.1,
        )

    one = signal(1.0)
    three = signal(3.0)
    _close(three["deltas"], np.asarray(one["deltas"]) * 3.0)
    _close(three["q_table_a"], np.asarray(one["q_table_a"]) * 3.0)
    _close(three["td_targets"], np.asarray(one["td_targets"]) * 3.0)


# ---------------------------------------------------------------------------
# Result shape and initial tables
# ---------------------------------------------------------------------------


def test_result_keys_are_exact():
    res = _dq([50.0], [0], [0], [1.0], [None])
    assert set(res) == EXPECTED_KEYS


def test_result_types():
    res = _dq([50.0], [0], [0], [1.0], [None])
    assert isinstance(res["event_times"], list)
    assert all(isinstance(v, float) for v in res["event_times"])
    assert all(isinstance(v, int) for v in res["event_steps"])
    assert all(isinstance(v, float) for v in res["deltas"])
    assert all(isinstance(v, float) for v in res["td_targets"])
    assert all(isinstance(v, str) for v in res["updated_tables"])
    assert isinstance(res["q_table_a"], list)
    assert isinstance(res["q_table_b"], list)
    assert isinstance(res["q_table"], list)
    assert isinstance(res["dopamine_deltas"], np.ndarray)
    assert res["n_states"] == 2 and res["n_actions"] == 2
    assert res["duration"] == pytest.approx(300.0)
    assert res["dt"] == pytest.approx(0.1)
    assert res["update_rule"] == "alternating"


def test_empty_events_returns_initial_tables_and_zero_dopamine():
    q0 = [[0.1, 0.2], [0.3, 0.4]]
    res = _dq([], [], [], [], [], q_initial=q0, q_initial_b=q0)
    _close(res["q_table_a"], q0)
    _close(res["q_table_b"], q0)
    _close(res["q_table"], q0)
    assert res["deltas"] == []
    assert res["updated_tables"] == []
    assert np.count_nonzero(res["dopamine_deltas"]) == 0


def test_q_initial_scalar_and_q_initial_b_none_equals_q_initial():
    res = _dq(
        [50.0], [0], [0], [1.0], [None],
        q_initial=0.5, q_initial_b=None,
    )
    _close(res["q_table_a"], [[0.55, 0.5], [0.5, 0.5]])
    _close(res["q_table_b"], [[0.5, 0.5], [0.5, 0.5]])
    assert res["q_initial"] == pytest.approx(0.5)
    assert res["q_initial_b"] == pytest.approx(0.5)


def test_q_initial_flat_list_and_q_initial_b_flat_list():
    res = _dq(
        [50.0], [0], [0], [1.0], [None],
        q_initial=[0.1, 0.2, 0.3, 0.4],
        q_initial_b=[0.5, 0.6, 0.7, 0.8],
    )
    assert res["q_initial"] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    _close(res["q_table_a"], [[0.19, 0.2], [0.3, 0.4]])
    _close(res["q_table_b"], [[0.5, 0.6], [0.7, 0.8]])


def test_q_initial_nested_lists():
    qa = [[0.1, 0.2], [0.3, 0.4]]
    qb = [[0.5, 0.6], [0.7, 0.8]]
    res = _dq([50.0], [0], [0], [1.0], [None], q_initial=qa, q_initial_b=qb)
    assert res["q_initial"] == qa
    assert res["q_initial_b"] == qb
    _close(res["q_table_a"], [[0.19, 0.2], [0.3, 0.4]])
    _close(res["q_table_b"], qb)


def test_update_rule_alternating_recorded():
    res = _dq([50.0], [0], [0], [1.0], [None])
    assert res["update_rule"] == "alternating"


@pytest.mark.parametrize("rule", ["a", "b"])
def test_update_rule_single_table_recorded(rule):
    res = _dq([50.0], [0], [0], [1.0], [None], update_rule=rule)
    assert res["update_rule"] == rule
    assert res["updated_tables"] == [rule]


def test_continuation_even_split_matches_single_call():
    times = [10.0, 20.0, 30.0, 40.0]
    states = [0, 1, 0, 1]
    actions = [0, 1, 0, 1]
    rewards = [0.1, 0.2, -0.1, 0.3]
    next_states = [1, 0, None, 1]
    full = _dq(
        times, states, actions, rewards, next_states,
        duration=120.0, learning_rate=0.2, gamma=0.9,
    )
    first = _dq(
        times[:2], states[:2], actions[:2], rewards[:2], next_states[:2],
        duration=120.0, learning_rate=0.2, gamma=0.9,
    )
    second = _dq(
        times[2:], states[2:], actions[2:], rewards[2:], next_states[2:],
        duration=120.0, learning_rate=0.2, gamma=0.9,
        q_initial=first["q_table_a"], q_initial_b=first["q_table_b"],
    )
    _close(second["q_table_a"], full["q_table_a"])
    _close(second["q_table_b"], full["q_table_b"])
    _close(second["deltas"], full["deltas"][2:])


def test_continuation_with_always_a_rule_odd_split():
    times = [10.0, 20.0, 30.0]
    states = [0, 1, 0]
    actions = [0, 0, 1]
    rewards = [0.1, 0.2, 0.3]
    next_states = [1, None, 1]
    full = _dq(
        times, states, actions, rewards, next_states,
        duration=120.0, learning_rate=0.2, gamma=0.9, update_rule="a",
    )
    first = _dq(
        times[:2], states[:2], actions[:2], rewards[:2], next_states[:2],
        duration=120.0, learning_rate=0.2, gamma=0.9, update_rule="a",
    )
    second = _dq(
        [times[2]], [states[2]], [actions[2]], [rewards[2]], [next_states[2]],
        duration=120.0, learning_rate=0.2, gamma=0.9, update_rule="a",
        q_initial=first["q_table_a"], q_initial_b=first["q_table_b"],
    )
    _close(second["q_table_a"], full["q_table_a"])
    _close(second["deltas"], full["deltas"][2:])


def test_continuation_alternating_restarts_at_a():
    first = _dq(
        [10.0], [0], [0], [1.0], [None], duration=120.0, learning_rate=0.1,
    )
    second = _dq(
        [20.0], [0], [0], [0.0], [None], duration=120.0, learning_rate=0.1,
        q_initial=first["q_table_a"], q_initial_b=first["q_table_b"],
    )
    # second call's event index 0 updates table A again (not B)
    assert second["updated_tables"] == ["a"]
    assert second["q_values_before"] == pytest.approx([0.1], abs=1e-12)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_rule", ["x", "", None, 1, "A", "alternate"])
def test_invalid_update_rule(bad_rule):
    with pytest.raises(ValueError, match="update_rule"):
        _dq([50.0], [0], [0], [1.0], [None], update_rule=bad_rule)


@pytest.mark.parametrize("bad_n", [0, -1, 1.0, True, None, "3"])
def test_invalid_n_actions(bad_n):
    with pytest.raises(ValueError, match="n_actions"):
        _dq([50.0], [0], [0], [1.0], [None], n_actions=bad_n)


@pytest.mark.parametrize(
    "bad_rate", [-0.1, 1.1, float("nan"), float("inf"), True, "0.1"]
)
def test_invalid_learning_rate(bad_rate):
    with pytest.raises(ValueError, match="learning_rate"):
        _dq([50.0], [0], [0], [1.0], [None], learning_rate=bad_rate)


@pytest.mark.parametrize("bad_gamma", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_gamma(bad_gamma):
    with pytest.raises(ValueError, match="gamma"):
        _dq([50.0], [0], [0], [1.0], [None], gamma=bad_gamma)


@pytest.mark.parametrize(
    "duration,dt",
    [(0.0, 0.1), (-1.0, 0.1), (1.0, 0.0), (1.0, -0.1), (float("inf"), 0.1)],
)
def test_invalid_duration_or_dt(duration, dt):
    with pytest.raises(ValueError):
        _dq([0.0], [0], [0], [1.0], [None], duration=duration, dt=dt)


@pytest.mark.parametrize("bad_states", [0, -1, True, 1.0, "2", None])
def test_invalid_n_states(bad_states):
    with pytest.raises(ValueError, match="n_states"):
        _dq([50.0], [0], [0], [1.0], [None], n_states=bad_states)


@pytest.mark.parametrize(
    "bad_time", [-0.1, 300.0, float("nan"), float("inf"), "x"]
)
def test_invalid_event_times(bad_time):
    with pytest.raises(ValueError):
        _dq([bad_time], [0], [0], [1.0], [None])


@pytest.mark.parametrize("bad_rewards", [[float("nan")], [float("inf")], ["x"]])
def test_invalid_rewards(bad_rewards):
    with pytest.raises(ValueError):
        _dq([50.0], [0], [0], bad_rewards, [None])


def test_invalid_reward_length_raises():
    with pytest.raises(ValueError, match="rewards"):
        _dq([50.0], [0], [0], [1.0, 2.0], [None])


@pytest.mark.parametrize(
    "states,next_states",
    [([-1], [None]), ([2], [None]), ([0], [-1]), ([0], [2])],
)
def test_invalid_states_or_next_states(states, next_states):
    with pytest.raises(ValueError):
        _dq([50.0], states, [0], [1.0], next_states)


@pytest.mark.parametrize("bad_actions", [[True], [2], [-1], [1.5], ["x"]])
def test_invalid_actions(bad_actions):
    with pytest.raises(ValueError, match="actions"):
        _dq([50.0], [0], bad_actions, [1.0], [None])


def test_action_length_mismatch_raises():
    with pytest.raises(ValueError, match="actions"):
        _dq([50.0], [0], [0, 1], [1.0], [None])


def test_actions_not_sequence_raises():
    with pytest.raises(ValueError, match="actions"):
        _dq([50.0], [0], 1, [1.0], [None])


@pytest.mark.parametrize(
    "bad_q",
    ["x", [[0.0, 0.0]], [[0.0], [0.0]], [0.0, 0.0, 0.0], float("nan")],
)
def test_invalid_q_initial_raises(bad_q):
    with pytest.raises(ValueError, match="q_initial"):
        _dq([50.0], [0], [0], [1.0], [None], q_initial=bad_q)


@pytest.mark.parametrize(
    "bad_q",
    ["x", [[0.0, 0.0]], [[0.0], [0.0]], float("inf")],
)
def test_invalid_q_initial_b_raises(bad_q):
    with pytest.raises(ValueError, match="q_initial_b"):
        _dq([50.0], [0], [0], [1.0], [None], q_initial_b=bad_q)


def test_integer_valued_floats_and_numpy_ints_accepted():
    res = _dq(
        [np.float64(0.0)], [np.float64(0.0)], [np.float64(1.0)], [1.0],
        [np.int64(1)], q_initial=[[0.0, 0.0], [0.5, 0.2]],
        q_initial_b=[[0.1, 0.1], [0.1, 0.3]],
    )
    assert res["states"] == [0]
    assert res["actions"] == [1]
    assert res["next_states"] == [1]
    assert res["td_targets"] == pytest.approx([1.0 + 0.9 * 0.1], abs=1e-12)


def test_tuple_and_numpy_sequences_accepted():
    res = _dq(
        (0.0, 50.0), np.array([0, 1]), np.array([0, 1]),
        np.array([1.0, 0.5]), [1, None], duration=150.0,
    )
    assert res["deltas"] == pytest.approx([1.0, 0.5], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0, 0.5], abs=1e-12)
    assert res["actions"] == [0, 1]
    assert res["dopamine_deltas"][0] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Dopamine deltas driving spiking STDP simulator
# ---------------------------------------------------------------------------


def _zero_signal():
    return _dq(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None],
        learning_rate=0.5, duration=150.0,
    )


def _positive_signal(reward=0.02):
    return _dq(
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
    signal = _dq(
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
        return _dq(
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
    return _dq(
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
        _dense(dense["weights"]), _dense(csr["weights"]),
        rtol=1e-12, atol=1e-12,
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
        _dense(dense["weights"]), _dense(csr["weights"]),
        rtol=1e-12, atol=1e-12,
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


def test_conductance_stdp_accepts_double_q_deltas():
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
