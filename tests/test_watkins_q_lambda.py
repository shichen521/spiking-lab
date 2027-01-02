"""Tests for the tabular Watkins's Q(lambda) critic.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 7.6 "Eligibility Traces for Actor-Critic Methods" /
subsection "Q(lambda)" (eq. 7.11-7.14) and the boxed "Tabular Q(lambda)"
algorithm (p. 175 in the 2nd printing):

    delta = R + gamma * max_a' Q(S', a') - Q(S, A)
    E(S, A) <- E(S, A) + 1
    Q <- Q + alpha * delta * E
    if A' is greedy for S' (w.r.t. the updated Q):
        E <- gamma * lambda * E
    else:
        E <- 0

The critic is off-policy: the bootstrap uses the greedy maximum, and the
behaviour policy's next action only decides whether the eligibility traces
survive (the Watkins cutoff). ``lamda = 0`` reduces to one-step Q-learning,
``gamma = 0`` ignores the traces completely. The TD errors map into the same
step-level dopamine increment path as the other reward critics.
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
from spiking_lab.reward import q_learning_rpe, sarsa_rpe, watkins_q_lambda_rpe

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


def _wql(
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
    return watkins_q_lambda_rpe(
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


def _reference(
    q0,
    states,
    actions,
    rewards,
    next_states,
    next_actions,
    gamma,
    lamda,
    lr,
):
    q = np.array(q0, dtype=float)
    traces = np.zeros_like(q)
    deltas = []
    targets = []
    before = []
    after = []
    for s, a, r, ns, na in zip(
        states, actions, rewards, next_states, next_actions
    ):
        before.append(q[s, a])
        target = r + (gamma * float(q[ns].max()) if ns is not None else 0.0)
        delta = target - q[s, a]
        targets.append(target)
        deltas.append(delta)
        traces[s, a] += 1.0
        q = q + lr * delta * traces
        after.append(q[s, a])
        if ns is None:
            traces[:] = 0.0
        elif q[ns, na] >= q[ns].max() - 1e-12:
            traces *= gamma * lamda
        else:
            traces[:] = 0.0
    return q, traces, deltas, targets, before, after


# ---------------------------------------------------------------------------
# Hand-derived updates
# ---------------------------------------------------------------------------


def test_single_terminal_event_hand_derivation():
    res = _wql([50.0], [0], [1], [1.0], [None], [None])
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx([0.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.1], [0.0, 0.0]])
    _close(res["eligibility_table"], [[0.0, 0.0], [0.0, 0.0]])
    assert res["states"] == [0]
    assert res["actions"] == [1]
    assert res["next_states"] == [None]
    assert res["next_actions"] == [None]
    assert res["rewards"] == pytest.approx([1.0], abs=1e-12)


def test_single_greedy_nonterminal_event_scales_trace():
    res = _wql([50.0], [0], [1], [1.0], [1], [0])
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.1], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.1], [0.0, 0.0]])
    # Traces survive because the behaviour next action is greedy (tie at 0).
    _close(res["eligibility_table"], [[0.0, 0.81], [0.0, 0.0]])


def test_single_non_greedy_event_resets_traces():
    res = _wql(
        [50.0], [0], [0], [0.0], [1], [1],
        q_initial=[[0.0, 0.0], [0.5, 0.0]],
    )
    assert res["td_targets"] == pytest.approx([0.45], abs=1e-12)
    assert res["deltas"] == pytest.approx([0.45], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.045], abs=1e-12)
    _close(res["q_table"], [[0.045, 0.0], [0.5, 0.0]])
    _close(res["eligibility_table"], [[0.0, 0.0], [0.0, 0.0]])


def test_counterfactual_next_action_does_not_change_target():
    greedy = _wql(
        [50.0], [0], [0], [0.0], [1], [0],
        q_initial=[[0.0, 0.0], [0.4, 0.0]],
    )
    nongreedy = _wql(
        [50.0], [0], [0], [0.0], [1], [1],
        q_initial=[[0.0, 0.0], [0.4, 0.0]],
    )
    assert greedy["deltas"] == pytest.approx(nongreedy["deltas"], abs=1e-12)
    assert greedy["td_targets"] == pytest.approx(
        nongreedy["td_targets"], abs=1e-12
    )
    _close(greedy["q_table"], nongreedy["q_table"])
    assert greedy["td_targets"] == pytest.approx([0.36], abs=1e-12)
    _close(greedy["eligibility_table"], [[0.81, 0.0], [0.0, 0.0]])
    _close(nongreedy["eligibility_table"], [[0.0, 0.0], [0.0, 0.0]])


def test_greedy_tie_is_greedy():
    res = _wql(
        [50.0], [0], [1], [0.0], [1], [1],
        q_initial=[[0.0, 0.0], [0.3, 0.3]],
    )
    # target = 0 + 0.9 * max(Q[1]) = 0.27; Q[0,1] = 0.1 * 0.27 = 0.027
    assert res["deltas"] == pytest.approx([0.27], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.027], [0.3, 0.3]])
    _close(res["eligibility_table"], [[0.0, 0.81], [0.0, 0.0]])


def test_backward_chain_hand_derivation():
    n_states = 4
    res = _wql(
        [50.0, 100.0, 150.0, 200.0],
        [0, 1, 2, 3],
        [0, 0, 0, 0],
        [0.0, 0.0, 0.0, 1.0],
        [1, 2, 3, None],
        [0, 0, 0, None],
        n_states=n_states,
        n_actions=2,
        duration=300.0,
        lamda=0.9,
        gamma=0.9,
        learning_rate=0.5,
    )
    assert res["deltas"] == pytest.approx([0.0, 0.0, 0.0, 1.0], abs=1e-12)
    assert res["q_values_before"] == pytest.approx(
        [0.0, 0.0, 0.0, 0.0], abs=1e-12
    )
    assert res["q_values_after"] == pytest.approx(
        [0.0, 0.0, 0.0, 0.5], abs=1e-12
    )
    expected = [
        [0.2657205, 0.0],
        [0.32805, 0.0],
        [0.405, 0.0],
        [0.5, 0.0],
    ]
    _close(res["q_table"], expected)
    _close(res["eligibility_table"], np.zeros((4, 2)))


def test_trace_accumulates_on_revisit():
    res = _wql(
        [50.0, 100.0], [0, 0], [0, 0], [0.0, 1.0],
        [1, None], [0, None], n_actions=1,
    )
    # Event 1: delta = 0, trace[0] = 1 -> 0.81 after decay.
    # Event 2: trace[0] = 0.81 + 1 = 1.81, delta = 1,
    #          Q[0] = 0 + 0.1 * 1 * 1.81 = 0.181.
    assert res["deltas"] == pytest.approx([0.0, 1.0], abs=1e-12)
    assert res["q_values_after"][1] == pytest.approx(0.181, abs=1e-12)
    _close(res["q_table"], [[0.181], [0.0]])
    _close(res["eligibility_table"], [[0.0], [0.0]])


def test_cutoff_event_stops_old_traces():
    res = _wql(
        [50.0, 100.0, 150.0],
        [0, 1, 0],
        [0, 1, 1],
        [1.0, 0.0, 0.0],
        [1, 1, None],
        [0, 1, None],
        q_initial=[[0.0, 0.0], [1.0, 0.0]],
        gamma=0.9,
        lamda=0.9,
        learning_rate=0.1,
    )
    # Event 1: delta = 1 + 0.9 * 1 = 1.9; Q[0,0] = 0.19, Q[1,0] stays 1.0,
    #          next action 0 is greedy in state 1 -> trace = 0.81 at (0,0).
    # Event 2: delta = 0 + 0.9 * 1.0 - 0 = 0.9; traces (0,0)=0.81, (1,1)=1
    #          Q[0,0] += 0.1*0.9*0.81 = 0.0729 -> 0.2629
    #          Q[1,0] has trace 0 -> stays 1.0; Q[1,1] = 0.09
    #          next action 1 is not greedy in state 1 -> traces reset to 0.
    # Event 3: delta = 0 - Q[0,1] = 0; nothing changes.
    assert res["deltas"] == pytest.approx(
        [1.9, 0.9, 0.0], abs=1e-12
    )
    expected = [[0.2629, 0.0], [1.0, 0.09]]
    _close(res["q_table"], expected)
    _close(res["eligibility_table"], [[0.0, 0.0], [0.0, 0.0]])


def test_terminal_event_resets_traces_mid_episode():
    res = _wql(
        [50.0, 100.0, 150.0],
        [0, 1, 2],
        [0, 0, 0],
        [1.0, 0.0, 1.0],
        [1, None, None],
        [0, None, None],
        n_states=3,
        n_actions=1,
        learning_rate=0.1,
    )
    # Event 1: delta=1, Q[0]=0.1, trace[0]=0.81; Q[1] is untouched.
    # Event 2: delta = 0 - Q[1] = 0, Q[1] stays 0, terminal reset, E[1]=1.
    # Event 3: only trace (2,0)=1, delta=1, so Q[2] = 0.1.
    assert res["deltas"] == pytest.approx([1.0, 0.0, 1.0], abs=1e-12)
    _close(res["q_table"], [[0.1], [0.0], [0.1]])
    _close(res["eligibility_table"], [[0.0], [0.0], [0.0]])


def test_event_order_matters():
    forward = _wql(
        [50.0, 100.0], [0, 1], [0, 0], [1.0, 1.0],
        [1, None], [0, None], learning_rate=0.1,
    )
    backward = _wql(
        [50.0, 100.0], [1, 0], [0, 0], [1.0, 1.0],
        [None, 1], [None, 0], learning_rate=0.1,
    )
    assert not np.allclose(forward["q_table"], backward["q_table"])
    assert not np.allclose(forward["deltas"], backward["deltas"])


def test_duplicate_events_at_same_step_sum_dopamine():
    res = _wql(
        [50.0, 50.0, 50.0], [0, 0, 0], [0, 1, 0],
        [1.0, 2.0, 0.5], [None, None, None], [None, None, None],
        learning_rate=0.0,
    )
    assert res["deltas"] == pytest.approx([1.0, 2.0, 0.5], abs=1e-12)
    assert res["event_steps"] == [500, 500, 500]
    assert res["dopamine_deltas"][500] == pytest.approx(3.5, abs=1e-12)
    assert np.count_nonzero(res["dopamine_deltas"]) == 1


def test_step_mapping_rounds_and_clips():
    res = _wql(
        [0.04, 0.06, 299.9], [0, 0, 0], [0, 0, 0], [0.0, 0.0, 0.0],
        [None, None, None], [None, None, None],
    )
    assert res["event_steps"] == [0, 1, 2999]
    assert res["dopamine_deltas"].shape == (3000,)


def test_empty_events():
    res = _wql(
        [], [], [], [], [], [],
        q_initial=[[1.0, 2.0], [3.0, 4.0]],
    )
    assert res["deltas"] == []
    assert res["next_actions"] == []
    assert res["eligibility_table"] == [[0.0, 0.0], [0.0, 0.0]]
    _close(res["q_table"], [[1.0, 2.0], [3.0, 4.0]])
    assert np.count_nonzero(res["dopamine_deltas"]) == 0


# ---------------------------------------------------------------------------
# Learning rate, discount and lambda
# ---------------------------------------------------------------------------


def test_learning_rate_zero_still_computes_error_but_no_update():
    res = _wql(
        [50.0], [0], [1], [1.0], [1], [0], learning_rate=0.0
    )
    assert res["deltas"] == pytest.approx([1.0], abs=1e-12)
    assert res["q_values_after"] == pytest.approx([0.0], abs=1e-12)
    _close(res["q_table"], [[0.0, 0.0], [0.0, 0.0]])
    _close(res["eligibility_table"], [[0.0, 0.81], [0.0, 0.0]])


def test_learning_rate_one_assigns_target_on_visited_pair():
    res = _wql(
        [50.0], [0], [0], [1.0], [None], [None], learning_rate=1.0
    )
    assert res["q_values_after"] == pytest.approx([1.0], abs=1e-12)
    _close(res["q_table"], [[1.0, 0.0], [0.0, 0.0]])


@pytest.mark.parametrize(
    "rate,expected", [(0.0, 0.0), (0.25, 0.025), (0.5, 0.05), (1.0, 0.1)]
)
def test_learning_rate_moves_q_by_alpha_times_error(rate, expected):
    res = _wql(
        [50.0], [0], [0], [0.1], [None], [None],
        learning_rate=rate, gamma=0.9,
    )
    assert res["deltas"] == pytest.approx([0.1], abs=1e-12)
    assert res["q_values_after"][0] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("gamma", [0.0, 0.25, 0.5, 0.9, 1.0])
def test_gamma_scales_bootstrap(gamma):
    res = _wql(
        [50.0], [0], [0], [1.0], [1], [0],
        q_initial=[[0.0, 0.0], [2.0, 0.0]], gamma=gamma,
    )
    assert res["td_targets"] == pytest.approx([1.0 + 2.0 * gamma], abs=1e-12)
    assert res["deltas"] == pytest.approx([1.0 + 2.0 * gamma], abs=1e-12)


@pytest.mark.parametrize("lamda", [0.0, 0.25, 0.5, 0.9, 1.0])
def test_gamma_zero_ignores_traces_and_bootstrapping(lamda):
    events = dict(
        event_times=[50.0, 100.0, 150.0],
        states=[0, 1, 0],
        actions=[0, 1, 0],
        rewards=[0.5, -0.25, 1.0],
        next_states=[1, 0, None],
        next_actions=[0, 1, None],
    )
    res = _wql(**events, gamma=0.0, lamda=lamda, learning_rate=0.5)
    ql = q_learning_rpe(
        events["event_times"], events["states"], events["actions"],
        events["rewards"], events["next_states"],
        2, 2, 300.0, 0.1, gamma=0.0, learning_rate=0.5,
    )
    assert res["deltas"] == pytest.approx(ql["deltas"], abs=1e-12)
    assert res["td_targets"] == pytest.approx(ql["td_targets"], abs=1e-12)
    _close(res["q_table"], ql["q_table"])
    _close(res["dopamine_deltas"], ql["dopamine_deltas"])


def test_lamda_zero_matches_q_learning():
    events = dict(
        event_times=[50.0, 100.0, 150.0, 200.0],
        states=[0, 1, 0, 1],
        actions=[0, 1, 1, 0],
        rewards=[1.0, 0.0, 0.5, -0.5],
        next_states=[1, 1, 0, None],
        next_actions=[0, 0, 1, None],
    )
    res = _wql(
        **events, lamda=0.0, gamma=0.9, learning_rate=0.25,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    ql = q_learning_rpe(
        events["event_times"], events["states"], events["actions"],
        events["rewards"], events["next_states"],
        2, 2, 300.0, 0.1, gamma=0.9, learning_rate=0.25,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    assert res["deltas"] == pytest.approx(ql["deltas"], abs=1e-12)
    assert res["td_targets"] == pytest.approx(ql["td_targets"], abs=1e-12)
    assert res["q_values_before"] == pytest.approx(
        ql["q_values_before"], abs=1e-12
    )
    assert res["q_values_after"] == pytest.approx(
        ql["q_values_after"], abs=1e-12
    )
    _close(res["q_table"], ql["q_table"])
    _close(res["dopamine_deltas"], ql["dopamine_deltas"])
    _close(res["eligibility_table"], [[0.0, 0.0], [0.0, 0.0]])


@pytest.mark.parametrize(
    "lamda,decay", [(0.0, 0.0), (0.5, 0.45), (0.9, 0.81), (1.0, 0.9)]
)
def test_lambda_sets_trace_decay(lamda, decay):
    res = _wql(
        [50.0], [0], [1], [0.0], [1], [0],
        lamda=lamda, gamma=0.9,
    )
    _close(res["eligibility_table"], [[0.0, decay], [0.0, 0.0]])


def test_nonzero_lamda_uses_traces_differently_from_q_learning():
    events = dict(
        event_times=[50.0, 100.0, 150.0],
        states=[0, 0, 0],
        actions=[0, 0, 0],
        rewards=[0.0, 0.0, 1.0],
        next_states=[0, 0, None],
        next_actions=[0, 0, None],
    )
    res = _wql(
        **events, n_states=1, n_actions=1,
        lamda=0.9, gamma=0.9, learning_rate=0.1,
    )
    ql = q_learning_rpe(
        events["event_times"], events["states"], events["actions"],
        events["rewards"], events["next_states"],
        1, 1, 300.0, 0.1, gamma=0.9, learning_rate=0.1,
    )
    assert res["q_table"] != ql["q_table"]
    _close(res["q_table"], [[0.24661]])
    _close(ql["q_table"], [[0.1]])
    # The last TD error is the same in both critics; the traces only shape
    # how the earlier zero TD errors update Q.
    assert res["deltas"] == pytest.approx(ql["deltas"], abs=1e-12)


# ---------------------------------------------------------------------------
# Initial values and result shape
# ---------------------------------------------------------------------------


def test_q_initial_scalar_fills_all_entries():
    res = _wql([50.0], [0], [0], [1.0], [None], [None], q_initial=2.5)
    assert res["deltas"] == pytest.approx([1.0 - 2.5], abs=1e-12)
    _close(res["q_table"], [[2.5 + 0.1 * (1.0 - 2.5), 2.5], [2.5, 2.5]])
    assert res["q_initial"] == 2.5


def test_q_initial_flat_matches_nested():
    flat = _wql(
        [50.0], [0], [0], [1.0], [1], [1], q_initial=[0.1, 0.2, 0.3, 0.4]
    )
    nested = _wql(
        [50.0], [0], [0], [1.0], [1], [1],
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    _close(flat["q_table"], nested["q_table"])
    assert flat["q_initial"] == pytest.approx([0.1, 0.2, 0.3, 0.4], abs=1e-12)
    _close(nested["q_initial"], [[0.1, 0.2], [0.3, 0.4]])


def test_q_initial_accepts_numpy_arrays_and_does_not_mutate_them():
    table = np.array([[0.1, 0.2], [0.3, 0.4]])
    res = _wql(
        [50.0], [0], [0], [1.0], [1], [0], q_initial=table
    )
    assert np.array_equal(table, [[0.1, 0.2], [0.3, 0.4]])
    assert isinstance(res["q_table"], list)
    assert isinstance(res["q_table"][0], list)


def test_result_keys_exact():
    res = _wql([50.0], [0], [1], [1.0], [None], [None])
    assert set(res) == EXPECTED_KEYS


def test_result_field_types():
    res = _wql([50.0], [0], [1], [1.0], [None], [None])
    for key in (
        "event_times", "states", "actions", "next_states", "next_actions",
        "rewards", "deltas", "td_targets", "q_values_before",
        "q_values_after",
    ):
        assert isinstance(res[key], list), key
    assert all(isinstance(v, int) for v in res["states"])
    assert all(isinstance(v, int) for v in res["actions"])
    assert isinstance(res["q_table"], list)
    assert all(isinstance(row, list) for row in res["q_table"])
    assert all(
        isinstance(v, float) for row in res["q_table"] for v in row
    )
    assert isinstance(res["eligibility_table"], list)
    assert all(
        isinstance(v, float)
        for row in res["eligibility_table"]
        for v in row
    )
    assert isinstance(res["lamda"], float)
    assert isinstance(res["learning_rate"], float)
    assert isinstance(res["gamma"], float)
    assert isinstance(res["dopamine_deltas"], np.ndarray)


def test_result_is_deterministic():
    kwargs = dict(
        event_times=[50.0, 100.0, 150.0],
        states=[0, 1, 0],
        actions=[0, 1, 1],
        rewards=[1.0, 0.0, 0.5],
        next_states=[1, 0, None],
        next_actions=[1, 1, None],
    )
    first = _wql(**kwargs)
    second = _wql(**kwargs)
    for key in (
        "deltas", "td_targets", "q_values_before", "q_values_after",
        "q_table", "eligibility_table", "dopamine_deltas",
    ):
        _close(first[key], second[key])
    assert first["event_steps"] == second["event_steps"]


def test_eligibility_table_shape():
    res = _wql(
        [50.0], [0], [0], [1.0], [1], [0], n_states=3, n_actions=4
    )
    assert np.asarray(res["eligibility_table"]).shape == (3, 4)
    _close(
        res["q_table"],
        [[0.1, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
    )


def test_continuation_with_q_table_and_lamda_zero_matches_single_call():
    first = _wql(
        [50.0], [0], [0], [1.0], [1], [0], lamda=0.0, learning_rate=0.5
    )
    second = _wql(
        [100.0], [1], [0], [0.5], [None], [None], lamda=0.0,
        learning_rate=0.5, q_initial=first["q_table"], duration=200.0,
    )
    single = _wql(
        [50.0, 100.0], [0, 1], [0, 0], [1.0, 0.5], [1, None], [0, None],
        lamda=0.0, learning_rate=0.5,
    )
    _close(second["q_table"], single["q_table"])
    assert second["deltas"][0] == pytest.approx(single["deltas"][1], abs=1e-12)


def test_sarsa_keys_plus_lamda_and_eligibility():
    res = _wql([50.0], [0], [0], [1.0], [None], [None])
    sarsa_res = sarsa_rpe(
        [50.0], [0], [0], [1.0], [None], [None], 2, 2, 300.0, 0.1
    )
    assert set(res) == set(sarsa_res) | {"lamda", "eligibility_table"}


# ---------------------------------------------------------------------------
# Random trajectories vs. an independent reference implementation
# ---------------------------------------------------------------------------


def test_random_trajectories_match_reference():
    rng = np.random.default_rng(20270102)
    for trial in range(12):
        n_states = int(rng.integers(2, 6))
        n_actions = int(rng.integers(1, 5))
        n_events = int(rng.integers(1, 14))
        duration = 200.0
        times = sorted(float(t) for t in rng.uniform(0.0, duration - 1.0, n_events))
        states = [int(v) for v in rng.integers(0, n_states, n_events)]
        actions = [int(v) for v in rng.integers(0, n_actions, n_events)]
        next_states = []
        next_actions = []
        for _ in range(n_events):
            if rng.random() < 0.2:
                next_states.append(None)
                next_actions.append(None)
            else:
                next_states.append(int(rng.integers(0, n_states)))
                next_actions.append(int(rng.integers(0, n_actions)))
        rewards = [float(r) for r in rng.normal(0.0, 0.8, n_events)]
        q0 = np.round(rng.normal(0.0, 0.5, (n_states, n_actions)), 2)
        gamma = float(rng.choice([0.0, 0.5, 0.9, 1.0]))
        lamda = float(rng.choice([0.0, 0.5, 0.9, 1.0]))
        lr = float(rng.choice([0.0, 0.25, 0.5, 1.0]))
        res = _wql(
            times, states, actions, rewards, next_states, next_actions,
            n_states=n_states, n_actions=n_actions, duration=duration,
            gamma=gamma, lamda=lamda, learning_rate=lr, q_initial=q0,
        )
        q, traces, deltas, targets, before, after = _reference(
            q0, states, actions, rewards, next_states, next_actions,
            gamma, lamda, lr,
        )
        _close(res["q_table"], q)
        _close(res["eligibility_table"], traces)
        _close(res["deltas"], deltas)
        _close(res["td_targets"], targets)
        _close(res["q_values_before"], before)
        _close(res["q_values_after"], after)
        assert np.all(np.isfinite(np.asarray(res["q_table"])))


# ---------------------------------------------------------------------------
# Convergence on a chain
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", [0.5, 0.9])
def test_q_lambda_chain_converges_to_discounted_returns(gamma):
    q_initial = 0.0
    n_states = 4
    for _ in range(400):
        res = _wql(
            [50.0, 150.0, 250.0, 350.0],
            [0, 1, 2, 3],
            [0, 0, 0, 0],
            [0.0, 0.0, 0.0, 1.0],
            [1, 2, 3, None],
            [0, 0, 0, None],
            n_states=n_states, n_actions=1, duration=400.0,
            gamma=gamma, lamda=0.9, learning_rate=0.5, q_initial=q_initial,
        )
        q_initial = res["q_table"]
    target = [gamma ** 3, gamma ** 2, gamma, 1.0]
    _close([row[0] for row in q_initial], target, atol=1e-6)


def test_reward_scaling_is_linear():
    base = dict(
        event_times=[50.0, 100.0, 150.0],
        states=[0, 1, 0],
        actions=[0, 0, 0],
        next_states=[1, None, 1],
        next_actions=[0, None, 0],
        n_actions=1,
        gamma=0.9,
        lamda=0.9,
        learning_rate=0.25,
    )
    small = _wql(**base, rewards=[1.0, 0.0, 0.5])
    scaled = _wql(**base, rewards=[2.5, 0.0, 1.25])
    _close(scaled["deltas"], np.asarray(small["deltas"]) * 2.5)
    _close(scaled["q_table"], np.asarray(small["q_table"]) * 2.5)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_lamda",
    [-0.1, 1.1, float("nan"), float("inf"), float("-inf"), True, False,
     "0.9", None, [0.5], 1 + 0j],
)
def test_invalid_lamda(bad_lamda):
    with pytest.raises(ValueError, match="lamda must be finite and lie in \\[0, 1\\]"):
        _wql([0.0], [0], [0], [1.0], [None], [None], lamda=bad_lamda)


@pytest.mark.parametrize("lamda", [0, 1, 0.0, 0.5, 1.0, np.float64(0.25), np.int64(1)])
def test_valid_lamda_boundaries(lamda):
    res = _wql(
        [0.0], [0], [0], [1.0], [None], [None], lamda=lamda, learning_rate=0.0
    )
    assert res["lamda"] == pytest.approx(float(lamda), abs=1e-12)


@pytest.mark.parametrize("n_actions", [0, -1, True, False, 1.5, "2", None])
def test_invalid_n_actions(n_actions):
    with pytest.raises(ValueError, match="n_actions must be an integer >= 1"):
        _wql(
            [0.0], [0], [0], [1.0], [None], [None], n_actions=n_actions
        )


@pytest.mark.parametrize(
    "bad_rate", [-0.1, 1.1, float("nan"), float("inf"), True, "0.1", None]
)
def test_invalid_learning_rate(bad_rate):
    with pytest.raises(
        ValueError, match="learning_rate must be finite and lie in \\[0, 1\\]"
    ):
        _wql(
            [0.0], [0], [0], [1.0], [None], [None], learning_rate=bad_rate
        )


@pytest.mark.parametrize(
    "bad_gamma", [-0.1, 1.1, float("nan"), float("inf"), True, "0.9", None]
)
def test_invalid_gamma(bad_gamma):
    with pytest.raises(
        ValueError, match="gamma must be finite and lie in \\[0, 1\\]"
    ):
        _wql([0.0], [0], [0], [1.0], [None], [None], gamma=bad_gamma)


@pytest.mark.parametrize(
    "duration,dt", [(0.0, 0.1), (-1.0, 0.1), (1.0, 0.0), (1.0, -0.1)]
)
def test_invalid_duration_or_dt(duration, dt):
    with pytest.raises(ValueError):
        _wql(
            [0.0], [0], [0], [1.0], [None], [None],
            duration=duration, dt=dt,
        )


@pytest.mark.parametrize("n_states", [0, -1, True, 1.5, "2", None])
def test_invalid_n_states(n_states):
    with pytest.raises(ValueError, match="n_states must be an integer >= 1"):
        _wql(
            [0.0], [0], [0], [1.0], [None], [None], n_states=n_states
        )


@pytest.mark.parametrize("bad_time", [-0.1, 300.0, float("nan"), None])
def test_invalid_event_times(bad_time):
    with pytest.raises(ValueError):
        _wql([bad_time], [0], [0], [1.0], [None], [None])


@pytest.mark.parametrize(
    "bad_rewards", [[float("nan")], [float("inf")], 1.0]
)
def test_invalid_rewards(bad_rewards):
    with pytest.raises(ValueError):
        _wql([0.0], [0], [0], bad_rewards, [None], [None])


def test_invalid_reward_length_raises():
    with pytest.raises(ValueError):
        _wql([0.0, 50.0], [0], [0], [1.0], [None], [None])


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
        _wql([0.0], states, [0], [1.0], next_states, next_actions)


@pytest.mark.parametrize(
    "bad_actions", [[2], [-1], [0.5], [True], ["0"], [None]]
)
def test_invalid_actions(bad_actions):
    with pytest.raises(ValueError):
        _wql([0.0], [0], bad_actions, [1.0], [None], [None])


def test_action_length_mismatch_raises():
    with pytest.raises(ValueError):
        _wql([0.0, 50.0], [0, 0], [0], [1.0, 0.0], [None, None], [None, None])


def test_actions_not_sequence_raises():
    with pytest.raises(ValueError):
        _wql([0.0], [0], 0, [1.0], [None], [None])


@pytest.mark.parametrize(
    "bad_next_actions", [[2], [-1], [0.5], [True], ["0"]]
)
def test_invalid_next_actions(bad_next_actions):
    with pytest.raises(ValueError):
        _wql([0.0], [0], [0], [1.0], [1], bad_next_actions)


def test_next_actions_length_mismatch_raises():
    with pytest.raises(ValueError):
        _wql([0.0, 50.0], [0, 0], [0, 0], [1.0, 0.0], [1, None], [0])


def test_next_actions_not_sequence_raises():
    with pytest.raises(ValueError):
        _wql([0.0], [0], [0], [1.0], [None], 0)


def test_terminal_next_state_requires_none_next_action():
    with pytest.raises(ValueError, match="must be None"):
        _wql([0.0], [0], [0], [1.0], [None], [0])


def test_nonterminal_next_state_requires_next_action():
    with pytest.raises(ValueError, match="non-terminal"):
        _wql([0.0], [0], [0], [1.0], [1], [None])


def test_invalid_q_initial_raises():
    with pytest.raises(ValueError):
        _wql([0.0], [0], [0], [1.0], [None], [None], q_initial=[1.0, 2.0])
    with pytest.raises(ValueError):
        _wql(
            [0.0], [0], [0], [1.0], [None], [None],
            q_initial=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        )
    with pytest.raises(ValueError):
        _wql(
            [0.0], [0], [0], [1.0], [None], [None],
            q_initial=float("nan"),
        )
    with pytest.raises(ValueError):
        _wql([0.0], [0], [0], [1.0], [None], [None], q_initial="x")


def test_integer_valued_floats_and_numpy_ints_accepted():
    res = _wql(
        [np.float64(0.0)], [np.float64(0.0)], [np.float64(0.0)], [1.0],
        [np.int64(1)], [np.int64(1)],
        q_initial=[[0.0, 0.0], [0.5, 0.2]],
    )
    assert res["td_targets"] == pytest.approx([1.0 + 0.9 * 0.5], abs=1e-12)
    assert res["states"] == [0]
    assert res["next_states"] == [1]
    assert res["next_actions"] == [1]


def test_tuple_and_numpy_sequences_accepted():
    res = _wql(
        (0.0, 50.0), np.array([0, 1]), np.array([0, 1]),
        np.array([1.0, 0.5]), [1, None], (0, None),
        duration=150.0,
    )
    assert res["deltas"] == pytest.approx([1.0, 0.5], abs=1e-12)
    assert res["td_targets"] == pytest.approx([1.0, 0.5], abs=1e-12)
    assert res["actions"] == [0, 1]
    assert res["next_actions"] == [0, None]


# ---------------------------------------------------------------------------
# Dopamine deltas driving the spiking STDP simulator
# ---------------------------------------------------------------------------


def _zero_signal():
    return _wql(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None], [None, None],
        learning_rate=0.5, duration=150.0,
    )


def _positive_signal(reward=0.02):
    return _wql(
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
        return _wql(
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


def _core_signal(duration=120.0):
    return _wql(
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


def test_conductance_stdp_accepts_q_lambda_deltas():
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
