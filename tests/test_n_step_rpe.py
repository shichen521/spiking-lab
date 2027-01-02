"""Tests for the tabular n-step TD critic and its dopamine deltas in STDP."""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import _sample_network_weights
from spiking_lab.plasticity import (
    _simulate_conductance_stdp_dynamics,
    _simulate_stdp_dynamics,
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_conductance_stdp_sparse,
    simulate_lif_network_stdp,
    simulate_lif_network_stdp_sparse,
)
from spiking_lab.reward import n_step_rpe, rescorla_wagner_rpe, td0_rpe

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)
N_STEPS = 1500


def _dense(value):
    return value.toarray() if sparse.issparse(value) else value


def _td(times, states, rewards, next_states, n_states=2, **kwargs):
    kwargs.setdefault("n_step", 2)
    kwargs.setdefault("gamma", 0.9)
    kwargs.setdefault("value_lr", 0.5)
    return n_step_rpe(
        times, states, rewards, next_states, n_states, 100.0, 0.1, **kwargs
    )


def _run_chain(episodes, n_step, gamma=0.9, value_lr=0.1):
    table = 0.0
    result = None
    for _ in range(episodes):
        result = n_step_rpe(
            [30.0, 50.0, 70.0, 90.0],
            [0, 1, 2, 3],
            [0.0, 0.0, 0.0, 1.0],
            [1, 2, 3, None],
            4,
            100.0,
            0.1,
            n_step=n_step,
            gamma=gamma,
            value_lr=value_lr,
            value_initial=table,
        )
        table = result["value_table"]
    return result


# ---------------------------------------------------------------------------
# Hand-derived update rules
# ---------------------------------------------------------------------------


def test_n_step_single_terminal_event():
    result = _td([25.0], [0], [1.0], [None], n_step=3)
    assert result["event_times"] == [25.0]
    assert result["event_steps"] == [250]
    assert result["states"] == [0]
    assert result["next_states"] == [None]
    assert result["rewards"] == [1.0]
    assert result["deltas"] == [1.0]
    assert result["td_targets"] == [1.0]
    assert result["values_before"] == [0.0]
    assert result["values_after"] == [0.5]
    assert result["value_table"] == [0.5, 0.0]
    assert result["n_states"] == 2
    assert result["duration"] == 100.0
    assert result["dt"] == 0.1
    assert result["n_step"] == 3
    assert result["gamma"] == 0.9
    assert result["value_lr"] == 0.5
    assert result["value_initial"] == 0.0
    dd = result["dopamine_deltas"]
    assert dd.shape == (1000,)
    assert dd[250] == 1.0
    assert np.count_nonzero(dd) == 1


def test_n_step_default_is_three():
    result = n_step_rpe(
        [10.0], [0], [1.0], [None], 2, 100.0, 0.1, gamma=0.9, value_lr=0.5
    )
    assert result["n_step"] == 3
    assert result["deltas"] == [1.0]
    assert result["value_table"] == pytest.approx([0.5, 0.0])


def test_n_step_two_event_hand_derived():
    # event 0: G = 0 + 0.9 * 1 + 0.9^2 * 0 = 0.9; delta 0.9; V0 = 0.45
    # event 1: G = 1; delta 1; V1 = 0.5
    result = _td([10.0, 20.0], [0, 1], [0.0, 1.0], [1, None], n_step=2)
    assert result["td_targets"] == pytest.approx([0.9, 1.0])
    assert result["deltas"] == pytest.approx([0.9, 1.0])
    assert result["values_before"] == pytest.approx([0.0, 0.0])
    assert result["values_after"] == pytest.approx([0.45, 0.5])
    assert result["value_table"] == pytest.approx([0.45, 0.5])


def test_n_step_bootstrap_uses_current_value_table():
    # event 0: G = 0 + 0.9*0 + 0.81*V(s2=0) = 0
    # event 1: G = 0 + 0.9*1 + 0.81*0 = 0.9; V1 = 0.45
    # event 2: G = 1; delta = 1; V2 = 0.5
    result = _td(
        [10.0, 20.0, 30.0], [0, 1, 2], [0.0, 0.0, 1.0], [1, 2, None], n_states=3
    )
    assert result["td_targets"] == pytest.approx([0.0, 0.9, 1.0])
    assert result["deltas"] == pytest.approx([0.0, 0.9, 1.0])
    assert result["value_table"] == pytest.approx([0.0, 0.45, 0.5])


def test_n_step_three_event_window_hand_derived():
    # event 0: G = 0 + 0.9*0 + 0.81*0 + 0.729*V(s3=0) = 0
    # event 1: G = 0 + 0.9*0 + 0.81*1 + 0.729*0 = 0.81; V1 = 0.405
    # event 2: G = 0 + 0.9*1 + 0.81*0 = 0.9; V2 = 0.45
    # event 3: G = 1; V3 = 0.5
    result = _td(
        [10.0, 20.0, 30.0, 40.0],
        [0, 1, 2, 3],
        [0.0, 0.0, 0.0, 1.0],
        [1, 2, 3, None],
        n_states=4,
        n_step=3,
    )
    assert result["deltas"] == pytest.approx([0.0, 0.81, 0.9, 1.0])
    assert result["value_table"] == pytest.approx([0.0, 0.405, 0.45, 0.5])


def test_n_step_self_loop_bootstrap():
    # event 0: G = 0 + 0.9*0 + 0.81*V0 = 0; V0 = 0
    # event 1: G = 0 + 0.9*1 + 0.81*0 = 0.9; delta 0.9; V0 = 0.45
    # event 2: G = 1; delta = 0.55; V0 = 0.725
    result = _td(
        [10.0, 20.0, 30.0], [0, 0, 0], [0.0, 0.0, 1.0], [0, 0, None]
    )
    assert result["deltas"] == pytest.approx([0.0, 0.9, 0.55])
    assert result["value_table"] == pytest.approx([0.725, 0.0])


def test_n_step_terminal_early_truncates_window():
    # event 0: G = 1 + 0.9*2 + (terminal at event 1, no bootstrap) = 2.8
    # event 1: G = 2; event 2: G = 5 (V0 already 1.4 from event 0)
    result = _td(
        [10.0, 20.0, 30.0], [0, 1, 0], [1.0, 2.0, 5.0], [1, None, None],
        n_step=3,
    )
    assert result["td_targets"] == pytest.approx([2.8, 2.0, 5.0])
    assert result["deltas"] == pytest.approx([2.8, 2.0, 3.6])
    assert result["value_table"] == pytest.approx([3.2, 1.0])


def test_n_step_list_end_bootstrap_with_value_initial():
    # n_step=5 with only two events and non-terminal next states:
    # event 0: G = 1 + 0.9*0 + 0.9^2 * V(s2=0.4) = 1.324; delta 0.924;
    #          V0 = 0.4 + 0.5*0.924 = 0.862
    # event 1: G = 0 + 0.9 * V(s2=0.4) = 0.36; delta -0.04; V1 = 0.38
    result = _td(
        [10.0, 20.0], [0, 1], [1.0, 0.0], [1, 2], n_states=3,
        n_step=5, value_initial=0.4,
    )
    assert result["td_targets"] == pytest.approx([1.324, 0.36])
    assert result["deltas"] == pytest.approx([0.924, -0.04])
    assert result["value_table"] == pytest.approx([0.862, 0.38, 0.4])


def test_n_step_list_end_terminal_has_no_bootstrap():
    result = _td(
        [10.0, 20.0], [0, 1], [1.0, 2.0], [1, None], n_states=3,
        n_step=5, value_initial=0.4,
    )
    # event 0: G = 1 + 0.9*2 = 2.8 (terminal after event 1)
    # event 1: G = 2
    assert result["td_targets"] == pytest.approx([2.8, 2.0])
    assert result["deltas"] == pytest.approx([2.4, 1.6])


def test_n_step_empty_events():
    result = n_step_rpe([], [], [], [], 3, 100.0, 0.1)
    assert result["deltas"] == []
    assert result["td_targets"] == []
    assert result["value_table"] == [0.0, 0.0, 0.0]
    assert result["dopamine_deltas"].shape == (1000,)
    assert np.count_nonzero(result["dopamine_deltas"]) == 0
    assert result["n_step"] == 3


def test_n_step_gamma_zero_equals_td0():
    for n_step in (1, 2, 3, 5):
        events = (
            [10.0, 30.0, 60.0, 80.0],
            [0, 1, 0, 1],
            [0.02, 0.0, 0.03, -0.01],
            [1, 0, 1, None],
        )
        got = _td(*events, n_step=n_step, gamma=0.0)
        want = td0_rpe(*events, 2, 100.0, 0.1, gamma=0.0, value_lr=0.5)
        assert got["deltas"] == pytest.approx(want["deltas"], abs=1e-15)
        assert np.array_equal(got["dopamine_deltas"], want["dopamine_deltas"])


def test_n_step_one_equals_td0_exactly():
    events = (
        [10.0, 30.0, 60.0, 80.0],
        [0, 1, 0, 1],
        [0.02, 0.0, 0.03, -0.01],
        [1, 0, 1, None],
    )
    got = _td(*events, n_step=1)
    want = td0_rpe(
        *events, 2, 100.0, 0.1, gamma=0.9, value_lr=0.5
    )
    assert got["deltas"] == pytest.approx(want["deltas"], abs=1e-15)
    assert got["td_targets"] == pytest.approx(want["td_targets"], abs=1e-15)
    assert got["value_table"] == pytest.approx(want["value_table"], abs=1e-15)
    assert np.array_equal(got["dopamine_deltas"], want["dopamine_deltas"])


def test_n_step_gamma_zero_same_state_equals_rescorla_wagner():
    want = rescorla_wagner_rpe(
        [50.0, 120.0], [0.02, 0.0], 150.0, 0.1, value_lr=0.5
    )
    got = n_step_rpe(
        [50.0, 120.0], [0, 0], [0.02, 0.0], [None, None], 1, 150.0, 0.1,
        n_step=4, gamma=0.0, value_lr=0.5,
    )
    assert got["deltas"] == pytest.approx(want["deltas"], abs=1e-15)
    assert np.array_equal(got["dopamine_deltas"], want["dopamine_deltas"])


def test_n_step_dopamine_same_step_summed():
    result = _td(
        [10.0, 10.02], [0, 0], [0.02, 0.02], [None, None], n_step=2
    )
    dd = result["dopamine_deltas"]
    assert dd[100] == pytest.approx(sum(result["deltas"]))
    assert np.count_nonzero(dd) == 1


def test_n_step_event_order_not_sorted():
    events = [30.0, 10.0]
    result = _td(events, [0, 1], [1.0, 2.0], [None, None], n_step=2)
    assert result["event_times"] == [30.0, 10.0]
    assert result["event_steps"] == [300, 100]
    # list-order processing: the 30 ms event is evaluated and updated first
    assert result["deltas"] == pytest.approx([1.0, 2.0])
    sorted_result = _td([10.0, 30.0], [1, 0], [2.0, 1.0], [None, None], n_step=2)
    assert sorted_result["value_table"] == pytest.approx(result["value_table"])


def test_n_step_multiple_events_same_step_vector_matches_loop():
    # events at 10.0 ms (step 100) and 10.04 ms (step 100) both sum into step 100
    result = _td(
        [10.0, 10.04, 20.0], [0, 1, 0], [0.02, 0.01, 0.0],
        [None, None, None], n_step=2,
    )
    dd = result["dopamine_deltas"]
    assert dd[100] == pytest.approx(result["deltas"][0] + result["deltas"][1])
    assert dd[200] == pytest.approx(result["deltas"][2])


def test_n_step_no_cross_call_state():
    events = ([10.0, 20.0], [0, 1], [0.5, 1.0], [1, None])
    first = _td(*events, n_step=2)
    _ = _td([5.0], [0], [9.0], [None], n_step=2)
    second = _td(*events, n_step=2)
    assert first["value_table"] == second["value_table"]
    assert np.array_equal(first["dopamine_deltas"], second["dopamine_deltas"])


def test_n_step_value_lr_zero_leaves_values_unchanged():
    result = _td(
        [10.0], [0], [1.0], [None], value_lr=0.0, value_initial=[0.2, 0.7]
    )
    assert result["value_table"] == pytest.approx([0.2, 0.7])
    assert result["deltas"] == pytest.approx([0.8])


def test_n_step_returns_expected_keys_and_types():
    result = _td([10.0], [0], [1.0], [None], n_step=2)
    expected_keys = {
        "event_times", "event_steps", "states", "next_states", "rewards",
        "deltas", "td_targets", "values_before", "values_after",
        "value_table", "dopamine_deltas", "n_states", "duration", "dt",
        "n_step", "gamma", "value_lr", "value_initial",
    }
    assert expected_keys <= set(result)
    assert isinstance(result["dopamine_deltas"], np.ndarray)
    assert result["dopamine_deltas"].dtype == np.float64
    assert isinstance(result["n_step"], int)
    assert all(isinstance(v, float) for v in result["deltas"])
    assert all(isinstance(v, int) for v in result["event_steps"])


def test_n_step_continues_from_previous_value_table():
    first = _td([10.0, 20.0], [0, 1], [0.0, 1.0], [1, None], n_step=2)
    second = _td(
        [10.0, 20.0], [0, 1], [0.0, 1.0], [1, None], n_step=2,
        value_initial=first["value_table"],
    )
    assert second["deltas"][0] == pytest.approx(0.9 - 0.45)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, 1.0, 2.5, True, "2", None])
def test_n_step_invalid_n_step(bad):
    with pytest.raises(ValueError, match="n_step"):
        _td([10.0], [0], [1.0], [None], n_step=bad)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_n_step_invalid_duration_dt(bad):
    with pytest.raises(ValueError):
        n_step_rpe([10.0], [0], [1.0], [None], 2, bad, 0.1)
    with pytest.raises(ValueError):
        n_step_rpe([10.0], [0], [1.0], [None], 2, 100.0, bad)


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "2"])
def test_n_step_invalid_n_states(bad):
    with pytest.raises(ValueError):
        n_step_rpe([10.0], [0], [1.0], [None], bad, 100.0, 0.1)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_n_step_invalid_gamma(bad):
    with pytest.raises(ValueError, match="gamma"):
        _td([10.0], [0], [1.0], [None], gamma=bad)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_n_step_invalid_value_lr(bad):
    with pytest.raises(ValueError, match="value_lr"):
        _td([10.0], [0], [1.0], [None], value_lr=bad)


@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), [0.0], [0.0, 0.0, 0.0], [[0.0]]]
)
def test_n_step_invalid_value_initial(bad):
    with pytest.raises(ValueError, match="value_initial"):
        _td([10.0], [0], [1.0], [None], value_initial=bad)


@pytest.mark.parametrize(
    "bad", [[float("nan")], [float("inf")], [-0.5], [100.0]]
)
def test_n_step_invalid_event_times(bad):
    with pytest.raises(ValueError, match="event_times"):
        _td(bad, [0] * len(bad), [1.0] * len(bad), [None] * len(bad))


def test_n_step_length_mismatches():
    with pytest.raises(ValueError, match="rewards"):
        _td([10.0, 20.0], [0, 1], [1.0], [None, None])
    with pytest.raises(ValueError, match="states"):
        _td([10.0, 20.0], [0], [1.0, 1.0], [None, None])
    with pytest.raises(ValueError, match="next_states"):
        _td([10.0, 20.0], [0, 1], [1.0, 1.0], [None])


@pytest.mark.parametrize("bad_states", [[True], [0.5], [-1], [2], ["0"]])
def test_n_step_invalid_states(bad_states):
    with pytest.raises(ValueError, match="states"):
        _td([10.0], bad_states, [1.0], [None])


@pytest.mark.parametrize("bad_next", [[0.5], [-1], [2], ["0"]])
def test_n_step_invalid_next_states(bad_next):
    with pytest.raises(ValueError, match="next_states"):
        _td([10.0], [0], [1.0], bad_next)


@pytest.mark.parametrize("bad_reward", [[float("nan")], [float("inf")]])
def test_n_step_invalid_rewards(bad_reward):
    with pytest.raises(ValueError, match="rewards"):
        _td([10.0], [0], bad_reward, [None])


def test_n_step_integer_valued_float_states_accepted():
    result = _td([10.0], [0.0], [1.0], [1.0])
    assert result["states"] == [0]
    assert result["next_states"] == [1]


# ---------------------------------------------------------------------------
# Convergence on the 4-state forward chain (gamma = 0.9)
# ---------------------------------------------------------------------------
TRUE_CHAIN = [0.729, 0.81, 0.9, 1.0]


@pytest.mark.parametrize(
    "n_step, value_lr, episodes, tol",
    [
        (1, 0.1, 200, 2e-2),
        (2, 0.1, 200, 2e-2),
        (3, 0.1, 200, 2e-2),
        (4, 0.1, 300, 2e-2),
    ],
)
def test_n_step_chain_converges_to_discounted_returns(
    n_step, value_lr, episodes, tol
):
    result = _run_chain(episodes, n_step, value_lr=value_lr)
    assert result["value_table"] == pytest.approx(TRUE_CHAIN, abs=tol)


def test_n_step_gamma_one_chain_converges_to_ones():
    result = _run_chain(300, 2, gamma=1.0, value_lr=0.1)
    assert result["value_table"] == pytest.approx([1.0, 1.0, 1.0, 1.0], abs=5e-2)


def test_n_step_gamma_zero_chain_learns_terminal_only():
    result = _run_chain(100, 2, gamma=0.0, value_lr=0.1)
    assert result["value_table"] == pytest.approx([0.0, 0.0, 0.0, 1.0], abs=1e-3)


def test_n_step_first_sweep_values_vary_with_n():
    values = {
        n_step: _run_chain(1, n_step, value_lr=0.1)["value_table"]
        for n_step in (1, 2, 3, 4)
    }
    assert values[1] == pytest.approx([0.0, 0.0, 0.0, 0.1])
    assert values[2][2] > 0.0
    assert values[3][1] > 0.0
    assert values[4][0] > 0.0


def test_n_step_n_larger_than_episode_length_matches_monte_carlo_limit():
    result = _run_chain(200, 10, value_lr=0.1)
    assert result["value_table"] == pytest.approx(TRUE_CHAIN, abs=5e-2)


# ---------------------------------------------------------------------------
# Dopamine deltas driving the spiking STDP simulators
# ---------------------------------------------------------------------------


def _multi_event(n_step=2):
    return n_step_rpe(
        [50.0, 120.0], [0, 0], [0.02, 0.0], [None, None], 1, 150.0, 0.1,
        n_step=n_step, gamma=0.9, value_lr=0.5,
    )


def test_n_step_deltas_drive_current_based_dense_network():
    td = _multi_event()
    result = simulate_lif_network_stdp(**SMALL, dopamine_deltas=td["dopamine_deltas"])
    assert result["weight_updates"] > 0
    delta = _dense(result["weight_delta"])
    assert np.all(np.isfinite(delta))
    assert np.max(np.abs(delta)) > 0.0


def test_n_step_zero_deltas_leave_weights_unchanged():
    td = n_step_rpe(
        [50.0, 120.0], [0, 0], [0.0, 0.0], [None, None], 1, 150.0, 0.1,
        n_step=2, gamma=0.9, value_lr=0.5,
    )
    result = simulate_lif_network_stdp(**SMALL, dopamine_deltas=td["dopamine_deltas"])
    assert result["weight_updates"] == 0
    assert np.array_equal(
        _dense(result["initial_weights"]), _dense(result["weights"])
    )


def test_n_step_single_reward_sweep_changes_spiking():
    config = dict(n_exc=80, n_inh=20, p_connect=0.1, duration=300.0, dt=0.1, seed=0)
    spikes = []
    for value in (0.0, 0.01, 0.02):
        td = n_step_rpe(
            [50.0], [0], [value], [None], 1, 300.0, 0.1,
            n_step=3, gamma=0.9, value_lr=0.5,
        )
        run = simulate_lif_network_stdp(**config, dopamine_deltas=td["dopamine_deltas"])
        spikes.append(int(np.sum(run["counts"])))
    assert len(set(spikes)) > 1
    assert spikes[0] > 0


def test_n_step_n_changes_network_after_second_event():
    # chain of 3 events: n_step=1 vs n_step=2 credit earlier rewards differently
    td1 = n_step_rpe(
        [50.0, 120.0, 200.0], [0, 1, 0], [0.02, 0.02, 0.0],
        [1, 0, None], 2, 300.0, 0.1, n_step=1, gamma=0.9, value_lr=0.5,
    )
    td2 = n_step_rpe(
        [50.0, 120.0, 200.0], [0, 1, 0], [0.02, 0.02, 0.0],
        [1, 0, None], 2, 300.0, 0.1, n_step=2, gamma=0.9, value_lr=0.5,
    )
    config = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=300.0, dt=0.1, seed=0)
    run1 = simulate_lif_network_stdp(**config, dopamine_deltas=td1["dopamine_deltas"])
    run2 = simulate_lif_network_stdp(**config, dopamine_deltas=td2["dopamine_deltas"])
    assert run1["weight_updates"] > 0
    assert run2["weight_updates"] > 0
    assert not np.allclose(
        _dense(run1["weights"]), _dense(run2["weights"]), rtol=0.0, atol=1e-12
    )


def test_n_step_deltas_drive_conductance_dense_and_sparse_networks():
    td = _multi_event()
    config = dict(
        n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0
    )
    dense = simulate_lif_network_conductance_stdp(
        **config, dopamine_deltas=td["dopamine_deltas"]
    )
    sparse_result = simulate_lif_network_conductance_stdp_sparse(
        **config, dopamine_deltas=td["dopamine_deltas"]
    )
    assert dense["weight_updates"] > 0
    assert sparse.isspmatrix_csr(sparse_result["weights"])
    assert sparse_result["weight_updates"] > 0
    assert np.all(np.isfinite(_dense(dense["weights"])))
    assert np.all(np.isfinite(sparse_result["weights"].data))
    assert dense["weights"].shape == sparse_result["weights"].shape == (50, 50)


def test_n_step_deltas_drive_sparse_current_based_network():
    td = _multi_event()
    result = simulate_lif_network_stdp_sparse(
        **SMALL, dopamine_deltas=td["dopamine_deltas"]
    )
    assert sparse.isspmatrix_csr(result["weights"])
    assert result["weight_updates"] > 0
    assert np.all(np.isfinite(result["weights"].data))
    assert np.array_equal(
        result["initial_weights"].indptr, result["weights"].indptr
    )


def test_n_step_dopamine_deltas_pattern_slices_events():
    td = _multi_event()
    dd = td["dopamine_deltas"]
    assert dd.shape == (N_STEPS,)
    assert dd[500] == pytest.approx(0.02)
    assert dd[1200] == pytest.approx(-0.01)


def test_n_step_single_positive_event_matches_explicit_release_times():
    td = n_step_rpe(
        [50.0], [0], [0.02], [None], 1, 150.0, 0.1,
        n_step=3, gamma=0.9, value_lr=0.5,
    )
    delta_run = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=td["dopamine_deltas"]
    )
    times_run = simulate_lif_network_stdp(
        **SMALL, dopamine_times=[50.0], dopamine_amount=0.02
    )
    assert np.allclose(
        _dense(delta_run["weights"]), _dense(times_run["weights"]),
        rtol=0.0, atol=1e-15,
    )
    assert delta_run["weight_updates"] == times_run["weight_updates"]


def test_n_step_negative_delta_mirrors_positive():
    positive = n_step_rpe(
        [149.9], [0], [0.002], [None], 1, 150.0, 0.1, n_step=2, gamma=0.9
    )
    negative = n_step_rpe(
        [149.9], [0], [-0.002], [None], 1, 150.0, 0.1, n_step=2, gamma=0.9
    )
    pos_run = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=positive["dopamine_deltas"]
    )
    neg_run = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=negative["dopamine_deltas"]
    )
    assert positive["deltas"] == [0.002]
    assert negative["deltas"] == [-0.002]
    assert np.allclose(
        _dense(pos_run["weight_delta"]) + _dense(neg_run["weight_delta"]),
        0.0, rtol=0.0, atol=1e-15,
    )
    assert pos_run["weight_updates"] == neg_run["weight_updates"]


def test_n_step_one_network_matches_td0_network():
    events = ([50.0, 120.0], [0, 0], [0.02, 0.0], [None, None])
    td_n1 = n_step_rpe(
        *events, 1, 150.0, 0.1, n_step=1, gamma=0.9, value_lr=0.5
    )
    td0 = td0_rpe(*events, 1, 150.0, 0.1, gamma=0.9, value_lr=0.5)
    run_n1 = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=td_n1["dopamine_deltas"]
    )
    run_td0 = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=td0["dopamine_deltas"]
    )
    assert np.allclose(
        _dense(run_n1["weights"]), _dense(run_td0["weights"]),
        rtol=0.0, atol=1e-15,
    )


# ---------------------------------------------------------------------------
# Shared-core dense / CSR equivalence with n-step dopamine deltas
# ---------------------------------------------------------------------------

_CORE_COMMON = dict(
    n_exc=20,
    n_inh=5,
    i_bg=1.2,
    duration=120.0,
    dt=0.1,
    tau_m=20.0,
    tau_syn=5.0,
    v_rest=-65.0,
    v_reset=-70.0,
    v_th=-55.0,
    r_m=10.0,
    t_ref=2.0,
    a_plus=0.01,
    a_minus=0.0105,
    tau_plus=20.0,
    tau_minus=20.0,
    w_min=0.0,
    w_max=1.0,
    dopamine_baseline=0.0,
    dopamine_tau=200.0,
    eligibility_tau=1000.0,
)


def _base_weights():
    return _sample_network_weights(
        20, 5, 0.2, 0.1, 0.5, 3, sparse_weights=False
    )


def _td_signal():
    return n_step_rpe(
        [30.0, 70.0], [0, 0], [0.02, 0.0], [None, None], 2, 120.0, 0.1,
        n_step=2, gamma=0.9, value_lr=0.5,
    )


def test_n_step_dense_csr_core_equivalent():
    base = _base_weights()
    td = _td_signal()
    kwargs = dict(_CORE_COMMON, dopamine_deltas=td["dopamine_deltas"])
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


def test_n_step_wrapper_dense_matches_core():
    base = _base_weights()
    td = _td_signal()
    core = _simulate_stdp_dynamics(
        base.copy(), **_CORE_COMMON, dopamine_deltas=td["dopamine_deltas"]
    )
    wrapper = simulate_lif_network_stdp(
        n_exc=20, n_inh=5, p_connect=0.2, duration=120.0, dt=0.1, seed=3,
        dopamine_deltas=td["dopamine_deltas"],
    )
    assert np.allclose(
        _dense(core["weights"]), _dense(wrapper["weights"]),
        rtol=1e-12, atol=1e-12,
    )


def test_n_step_csr_structure_preserved():
    base = _base_weights()
    td = _td_signal()
    csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **_CORE_COMMON,
        dopamine_deltas=td["dopamine_deltas"],
    )
    assert sparse.isspmatrix_csr(csr["weights"])
    assert csr["weights"].nnz == csr["initial_weights"].nnz
    assert np.array_equal(csr["weights"].indptr, csr["initial_weights"].indptr)
    assert np.array_equal(csr["weights"].indices, csr["initial_weights"].indices)


def test_n_step_triplet_dense_csr_equivalent():
    base = _base_weights()
    td = _td_signal()
    kwargs = dict(
        _CORE_COMMON,
        a3_plus=0.0062,
        a3_minus=0.00023,
        dopamine_deltas=td["dopamine_deltas"],
    )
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


_CONDUCTANCE_COMMON = dict(
    n_exc=20,
    n_inh=5,
    i_bg=1.2,
    duration=120.0,
    dt=0.1,
    tau_m=20.0,
    tau_exc=5.0,
    tau_inh=10.0,
    v_rest=-65.0,
    v_reset=-70.0,
    v_th=-55.0,
    r_m=10.0,
    t_ref=2.0,
    e_exc=0.0,
    e_inh=-80.0,
    a_plus=0.001,
    a_minus=0.00105,
    tau_plus=20.0,
    tau_minus=20.0,
    w_min=0.0,
    w_max=0.1,
    dopamine_baseline=0.0,
    dopamine_tau=200.0,
    eligibility_tau=1000.0,
)


def _base_conductance():
    return _sample_network_weights(
        20, 5, 0.2, 0.01, 0.05, 3, sparse_weights=False
    )


def test_n_step_conductance_dense_csr_core_equivalent():
    base = _base_conductance()
    td = _td_signal()
    kwargs = dict(
        _CONDUCTANCE_COMMON, dopamine_deltas=td["dopamine_deltas"]
    )
    dense = _simulate_conductance_stdp_dynamics(base.copy(), **kwargs)
    csr = _simulate_conductance_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **kwargs
    )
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


def test_n_step_conductance_wrapper_dense_matches_core():
    base = _base_conductance()
    td = _td_signal()
    core = _simulate_conductance_stdp_dynamics(
        base.copy(), **_CONDUCTANCE_COMMON,
        dopamine_deltas=td["dopamine_deltas"],
    )
    wrapper = simulate_lif_network_conductance_stdp(
        n_exc=20, n_inh=5, p_connect=0.2, duration=120.0, dt=0.1, seed=3,
        dopamine_deltas=td["dopamine_deltas"],
    )
    assert np.allclose(
        _dense(core["weights"]), _dense(wrapper["weights"]),
        rtol=1e-12, atol=1e-12,
    )


def test_n_step_sparse_conductance_wrapper_accepts_deltas():
    td = _multi_event()
    result = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, dopamine_deltas=td["dopamine_deltas"]
    )
    assert sparse.isspmatrix_csr(result["weights"])
    assert result["weight_updates"] > 0
    assert np.all(np.isfinite(result["weights"].data))


def test_n_step_metrics_finite():
    td = _multi_event()
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=td["dopamine_deltas"]
    )
    assert np.all(np.isfinite(_dense(result["weights"])))
    assert np.all(np.isfinite(_dense(result["weight_delta"])))
