"""Tests for the tabular TD(0) critic and its dopamine deltas in STDP."""

import re

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.plasticity import (
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_conductance_stdp_sparse,
    simulate_lif_network_stdp,
    simulate_lif_network_stdp_sparse,
)
from spiking_lab.reward import rescorla_wagner_rpe, td0_rpe

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)
N_STEPS = 1500


def _dense(value):
    return value.toarray() if sparse.issparse(value) else value


def _td(times, states, rewards, next_states, n_states=2, **kwargs):
    kwargs.setdefault("gamma", 0.9)
    kwargs.setdefault("value_lr", 0.5)
    return td0_rpe(
        times, states, rewards, next_states, n_states, 100.0, 0.1, **kwargs
    )


def _spikes_equal(left, right):
    if len(left) != len(right):
        return False
    return all(np.array_equal(a, b) for a, b in zip(left, right))


# ---------------------------------------------------------------------------
# Tabular TD(0) critic
# ---------------------------------------------------------------------------


def test_td0_single_terminal_event():
    result = _td([25.0], [0], [1.0], [None])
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
    assert result["gamma"] == 0.9
    assert result["value_lr"] == 0.5
    assert result["value_initial"] == 0.0
    dd = result["dopamine_deltas"]
    assert dd.shape == (1000,)
    assert dd[250] == 1.0
    assert np.count_nonzero(dd) == 1


def test_td0_bootstrap_uses_next_state_value():
    result = _td([10.0, 50.0], [1, 0], [1.0, 0.0], [None, 1])
    assert result["td_targets"] == pytest.approx([1.0, 0.45])
    assert result["deltas"] == pytest.approx([1.0, 0.45])
    assert result["values_before"] == pytest.approx([0.0, 0.0])
    assert result["values_after"] == pytest.approx([0.5, 0.225])
    assert result["value_table"] == pytest.approx([0.225, 0.5])
    dd = result["dopamine_deltas"]
    assert dd[100] == pytest.approx(1.0)
    assert dd[500] == pytest.approx(0.45)
    assert np.count_nonzero(dd) == 2


def test_td0_chain_backward_bootstraps_through_states():
    # Processed in list order: reward state first, then predecessors.
    result = _td(
        [90.0, 70.0, 50.0, 30.0],
        [3, 2, 1, 0],
        [1.0, 0.0, 0.0, 0.0],
        [None, 3, 2, 1],
        n_states=4,
    )
    assert result["event_steps"] == [900, 700, 500, 300]
    assert result["td_targets"] == pytest.approx([1.0, 0.45, 0.2025, 0.091125])
    assert result["deltas"] == pytest.approx([1.0, 0.45, 0.2025, 0.091125])
    assert result["values_before"] == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert result["values_after"] == pytest.approx(
        [0.5, 0.225, 0.10125, 0.0455625]
    )
    assert result["value_table"] == pytest.approx(
        [0.0455625, 0.10125, 0.225, 0.5]
    )


def test_td0_forward_chain_episode_only_reward_state_moves():
    result = _td(
        [30.0, 50.0, 70.0, 90.0],
        [0, 1, 2, 3],
        [0.0, 0.0, 0.0, 1.0],
        [1, 2, 3, None],
        n_states=4,
    )
    assert result["deltas"] == pytest.approx([0.0, 0.0, 0.0, 1.0])
    assert result["value_table"] == pytest.approx([0.0, 0.0, 0.0, 0.5])


def test_td0_chain_converges_to_discounted_returns():
    times = [30.0, 50.0, 70.0, 90.0]
    states = [0, 1, 2, 3]
    rewards = [0.0, 0.0, 0.0, 1.0]
    next_states = [1, 2, 3, None]
    kwargs = dict(
        gamma=0.9, value_lr=0.5, value_initial=0.0
    )
    table = None
    for _ in range(300):
        result = td0_rpe(
            times, states, rewards, next_states, 4, 100.0, 0.1,
            **{**kwargs, "value_initial": 0.0 if table is None else table},
        )
        table = result["value_table"]
    assert isinstance(result["value_initial"], list)
    assert table == pytest.approx([0.729, 0.81, 0.9, 1.0], abs=1e-3)


def test_td0_gamma_zero_terminal_matches_rescorla_wagner():
    times = [10.0, 50.0, 90.0]
    rewards = [1.0, 1.0, 1.0]
    rw = rescorla_wagner_rpe(
        times, rewards, 100.0, 0.1, value_lr=0.5, value_initial=0.0
    )
    td = _td(times, [0, 0, 0], rewards, [None, None, None], gamma=0.0)
    assert td["deltas"] == pytest.approx(rw["deltas"])
    assert td["values_before"] == pytest.approx(rw["values_before"])
    assert td["values_after"] == pytest.approx(rw["values_after"])
    assert td["value_table"][0] == pytest.approx(rw["value_final"])
    assert np.array_equal(td["dopamine_deltas"], rw["dopamine_deltas"])


def test_td0_gamma_zero_ignores_next_state_bootstrap():
    with_next = _td(
        [10.0, 50.0], [1, 0], [1.0, 0.0], [None, 1], gamma=0.0
    )
    terminal = _td(
        [10.0, 50.0], [1, 0], [1.0, 0.0], [None, None], gamma=0.0
    )
    assert with_next["deltas"] == pytest.approx(terminal["deltas"])
    assert with_next["dopamine_deltas"] == pytest.approx(
        terminal["dopamine_deltas"]
    )


def test_td0_states_are_independent_tables():
    result = _td(
        [10.0, 20.0, 30.0],
        [0, 1, 0],
        [1.0, 0.0, 1.0],
        [None, None, None],
        n_states=2,
        value_lr=0.5,
    )
    assert result["deltas"] == pytest.approx([1.0, 0.0, 0.5])
    assert result["value_table"] == pytest.approx([0.75, 0.0])


def test_td0_zero_learning_rate_keeps_table_unchanged():
    result = _td(
        [10.0, 50.0], [1, 0], [1.0, 0.0], [None, 1], value_lr=0.0
    )
    assert result["deltas"] == pytest.approx([1.0, 0.0])
    assert result["values_before"] == pytest.approx([0.0, 0.0])
    assert result["values_after"] == pytest.approx([0.0, 0.0])
    assert result["value_table"] == pytest.approx([0.0, 0.0])


def test_td0_value_initial_fills_every_state():
    result = _td(
        [25.0], [1], [1.0], [None], n_states=3, value_initial=0.2, value_lr=0.25
    )
    assert result["deltas"] == pytest.approx([0.8])
    assert result["values_before"] == pytest.approx([0.2])
    assert result["values_after"] == pytest.approx([0.4])
    assert result["value_table"] == pytest.approx([0.2, 0.4, 0.2])


def test_td0_zero_reward_zero_rpe_gates_plasticity():
    result = _td(
        [10.0, 50.0], [0, 1], [0.0, 0.0], [1, None], n_states=2
    )
    assert result["deltas"] == pytest.approx([0.0, 0.0])
    assert np.all(result["dopamine_deltas"] == 0.0)
    assert result["value_table"] == pytest.approx([0.0, 0.0])


def test_td0_negative_error_when_state_value_exceeds_reward():
    result = _td(
        [10.0, 50.0], [0, 0], [1.0, 0.5], [None, None], value_lr=1.0
    )
    assert result["deltas"] == pytest.approx([1.0, -0.5])
    assert result["value_table"] == pytest.approx([0.5, 0.0])
    dd = result["dopamine_deltas"]
    assert dd[100] == pytest.approx(1.0)
    assert dd[500] == pytest.approx(-0.5)


def test_td0_events_sharing_a_step_are_summed_in_order():
    result = _td(
        [10.00, 10.04], [0, 0], [1.0, 0.5], [None, None], value_lr=1.0
    )
    assert result["event_steps"] == [100, 100]
    assert result["deltas"] == pytest.approx([1.0, -0.5])
    assert result["dopamine_deltas"][100] == pytest.approx(0.5)
    assert np.count_nonzero(result["dopamine_deltas"]) == 1


def test_td0_step_rounding_matches_nearest_and_clips_to_last_step():
    result = td0_rpe(
        [0.0, 99.96], [0, 1], [0.0, 0.0], [None, None], 2, 100.0, 0.1
    )
    assert result["event_steps"] == [0, 999]


def test_td0_unsorted_times_are_processed_in_list_order():
    result = _td(
        [90.0, 10.0], [1, 0], [1.0, 0.0], [None, 1], n_states=2
    )
    assert result["event_times"] == [90.0, 10.0]
    assert result["event_steps"] == [900, 100]
    assert result["deltas"] == pytest.approx([1.0, 0.45])
    assert result["value_table"] == pytest.approx([0.225, 0.5])
    dd = result["dopamine_deltas"]
    assert dd[900] == pytest.approx(1.0)
    assert dd[100] == pytest.approx(0.45)


def test_td0_empty_events_return_zero_increments():
    result = td0_rpe([], [], [], [], 3, 100.0, 0.1, value_initial=0.25)
    assert result["event_times"] == []
    assert result["event_steps"] == []
    assert result["states"] == []
    assert result["next_states"] == []
    assert result["deltas"] == []
    assert result["td_targets"] == []
    assert result["value_table"] == pytest.approx([0.25, 0.25, 0.25])
    assert result["dopamine_deltas"].shape == (1000,)
    assert np.all(result["dopamine_deltas"] == 0.0)


def test_td0_return_keys_and_types():
    result = _td([25.0], [1], [0.5], [0], n_states=2)
    expected = {
        "event_times",
        "event_steps",
        "states",
        "next_states",
        "rewards",
        "deltas",
        "td_targets",
        "values_before",
        "values_after",
        "value_table",
        "dopamine_deltas",
        "n_states",
        "duration",
        "dt",
        "gamma",
        "value_lr",
        "value_initial",
    }
    assert set(result) == expected
    assert result["deltas"] == pytest.approx([0.5])
    assert result["td_targets"] == pytest.approx([0.5])
    assert result["value_table"] == pytest.approx([0.0, 0.25])
    assert isinstance(result["dopamine_deltas"], np.ndarray)
    assert result["dopamine_deltas"].dtype == float


def test_td0_value_initial_sequence_sets_table_and_continues():
    result = _td(
        [25.0], [0], [1.0], [None], n_states=2, value_initial=[0.4, 0.1]
    )
    assert result["value_initial"] == [0.4, 0.1]
    assert result["deltas"] == pytest.approx([0.6])
    assert result["values_before"] == pytest.approx([0.4])
    assert result["values_after"] == pytest.approx([0.7])
    assert result["value_table"] == pytest.approx([0.7, 0.1])


@pytest.mark.parametrize(
    "bad_initial",
    [[0.1], [0.1, np.nan], [[0.1, 0.2]], "x"],
)
def test_td0_validation_bad_value_initial_sequence(bad_initial):
    with pytest.raises(ValueError, match="value_initial"):
        _td([25.0], [0], [1.0], [None], n_states=2, value_initial=bad_initial)


def test_td0_accepts_integer_valued_float_states():
    result = _td([25.0], [1.0], [0.5], [0.0], n_states=2)
    assert result["states"] == [1]
    assert result["next_states"] == [0]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(gamma=-0.1), "gamma must be finite and lie in [0, 1]"),
        (dict(gamma=1.1), "gamma must be finite and lie in [0, 1]"),
        (dict(gamma=np.nan), "gamma must be finite and lie in [0, 1]"),
        (dict(value_lr=-0.1), "value_lr must be finite and lie in [0, 1]"),
        (dict(value_lr=1.1), "value_lr must be finite and lie in [0, 1]"),
        (dict(value_lr=np.inf), "value_lr must be finite and lie in [0, 1]"),
        (dict(value_initial=np.nan), "value_initial must be finite"),
        (dict(value_initial=np.inf), "value_initial must be finite"),
    ],
)
def test_td0_validation_bad_scalars(kwargs, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        _td([25.0], [0], [1.0], [None], **kwargs)


@pytest.mark.parametrize("n_states", [0, -1, 1.5, True, "2"])
def test_td0_validation_bad_n_states(n_states):
    with pytest.raises(ValueError, match="n_states must be an integer >= 1"):
        td0_rpe([25.0], [0], [1.0], [None], n_states, 100.0, 0.1)


@pytest.mark.parametrize(
    "duration, dt, message",
    [
        (0.0, 0.1, "duration must be finite and positive"),
        (-1.0, 0.1, "duration must be finite and positive"),
        (np.nan, 0.1, "duration must be finite and positive"),
        (100.0, 0.0, "dt must be finite and positive"),
        (100.0, np.inf, "dt must be finite and positive"),
        (0.05, 1.0, "duration / dt must cover at least one step"),
    ],
)
def test_td0_validation_bad_duration(duration, dt, message):
    with pytest.raises(ValueError, match=message):
        td0_rpe([0.0], [0], [0.0], [None], 2, duration, dt)


def test_td0_validation_bad_event_times():
    with pytest.raises(ValueError, match="event_times must be a sequence"):
        td0_rpe(25.0, [0], [1.0], [None], 2, 100.0, 0.1)
    with pytest.raises(ValueError, match="event_times must be finite"):
        td0_rpe([np.nan], [0], [1.0], [None], 2, 100.0, 0.1)
    with pytest.raises(ValueError, match="event_times must lie in \\[0, duration\\)"):
        td0_rpe([-1.0], [0], [1.0], [None], 2, 100.0, 0.1)
    with pytest.raises(ValueError, match="event_times must lie in \\[0, duration\\)"):
        td0_rpe([100.0], [0], [1.0], [None], 2, 100.0, 0.1)
    with pytest.raises(ValueError, match="one-dimensional"):
        td0_rpe([[25.0]], [0], [1.0], [None], 2, 100.0, 0.1)


def test_td0_validation_bad_rewards():
    with pytest.raises(ValueError, match="rewards must be a sequence"):
        td0_rpe([25.0], [0], 1.0, [None], 2, 100.0, 0.1)
    with pytest.raises(ValueError, match="rewards must be finite"):
        td0_rpe([25.0], [0], [np.nan], [None], 2, 100.0, 0.1)
    with pytest.raises(ValueError, match="rewards must have the same length"):
        td0_rpe([25.0, 50.0], [0, 0], [1.0], [None, None], 2, 100.0, 0.1)
    with pytest.raises(ValueError, match="one-dimensional"):
        td0_rpe([25.0], [0], [[1.0]], [None], 2, 100.0, 0.1)


def test_td0_validation_bad_states():
    with pytest.raises(ValueError, match="states must be a sequence"):
        td0_rpe([25.0], 0, [1.0], [None], 2, 100.0, 0.1)
    with pytest.raises(ValueError, match="states must have the same length"):
        td0_rpe([25.0, 50.0], [0], [1.0, 0.0], [None, None], 2, 100.0, 0.1)
    for bad in (-1, 2, 0.5, True, "0", None):
        with pytest.raises(ValueError, match=r"states\[0\] must be an integer"):
            td0_rpe([25.0], [bad], [1.0], [None], 2, 100.0, 0.1)


def test_td0_validation_bad_next_states():
    with pytest.raises(ValueError, match="next_states must be a sequence"):
        td0_rpe([25.0], [0], [1.0], 1, 2, 100.0, 0.1)
    with pytest.raises(ValueError, match="next_states must have the same length"):
        td0_rpe([25.0, 50.0], [0, 0], [1.0, 0.0], [None], 2, 100.0, 0.1)
    for bad in (-1, 2, 0.5, True, "1", np.nan):
        with pytest.raises(
            ValueError, match=r"next_states\[0\] must be None or an integer"
        ):
            td0_rpe([25.0], [0], [1.0], [bad], 2, 100.0, 0.1)


# ---------------------------------------------------------------------------
# Integration with the network STDP simulators
# ---------------------------------------------------------------------------


def test_td0_zero_deltas_match_disabled_plasticity():
    zero = np.zeros(N_STEPS)
    result = simulate_lif_network_stdp(**SMALL, dopamine_deltas=zero)
    direct = simulate_lif_network_stdp(**SMALL)
    assert result["weight_updates"] == 0
    assert np.all(_dense(result["weight_delta"]) == 0.0)
    assert np.array_equal(
        _dense(result["weights"]), _dense(result["initial_weights"])
    )
    assert direct["weight_updates"] > 0


def test_td0_deltas_drive_current_based_dense_network():
    td = td0_rpe(
        [50.0, 80.0], [0, 1], [1.0, 0.0], [1, None], 2, 150.0, 0.1,
        gamma=0.9, value_lr=0.5,
    )
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=td["dopamine_deltas"]
    )
    assert result["weight_updates"] > 0
    assert np.all(np.isfinite(_dense(result["weights"])))
    # Same deltas through the sparse wrapper must also work and keep CSR.
    sparse_result = simulate_lif_network_stdp_sparse(
        **SMALL, dopamine_deltas=td["dopamine_deltas"]
    )
    assert sparse_result["weight_updates"] > 0
    assert sparse.isspmatrix_csr(sparse_result["weights"])
    assert sparse_result["weights"].nnz == sparse_result["initial_weights"].nnz


def test_td0_gamma_zero_matches_rescorla_wagner_on_network():
    rw = rescorla_wagner_rpe([50.0], [0.02], 150.0, 0.1)
    td = td0_rpe([50.0], [0], [0.02], [None], 1, 150.0, 0.1, gamma=0.0)
    by_rw = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=rw["dopamine_deltas"]
    )
    by_td = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=td["dopamine_deltas"]
    )
    assert by_rw["weight_updates"] > 0
    assert np.allclose(
        _dense(by_rw["weight_delta"]), _dense(by_td["weight_delta"])
    )
    assert np.allclose(_dense(by_rw["weights"]), _dense(by_td["weights"]))
    assert _spikes_equal(by_rw["spike_times"], by_td["spike_times"])


def test_td0_deltas_drive_conductance_dense_and_sparse_networks():
    td = td0_rpe(
        [50.0, 80.0], [0, 1], [1.0, 0.0], [1, None], 2, 150.0, 0.1,
        gamma=0.9, value_lr=0.5,
    )
    deltas = td["dopamine_deltas"]
    dense = simulate_lif_network_conductance_stdp(
        **SMALL, dopamine_deltas=deltas
    )
    assert dense["weight_updates"] > 0
    assert np.all(np.isfinite(_dense(dense["weights"])))
    sparse_result = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, dopamine_deltas=deltas
    )
    assert sparse_result["weight_updates"] > 0
    assert sparse.isspmatrix_csr(sparse_result["weights"])
    assert sparse_result["weights"].nnz == sparse_result["initial_weights"].nnz
