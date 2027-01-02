"""Tests for the tabular TD(lambda) critic and its dopamine deltas in STDP."""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.plasticity import (
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_conductance_stdp_sparse,
    simulate_lif_network_stdp,
    simulate_lif_network_stdp_sparse,
)
from spiking_lab.reward import td0_rpe, td_lambda_rpe

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)
N_STEPS = 1500


def _dense(value):
    return value.toarray() if sparse.issparse(value) else value


def _td(times, states, rewards, next_states, n_states=2, **kwargs):
    kwargs.setdefault("gamma", 0.9)
    kwargs.setdefault("lamda", 0.5)
    kwargs.setdefault("value_lr", 0.5)
    return td_lambda_rpe(
        times, states, rewards, next_states, n_states, 100.0, 0.1, **kwargs
    )


def _run_chain(episodes, lamda, gamma=0.9, value_lr=0.1):
    table = 0.0
    result = None
    for _ in range(episodes):
        result = td_lambda_rpe(
            [30.0, 50.0, 70.0, 90.0],
            [0, 1, 2, 3],
            [0.0, 0.0, 0.0, 1.0],
            [1, 2, 3, None],
            4,
            100.0,
            0.1,
            gamma=gamma,
            lamda=lamda,
            value_lr=value_lr,
            value_initial=table,
        )
        table = result["value_table"]
    return result


# ---------------------------------------------------------------------------
# Hand-derived update rules
# ---------------------------------------------------------------------------


def test_td_lambda_single_terminal_event():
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
    assert result["lamda"] == 0.5
    assert result["value_lr"] == 0.5
    assert result["value_initial"] == 0.0
    dd = result["dopamine_deltas"]
    assert dd.shape == (1000,)
    assert dd[250] == 1.0
    assert np.count_nonzero(dd) == 1


def test_td_lambda_default_lamda_is_point_nine():
    result = td_lambda_rpe(
        [10.0], [0], [1.0], [None], 2, 100.0, 0.1, gamma=0.9, value_lr=0.5
    )
    assert result["lamda"] == 0.9
    assert result["deltas"] == [1.0]
    assert result["value_table"] == pytest.approx([0.5, 0.0])


def test_td_lambda_hand_derived_trace_same_state():
    # gamma*lamda = 0.45; event 1: e=[1,0], delta=1, V=[0.5,0]
    # event 2: e=[0.45,0]+[1,0]=[1.45,0], delta=0-0.5=-0.5,
    # V0 = 0.5 + 0.5*(-0.5)*1.45 = 0.1375
    result = _td([10.0, 20.0], [0, 0], [1.0, 0.0], [None, None])
    assert result["deltas"] == pytest.approx([1.0, -0.5])
    assert result["td_targets"] == pytest.approx([1.0, 0.0])
    assert result["values_before"] == pytest.approx([0.0, 0.5])
    assert result["values_after"] == pytest.approx([0.5, 0.1375])
    assert result["value_table"] == pytest.approx([0.1375, 0.0])


def test_td_lambda_hand_derived_trace_updates_previous_state():
    # event 1: s=0, r=1 -> e=[1,0], delta=1, V=[0.5,0]
    # event 2: s=1, r=1 -> e=[0.45,1], delta=1,
    # V=[0.5+0.5*0.45, 0+0.5*1]=[0.725,0.5]
    result = _td([10.0, 20.0], [0, 1], [1.0, 1.0], [None, None])
    assert result["deltas"] == pytest.approx([1.0, 1.0])
    assert result["values_before"] == pytest.approx([0.0, 0.0])
    assert result["values_after"] == pytest.approx([0.5, 0.5])
    assert result["value_table"] == pytest.approx([0.725, 0.5])


def test_td_lambda_hand_derived_three_events_lamda_one():
    # gamma*lamda = 0.9. Traces: [1] -> 0.9+1=1.9 -> 0.9*1.9+1=2.71
    # deltas: 1.0, -0.5, -0.025; values after: 0.5, 0.025, -0.008875
    result = _td(
        [10.0, 20.0, 30.0], [0, 0, 0], [1.0, 0.0, 0.0], [None, None, None],
        lamda=1.0,
    )
    assert result["deltas"] == pytest.approx([1.0, -0.5, -0.025])
    assert result["values_before"] == pytest.approx([0.0, 0.5, 0.025])
    assert result["values_after"] == pytest.approx(
        [0.5, 0.025, -0.008875]
    )
    assert result["value_table"] == pytest.approx([-0.008875, 0.0])


def test_td_lambda_nonterminal_bootstrap_enters_target():
    # event 1: s=0, r=1, terminal -> V0=0.5, e=[1,0]
    # event 2: s=1, r=0, next=0 -> target=0.9*0.5=0.45, delta=0.45,
    # e=[0.45,1]; V0=0.5+0.5*0.45*0.45=0.60125; V1=0.5*0.45*1=0.225
    result = _td([10.0, 50.0], [0, 1], [1.0, 0.0], [None, 0])
    assert result["td_targets"] == pytest.approx([1.0, 0.45])
    assert result["deltas"] == pytest.approx([1.0, 0.45])
    assert result["values_before"] == pytest.approx([0.0, 0.0])
    assert result["values_after"] == pytest.approx([0.5, 0.225])
    assert result["value_table"] == pytest.approx([0.60125, 0.225])


def test_td_lambda_terminal_next_state_ignores_bootstrap():
    without_next = _td([10.0, 20.0], [0, 0], [0.2, 1.0], [None, None])
    with_next = _td([10.0, 20.0], [0, 0], [0.2, 1.0], [1, None])
    # Event 1 bootstrap differs (0 vs gamma*V1), so deltas differ; check
    # that the terminal event 2 has target exactly equal to its reward.
    assert without_next["td_targets"][1] == pytest.approx(1.0)
    assert with_next["td_targets"][1] == pytest.approx(1.0)
    assert without_next["td_targets"][0] == pytest.approx(0.2)
    assert with_next["td_targets"][0] == pytest.approx(0.2)


def test_td_lambda_negative_reward_is_not_clipped():
    result = _td([10.0], [0], [-1.0], [None])
    assert result["deltas"] == [-1.0]
    assert result["values_after"] == [-0.5]
    assert result["value_table"] == pytest.approx([-0.5, 0.0])


def test_td_lambda_lamda_zero_equals_td0_rpe():
    kwargs = dict(gamma=0.9, value_lr=0.3)
    times = [10.0, 25.0, 40.0, 60.0, 85.0]
    states = [0, 1, 0, 2, 1]
    rewards = [0.0, 0.5, 0.0, 1.0, 0.0]
    next_states = [1, 2, None, 1, None]
    lam = td_lambda_rpe(
        times, states, rewards, next_states, 3, 100.0, 0.1, lamda=0.0, **kwargs
    )
    td0 = td0_rpe(
        times, states, rewards, next_states, 3, 100.0, 0.1, **kwargs
    )
    assert lam["deltas"] == pytest.approx(td0["deltas"], abs=1e-15)
    assert lam["td_targets"] == pytest.approx(td0["td_targets"], abs=1e-15)
    assert lam["values_before"] == pytest.approx(td0["values_before"], abs=1e-15)
    assert lam["values_after"] == pytest.approx(td0["values_after"], abs=1e-15)
    assert lam["value_table"] == pytest.approx(td0["value_table"], abs=1e-15)
    assert np.array_equal(lam["dopamine_deltas"], td0["dopamine_deltas"])
    assert lam["event_steps"] == td0["event_steps"]


def test_td_lambda_gamma_zero_makes_lamda_irrelevant():
    times, states = [10.0, 30.0, 50.0], [0, 1, 0]
    rewards, next_states = [1.0, 0.5, 0.2], [1, 0, None]
    one = td_lambda_rpe(
        times, states, rewards, next_states, 2, 100.0, 0.1,
        gamma=0.0, lamda=1.0, value_lr=0.5,
    )
    half = td_lambda_rpe(
        times, states, rewards, next_states, 2, 100.0, 0.1,
        gamma=0.0, lamda=0.5, value_lr=0.5,
    )
    zero = td_lambda_rpe(
        times, states, rewards, next_states, 2, 100.0, 0.1,
        gamma=0.0, lamda=0.0, value_lr=0.5,
    )
    for other in (half, zero):
        assert one["deltas"] == pytest.approx(other["deltas"], abs=1e-15)
        assert one["value_table"] == pytest.approx(
            other["value_table"], abs=1e-15
        )
        assert one["values_after"] == pytest.approx(
            other["values_after"], abs=1e-15
        )


def test_td_lambda_differs_from_td0_when_lamda_positive():
    kwargs = dict(gamma=0.9, value_lr=0.5)
    lam = _td([10.0, 20.0], [0, 1], [1.0, 1.0], [None, None], **kwargs)
    td0 = td0_rpe(
        [10.0, 20.0], [0, 1], [1.0, 1.0], [None, None], 2, 100.0, 0.1, **kwargs
    )
    assert lam["deltas"] == pytest.approx(td0["deltas"])
    assert lam["value_table"][0] == pytest.approx(0.725)
    assert td0["value_table"][0] == pytest.approx(0.5)
    assert lam["value_table"][0] != pytest.approx(td0["value_table"][0])


def test_td_lambda_differs_from_td0_when_lamda_positive2():
    # A second event on the same state changes its own delta through the
    # trace: lamda=0.5 gives delta=-0.5, td0 would give delta=-0.5 as well,
    # but the value after the second event differs (0.1375 vs 0.25).
    lam = _td([10.0, 20.0], [0, 0], [1.0, 0.0], [None, None])
    td0 = td0_rpe(
        [10.0, 20.0], [0, 0], [1.0, 0.0], [None, None], 2, 100.0, 0.1,
        gamma=0.9, value_lr=0.5,
    )
    assert lam["deltas"] == pytest.approx(td0["deltas"])
    assert lam["value_table"][0] == pytest.approx(0.1375)
    assert td0["value_table"][0] == pytest.approx(0.25)


def test_td_lambda_trace_persists_between_events_only():
    first = _td([10.0, 20.0], [0, 1], [1.0, 1.0], [None, None])
    repeat = _td([10.0, 20.0], [0, 1], [1.0, 1.0], [None, None])
    assert first["value_table"] == repeat["value_table"]
    # Fresh call must not inherit state 0's trace from the previous run.
    fresh = _td([10.0], [1], [1.0], [None])
    assert fresh["value_table"] == pytest.approx([0.0, 0.5])
    assert fresh["deltas"] == [1.0]


# ---------------------------------------------------------------------------
# Inputs, validation and output contract
# ---------------------------------------------------------------------------


def test_td_lambda_empty_events_gives_zero_deltas():
    result = td_lambda_rpe([], [], [], [], 2, 100.0, 0.1)
    assert result["deltas"] == []
    assert result["value_table"] == [0.0, 0.0]
    assert result["dopamine_deltas"].shape == (1000,)
    assert np.count_nonzero(result["dopamine_deltas"]) == 0
    assert result["value_initial"] == 0.0


def test_td_lambda_preserves_given_order_not_sorted_times():
    # Times 50 then 10: processed in list order (no sort), steps stay mapped
    # to their own times.
    result = _td([50.0, 10.0], [0, 1], [0.5, 0.5], [None, None])
    assert result["event_times"] == [50.0, 10.0]
    assert result["event_steps"] == [500, 100]
    assert result["deltas"] == pytest.approx([0.5, 0.5])
    # event 1: e=[1,0], V0=0.25; event 2: e=[0.45,1], delta=0.5,
    # V0=0.25+0.5*0.5*0.45=0.3625, V1=0.25
    assert result["value_table"] == pytest.approx([0.3625, 0.25])
    dd = result["dopamine_deltas"]
    assert dd[500] == pytest.approx(0.5)
    assert dd[100] == pytest.approx(0.5)
    assert np.count_nonzero(dd) == 2


def test_td_lambda_events_sharing_a_step_are_summed():
    # 10.0 and 10.04 both snap to step 100 (rint(10.04/0.1)=100)
    result = _td([10.0, 10.04], [0, 1], [1.0, 1.0], [None, None])
    dd = result["dopamine_deltas"]
    assert result["event_steps"] == [100, 100]
    assert dd[100] == pytest.approx(2.0)
    assert np.count_nonzero(dd) == 1


def test_td_lambda_dopamine_deltas_map_each_event_to_nearest_step():
    result = _td(
        [12.34, 45.67, 99.94], [0, 1, 0], [0.1, 0.2, 0.3], [None, None, 1]
    )
    dd = result["dopamine_deltas"]
    assert result["event_steps"] == [123, 457, 999]
    assert dd.shape == (1000,)
    assert dd[123] == pytest.approx(result["deltas"][0])
    assert dd[457] == pytest.approx(result["deltas"][1])
    assert dd[999] == pytest.approx(result["deltas"][2])
    assert np.count_nonzero(dd) == 3


def test_td_lambda_value_initial_scalar_is_used():
    result = _td([10.0], [0], [1.0], [None], value_initial=0.5)
    # delta=1.0-0.5=0.5; V0=0.5+0.5*0.5=0.75
    assert result["deltas"] == pytest.approx([0.5])
    assert result["value_table"] == pytest.approx([0.75, 0.5])
    assert result["value_initial"] == 0.5


def test_td_lambda_value_initial_sequence_sets_table():
    result = _td(
        [10.0, 30.0], [1, 0], [0.4, 0.8], [None, 1], value_initial=[0.2, 0.5]
    )
    # V=[0.2,0.5]; event1: s=1 r=0.4 delta=-0.1; e=[0,1];
    # V1=0.5-0.05*... lr=0.5 -> V1=0.45, V0 unchanged 0.2
    # event2: s=0 r=0.8 next=1 -> target=0.8+0.9*0.45=1.205, delta=1.005
    # e=[0.45,0.45(gamma*lamda*e1? e1 at s1=[0,1], decay 0.45 -> [0,0.45],
    # then e[0]+=1 -> [1,0.45]); V0=0.2+0.5*1.005*1=0.7025;
    # V1=0.45+0.5*1.005*0.45=0.676125
    assert result["deltas"] == pytest.approx([-0.1, 1.005])
    assert result["value_table"] == pytest.approx([0.7025, 0.676125])
    assert result["value_initial"] == [0.2, 0.5]


def test_td_lambda_value_initial_continues_from_value_table():
    first = _td([10.0], [0], [1.0], [None])
    second = _td(
        [20.0], [1], [1.0], [None], value_initial=first["value_table"]
    )
    assert second["deltas"] == [1.0]
    assert second["values_before"] == [0.0]
    assert second["value_table"] == pytest.approx([0.5, 0.5])


def test_td_lambda_result_contract_keys_and_types():
    result = _td([10.0, 20.0], [0, 1], [1.0, 1.0], [None, None])
    expected_keys = {
        "event_times", "event_steps", "states", "next_states", "rewards",
        "deltas", "td_targets", "values_before", "values_after",
        "value_table", "dopamine_deltas", "n_states", "duration", "dt",
        "gamma", "lamda", "value_lr", "value_initial",
    }
    assert expected_keys <= set(result)
    assert isinstance(result["dopamine_deltas"], np.ndarray)
    assert result["dopamine_deltas"].dtype == np.float64
    assert all(isinstance(v, float) for v in result["deltas"])
    assert all(isinstance(v, int) for v in result["event_steps"])


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_td_lambda_invalid_lamda(bad):
    with pytest.raises(ValueError, match="lamda"):
        _td([10.0], [0], [1.0], [None], lamda=bad)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_td_lambda_invalid_duration_dt(bad):
    with pytest.raises(ValueError):
        td_lambda_rpe([10.0], [0], [1.0], [None], 2, bad, 0.1)
    with pytest.raises(ValueError):
        td_lambda_rpe([10.0], [0], [1.0], [None], 2, 100.0, bad)


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "2"])
def test_td_lambda_invalid_n_states(bad):
    with pytest.raises(ValueError):
        td_lambda_rpe([10.0], [0], [1.0], [None], bad, 100.0, 0.1)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_td_lambda_invalid_gamma(bad):
    with pytest.raises(ValueError, match="gamma"):
        _td([10.0], [0], [1.0], [None], gamma=bad)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_td_lambda_invalid_value_lr(bad):
    with pytest.raises(ValueError, match="value_lr"):
        _td([10.0], [0], [1.0], [None], value_lr=bad)


@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), [0.0], [0.0, 0.0, 0.0], [[0.0]]]
)
def test_td_lambda_invalid_value_initial(bad):
    with pytest.raises(ValueError, match="value_initial"):
        _td([10.0], [0], [1.0], [None], value_initial=bad)


@pytest.mark.parametrize(
    "bad", [[float("nan")], [float("inf")], [-0.5], [100.0]]
)
def test_td_lambda_invalid_event_times(bad):
    with pytest.raises(ValueError, match="event_times"):
        _td(bad, [0] * len(bad), [1.0] * len(bad), [None] * len(bad))


def test_td_lambda_length_mismatches():
    with pytest.raises(ValueError, match="rewards"):
        _td([10.0, 20.0], [0, 1], [1.0], [None, None])
    with pytest.raises(ValueError, match="states"):
        _td([10.0, 20.0], [0], [1.0, 1.0], [None, None])
    with pytest.raises(ValueError, match="next_states"):
        _td([10.0, 20.0], [0, 1], [1.0, 1.0], [None])


@pytest.mark.parametrize("bad_states", [[True], [0.5], [-1], [2], ["0"]])
def test_td_lambda_invalid_states(bad_states):
    with pytest.raises(ValueError, match="states"):
        _td([10.0], bad_states, [1.0], [None])


@pytest.mark.parametrize("bad_next", [[0.5], [-1], [2], ["0"]])
def test_td_lambda_invalid_next_states(bad_next):
    with pytest.raises(ValueError, match="next_states"):
        _td([10.0], [0], [1.0], bad_next)


@pytest.mark.parametrize("bad_reward", [[float("nan")], [float("inf")]])
def test_td_lambda_invalid_rewards(bad_reward):
    with pytest.raises(ValueError, match="rewards"):
        _td([10.0], [0], bad_reward, [None])


def test_td_lambda_integer_valued_float_states_accepted():
    result = _td([10.0], [0.0], [1.0], [1.0])
    assert result["states"] == [0]
    assert result["next_states"] == [1]


# ---------------------------------------------------------------------------
# Convergence on the 4-state forward chain (gamma = 0.9)
# ---------------------------------------------------------------------------
TRUE_CHAIN = [0.729, 0.81, 0.9, 1.0]


@pytest.mark.parametrize(
    "lamda, value_lr, episodes, tol",
    [
        (0.0, 0.1, 200, 2e-2),
        (0.5, 0.1, 200, 2e-2),
        (0.9, 0.05, 400, 2e-2),
        (1.0, 0.05, 600, 2e-2),
    ],
)
def test_td_lambda_chain_converges_to_discounted_returns(
    lamda, value_lr, episodes, tol
):
    result = _run_chain(episodes, lamda, value_lr=value_lr)
    assert result["value_table"] == pytest.approx(TRUE_CHAIN, abs=tol)


def test_td_lambda_gamma_one_chain_converges_to_ones():
    result = _run_chain(300, 0.5, gamma=1.0, value_lr=0.1)
    assert result["value_table"] == pytest.approx([1.0, 1.0, 1.0, 1.0], abs=5e-2)


def test_td_lambda_gamma_zero_chain_learns_terminal_only():
    result = _run_chain(100, 0.5, gamma=0.0, value_lr=0.1)
    assert result["value_table"] == pytest.approx([0.0, 0.0, 0.0, 1.0], abs=1e-3)


def test_td_lambda_lamda_one_learns_faster_early_than_zero():
    early_lam = _run_chain(1, 1.0, value_lr=0.1)
    early_td0 = _run_chain(1, 0.0, value_lr=0.1)
    # After one sweep, lamda=1 has already propagated credit to all states.
    assert early_lam["value_table"][0] > 0.0
    assert early_td0["value_table"][0] == 0.0
    assert early_lam["value_table"][1] > early_td0["value_table"][1]


def test_td_lambda_lamda_sweep_changes_first_sweep_values():
    values_by_lamda = {
        lamda: _run_chain(1, lamda, value_lr=0.1)["value_table"][0]
        for lamda in (0.0, 0.5, 0.9, 1.0)
    }
    assert values_by_lamda[0.0] == 0.0
    assert (
        values_by_lamda[0.0]
        < values_by_lamda[0.5]
        < values_by_lamda[0.9]
        < values_by_lamda[1.0]
    )


# ---------------------------------------------------------------------------
# Dopamine deltas driving the spiking STDP simulators
# ---------------------------------------------------------------------------


def _multi_event():
    return td_lambda_rpe(
        [50.0, 120.0], [0, 0], [0.02, 0.0], [None, None], 1, 150.0, 0.1,
        gamma=0.9, lamda=0.5, value_lr=0.5,
    )


def test_td_lambda_deltas_drive_current_based_dense_network():
    td = _multi_event()
    result = simulate_lif_network_stdp(**SMALL, dopamine_deltas=td["dopamine_deltas"])
    assert result["weight_updates"] > 0
    delta = _dense(result["weight_delta"])
    assert np.all(np.isfinite(delta))
    assert np.max(np.abs(delta)) > 0.0


def test_td_lambda_zero_deltas_leave_weights_unchanged():
    td = td_lambda_rpe(
        [50.0, 120.0], [0, 0], [0.0, 0.0], [None, None], 1, 150.0, 0.1,
        gamma=0.9, lamda=0.5, value_lr=0.5,
    )
    result = simulate_lif_network_stdp(**SMALL, dopamine_deltas=td["dopamine_deltas"])
    assert result["weight_updates"] == 0
    assert np.array_equal(
        _dense(result["initial_weights"]), _dense(result["weights"])
    )


def test_td_lambda_lambda_changes_network_after_third_event():
    # Event 1 (s=0, r=0.02): V0=0.01 for both critics.
    # Event 2 (s=1, r=0.02): delta=0.02 for both; lamda=1 also raises V0
    # through the trace to 0.019, lamda=0 leaves V0=0.01.
    # Event 3 (s=0, r=0): delta = -V0, so -0.01 vs -0.019 -> different deltas
    # and therefore different network weights for the same spiking network.
    lam0 = td_lambda_rpe(
        [50.0, 120.0, 200.0], [0, 1, 0], [0.02, 0.02, 0.0], [None, None, None],
        2, 300.0, 0.1, gamma=0.9, lamda=0.0, value_lr=0.5,
    )
    lam1 = td_lambda_rpe(
        [50.0, 120.0, 200.0], [0, 1, 0], [0.02, 0.02, 0.0], [None, None, None],
        2, 300.0, 0.1, gamma=0.9, lamda=1.0, value_lr=0.5,
    )
    assert lam0["deltas"] == pytest.approx([0.02, 0.02, -0.01])
    assert lam1["deltas"] == pytest.approx([0.02, 0.02, -0.019])
    config = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=300.0, dt=0.1, seed=0)
    run0 = simulate_lif_network_stdp(**config, dopamine_deltas=lam0["dopamine_deltas"])
    run1 = simulate_lif_network_stdp(**config, dopamine_deltas=lam1["dopamine_deltas"])
    assert run0["weight_updates"] > 0
    assert run1["weight_updates"] > 0
    assert not np.allclose(
        _dense(run0["weights"]), _dense(run1["weights"]), rtol=0.0, atol=1e-12
    )


def test_td_lambda_lamda_zero_matches_td0_in_network():
    kwargs = dict(gamma=0.9, value_lr=0.5)
    lam = td_lambda_rpe(
        [50.0, 120.0], [0, 0], [0.02, 0.0], [None, None], 1, 150.0, 0.1,
        lamda=0.0, **kwargs,
    )
    td0 = td0_rpe(
        [50.0, 120.0], [0, 0], [0.02, 0.0], [None, None], 1, 150.0, 0.1, **kwargs
    )
    run_lam = simulate_lif_network_stdp(**SMALL, dopamine_deltas=lam["dopamine_deltas"])
    run_td0 = simulate_lif_network_stdp(**SMALL, dopamine_deltas=td0["dopamine_deltas"])
    assert np.allclose(
        _dense(run_lam["weights"]), _dense(run_td0["weights"]), rtol=0.0, atol=1e-15
    )


def test_td_lambda_deltas_drive_conductance_dense_and_sparse_networks():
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


def test_td_lambda_deltas_drive_sparse_current_based_network():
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


def test_td_lambda_dopamine_deltas_pattern_slices_events():
    td = _multi_event()
    dd = td["dopamine_deltas"]
    assert dd.shape == (N_STEPS,)
    assert dd[500] == pytest.approx(0.02)
    # event 2 at 120.0 ms -> step 1200; delta = 0 - V(0) after event 1 = -0.01
    assert dd[1200] == pytest.approx(-0.01)
