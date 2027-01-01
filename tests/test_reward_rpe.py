"""Tests for the Rescorla-Wagner RPE critic and signed dopamine deltas in STDP."""

import re

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import _sample_network_weights
from spiking_lab.plasticity import (
    _prepare_reward,
    _simulate_stdp_dynamics,
    _validate_reward_params,
    simulate_lif_network_stdp,
    simulate_lif_network_stdp_sparse,
)
from spiking_lab.reward import rescorla_wagner_rpe

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)
TRIPLET = dict(a3_plus=0.0062, a3_minus=0.00023)
N_STEPS = 1500


def _dense(value):
    return value.toarray() if sparse.issparse(value) else value


def _deltas_from_rpe(times, amounts, **kwargs):
    return rescorla_wagner_rpe(
        times, amounts, SMALL["duration"], SMALL["dt"], **kwargs
    )


def _core_common(**overrides):
    common = dict(
        n_exc=SMALL["n_exc"],
        n_inh=SMALL["n_inh"],
        i_bg=1.2,
        duration=SMALL["duration"],
        dt=SMALL["dt"],
        tau_m=20.0,
        tau_syn=5.0,
        v_rest=-65.0,
        v_reset=-70.0,
        v_th=-55.0,
        r_m=10.0,
        t_ref=2,
        tau_plus=20.0,
        tau_minus=20.0,
        w_min=0.0,
        w_max=1.0,
        a_plus=0.01,
        a_minus=0.0105,
    )
    common.update(overrides)
    return common


def _base():
    return _sample_network_weights(
        SMALL["n_exc"],
        SMALL["n_inh"],
        SMALL["p_connect"],
        0.1,
        0.5,
        SMALL["seed"],
        sparse_weights=False,
    )


def _spikes_equal(left, right):
    if len(left) != len(right):
        return False
    return all(np.array_equal(a, b) for a, b in zip(left, right))


# ---------------------------------------------------------------------------
# Rescorla-Wagner critic
# ---------------------------------------------------------------------------


def test_rpe_single_event_positive_delta():
    result = rescorla_wagner_rpe(
        [25.0], [1.0], 100.0, 0.1, value_lr=0.5
    )
    assert result["event_times"] == [25.0]
    assert result["event_steps"] == [250]
    assert result["rewards"] == [1.0]
    assert result["deltas"] == [1.0]
    assert result["values_before"] == [0.0]
    assert result["values_after"] == [0.5]
    assert result["value_final"] == 0.5
    assert result["duration"] == 100.0
    assert result["dt"] == 0.1
    assert result["value_lr"] == 0.5
    assert result["value_initial"] == 0.0
    dd = result["dopamine_deltas"]
    assert dd.shape == (1000,)
    assert dd[250] == 1.0
    assert np.count_nonzero(dd) == 1


def test_rpe_second_event_decays_with_learning():
    result = _deltas_from_rpe(
        [10.0, 50.0, 90.0], [1.0, 1.0, 1.0], value_lr=0.5
    )
    assert result["deltas"] == pytest.approx([1.0, 0.5, 0.25])
    assert result["values_before"] == pytest.approx([0.0, 0.5, 0.75])
    assert result["values_after"] == pytest.approx([0.5, 0.75, 0.875])
    assert result["value_final"] == pytest.approx(0.875)
    dd = result["dopamine_deltas"]
    assert dd[100] == pytest.approx(1.0)
    assert dd[500] == pytest.approx(0.5)
    assert dd[900] == pytest.approx(0.25)
    assert np.count_nonzero(dd) == 3


def test_rpe_initial_value_and_zero_learning_rate():
    result = rescorla_wagner_rpe(
        [10.0, 20.0],
        [0.9, 0.4],
        100.0,
        0.1,
        value_lr=0.0,
        value_initial=0.4,
    )
    assert result["deltas"] == pytest.approx([0.5, 0.0])
    assert result["values_before"] == [0.4, 0.4]
    assert result["values_after"] == [0.4, 0.4]
    assert result["value_final"] == 0.4
    assert result["dopamine_deltas"][100] == pytest.approx(0.5)
    assert result["dopamine_deltas"][200] == 0.0


def test_rpe_extinction_omission_is_negative_delta():
    result = rescorla_wagner_rpe(
        [50.0, 100.0],
        [0.8, 0.0],
        150.0,
        0.1,
        value_lr=0.5,
    )
    assert result["deltas"] == pytest.approx([0.8, -0.4])
    assert result["values_before"] == pytest.approx([0.0, 0.4])
    assert result["values_after"] == pytest.approx([0.4, 0.2])
    assert result["value_final"] == pytest.approx(0.2)
    dd = result["dopamine_deltas"]
    assert dd[500] == pytest.approx(0.8)
    assert dd[1000] == pytest.approx(-0.4)


def test_rpe_unsorted_events_are_time_sorted():
    unsorted = _deltas_from_rpe(
        [90.0, 10.0, 50.0], [0.25, 1.0, 1.0], value_lr=0.5
    )
    sorted_result = _deltas_from_rpe(
        [10.0, 50.0, 90.0], [1.0, 1.0, 0.25], value_lr=0.5
    )
    assert unsorted["event_times"] == sorted_result["event_times"]
    assert unsorted["event_times"] == [10.0, 50.0, 90.0]
    assert unsorted["event_steps"] == [100, 500, 900]
    assert unsorted["deltas"] == sorted_result["deltas"]
    assert unsorted["deltas"] == pytest.approx([1.0, 0.5, -0.5])
    assert np.array_equal(
        unsorted["dopamine_deltas"], sorted_result["dopamine_deltas"]
    )


def test_rpe_same_step_events_accumulate():
    result = _deltas_from_rpe(
        [10.0, 10.02], [1.0, 1.0], value_lr=0.5
    )
    assert result["event_steps"] == [100, 100]
    assert result["deltas"] == pytest.approx([1.0, 0.5])
    assert result["values_after"] == pytest.approx([0.5, 0.75])
    assert result["dopamine_deltas"][100] == pytest.approx(1.5)
    assert np.count_nonzero(result["dopamine_deltas"]) == 1


def test_rpe_event_times_snap_to_nearest_step():
    up = rescorla_wagner_rpe([9.96], [1.0], 20.0, 0.1)
    down = rescorla_wagner_rpe([9.94], [1.0], 20.0, 0.1)
    boundary = rescorla_wagner_rpe([0.0], [1.0], 20.0, 0.1)
    clipped = rescorla_wagner_rpe([19.99], [1.0], 20.0, 0.1)
    assert up["event_steps"] == [100]
    assert down["event_steps"] == [99]
    assert boundary["event_steps"] == [0]
    assert clipped["event_steps"] == [199]
    assert up["dopamine_deltas"][100] == 1.0
    assert down["dopamine_deltas"][99] == 1.0


def test_rpe_empty_events():
    result = rescorla_wagner_rpe(
        [], [], 150.0, 0.1, value_lr=0.5, value_initial=0.3
    )
    assert result["event_times"] == []
    assert result["event_steps"] == []
    assert result["deltas"] == []
    assert result["values_before"] == []
    assert result["values_after"] == []
    assert result["value_final"] == 0.3
    assert result["dopamine_deltas"].shape == (N_STEPS,)
    assert not np.any(result["dopamine_deltas"])


@pytest.mark.parametrize(
    "times, message",
    [
        ([150.0], "reward_times must lie in [0, duration)"),
        ([-0.1], "reward_times must lie in [0, duration)"),
        ([np.nan], "reward_times must be finite"),
        ([np.inf], "reward_times must be finite"),
        (["abc"], "reward_times must be a sequence of finite numbers"),
        (5.0, "reward_times must be a sequence of finite numbers"),
        ([[10.0, 20.0]], "reward_times must be a one-dimensional sequence"),
    ],
)
def test_rpe_rejects_bad_reward_times(times, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        rescorla_wagner_rpe(times, [1.0], 150.0, 0.1)


@pytest.mark.parametrize(
    "times, amounts, message",
    [
        ([10.0, 20.0], [1.0], "reward_amounts must have the same length as reward_times"),
        ([10.0], [np.nan], "reward_amounts must be finite"),
        ([10.0], [np.inf], "reward_amounts must be finite"),
        ([10.0], ["abc"], "reward_amounts must be a sequence of finite numbers"),
        ([10.0], 5.0, "reward_amounts must be a sequence of finite numbers"),
        ([10.0], [[1.0, 2.0]], "reward_amounts must be a one-dimensional sequence"),
    ],
)
def test_rpe_rejects_bad_reward_amounts(times, amounts, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        rescorla_wagner_rpe(times, amounts, 150.0, 0.1)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(duration=0.0), "duration must be finite and positive"),
        (dict(duration=-1.0), "duration must be finite and positive"),
        (dict(duration=np.inf), "duration must be finite and positive"),
        (dict(dt=0.0), "dt must be finite and positive"),
        (dict(dt=np.nan), "dt must be finite and positive"),
        (dict(duration=0.05, dt=0.1), "duration / dt must cover at least one step"),
        (dict(value_lr=-0.1), "value_lr must be finite and lie in [0, 1]"),
        (dict(value_lr=1.5), "value_lr must be finite and lie in [0, 1]"),
        (dict(value_lr=np.nan), "value_lr must be finite and lie in [0, 1]"),
        (dict(value_initial=np.nan), "value_initial must be finite"),
        (dict(value_initial=np.inf), "value_initial must be finite"),
    ],
)
def test_rpe_rejects_bad_parameters(kwargs, message):
    params = dict(duration=150.0, dt=0.1)
    params.update(kwargs)
    with pytest.raises(ValueError, match=re.escape(message)):
        rescorla_wagner_rpe([10.0], [1.0], **params)


# ---------------------------------------------------------------------------
# Signed dopamine deltas inside the current-based STDP simulator
# ---------------------------------------------------------------------------


def test_prepare_reward_matches_validate_reward_params_times_mode():
    times = [50.0, 120.06]
    counts, amount, baseline, tau, elig = _validate_reward_params(
        times, 0.02, 0.005, 100.0, 50.0, 150.0, 0.1
    )
    prepared = _prepare_reward(
        times, 0.02, 0.005, 100.0, 50.0, 150.0, 0.1
    )
    assert prepared is not None
    step_amounts, scale, baseline2, tau2, elig2 = prepared
    assert np.array_equal(step_amounts, counts.astype(float) * amount)
    assert scale == 1.0
    assert baseline2 == baseline
    assert tau2 == tau
    assert elig2 == elig
    assert _prepare_reward(None, 0.01, 0.0, 200.0, 1000.0, 150.0, 0.1) is None


def test_prepare_reward_deltas_mode_returns_signed_steps():
    deltas = np.zeros(N_STEPS)
    deltas[500] = 0.3
    deltas[1000] = -0.2
    prepared = _prepare_reward(
        None, 0.01, 0.0, 200.0, 1000.0, 150.0, 0.1,
        dopamine_deltas=deltas,
    )
    assert prepared is not None
    step_amounts, scale, baseline, tau, elig = prepared
    assert np.array_equal(step_amounts, deltas)
    assert scale == 1.0
    assert baseline == 0.0
    assert tau == 200.0
    assert elig == 1000.0


def test_zero_dopamine_deltas_match_empty_dopamine_times():
    disabled = simulate_lif_network_stdp(**SMALL, dopamine_times=[])
    zeros = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=np.zeros(N_STEPS)
    )
    direct = simulate_lif_network_stdp(**SMALL)
    assert disabled["weight_updates"] == 0
    assert zeros["weight_updates"] == 0
    assert np.allclose(_dense(zeros["weight_delta"]), 0.0)
    assert np.array_equal(
        _dense(zeros["weights"]), _dense(zeros["initial_weights"])
    )
    assert np.array_equal(
        _dense(disabled["weight_delta"]), _dense(zeros["weight_delta"])
    )
    # Sanity: unmodulated STDP on the same network does change weights.
    assert direct["weight_updates"] > 0


def test_single_positive_rpe_delta_matches_explicit_release():
    rpe = _deltas_from_rpe([50.0], [0.02])
    assert rpe["deltas"] == pytest.approx([0.02])
    assert rpe["dopamine_deltas"][500] == pytest.approx(0.02)
    by_times = simulate_lif_network_stdp(
        **SMALL, dopamine_times=[50.0], dopamine_amount=0.02
    )
    by_deltas = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=rpe["dopamine_deltas"]
    )
    assert by_times["weight_updates"] > 0
    assert np.allclose(
        _dense(by_times["weight_delta"]),
        _dense(by_deltas["weight_delta"]),
    )
    assert np.allclose(
        _dense(by_times["weights"]), _dense(by_deltas["weights"])
    )
    assert _spikes_equal(by_times["spike_times"], by_deltas["spike_times"])


def test_negative_rpe_mirrors_positive_rpe_weight_delta():
    # Reward at the last simulation step: weights change once, with no later
    # spike feedback, so positive and negative jumps mirror each other exactly.
    positive = simulate_lif_network_stdp(
        **SMALL, dopamine_times=[149.9], dopamine_amount=0.002
    )
    negative = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=_deltas_from_rpe([149.9], [-0.002])["dopamine_deltas"]
    )
    delta_pos = _dense(positive["weight_delta"])
    delta_neg = _dense(negative["weight_delta"])
    assert positive["weight_updates"] > 0
    assert negative["weight_updates"] > 0
    assert np.allclose(delta_pos + delta_neg, 0.0)
    assert np.any(delta_pos != 0.0)


def test_extinction_rpe_drives_signed_release_pattern():
    rpe = _deltas_from_rpe(
        [50.0, 100.0], [0.8, 0.0], value_lr=0.5
    )
    result = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=rpe["dopamine_deltas"]
    )
    assert result["weight_updates"] > 0
    assert np.all(np.isfinite(_dense(result["weights"])))


def test_dopamine_deltas_core_dense_and_csr_match_pair():
    rpe = _deltas_from_rpe([50.0, 120.0], [0.02, 0.0], value_lr=0.5)
    assert rpe["deltas"] == pytest.approx([0.02, -0.01])
    base = _base()
    common = _core_common(dopamine_deltas=rpe["dopamine_deltas"])
    dense = _simulate_stdp_dynamics(base.copy(), **common)
    crs = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **common)
    assert dense["weight_updates"] == crs["weight_updates"] > 0
    assert np.array_equal(dense["spike_neurons"], crs["spike_neurons"])
    assert _spikes_equal(dense["spike_times"], crs["spike_times"])
    assert np.array_equal(dense["counts"], crs["counts"])
    for key in ("rates", "v_final", "initial_weights", "weight_delta", "weights"):
        dense_value = dense[key]
        crs_value = crs[key].toarray() if sparse.issparse(crs[key]) else crs[key]
        np.testing.assert_allclose(
            dense_value, crs_value, rtol=1e-12, atol=1e-12
        )


def test_dopamine_deltas_core_csr_preserves_structure():
    rpe = _deltas_from_rpe([50.0, 120.0], [0.02, 0.0], value_lr=0.5)
    base = _base()
    common = _core_common(dopamine_deltas=rpe["dopamine_deltas"])
    crs = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **common)
    initial = crs["initial_weights"]
    final = crs["weights"]
    assert sparse.isspmatrix_csr(final)
    assert final.nnz == initial.nnz
    assert np.array_equal(initial.indptr, final.indptr)
    assert np.array_equal(initial.indices, final.indices)


def test_dopamine_deltas_with_triplet_core_dense_and_csr_match():
    rpe = _deltas_from_rpe([50.0, 120.0], [0.02, 0.0], value_lr=0.5)
    base = _base()
    common = _core_common(dopamine_deltas=rpe["dopamine_deltas"], **TRIPLET)
    dense = _simulate_stdp_dynamics(base.copy(), **common)
    crs = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **common)
    assert dense["weight_updates"] == crs["weight_updates"] > 0
    assert _spikes_equal(dense["spike_times"], crs["spike_times"])
    for key in ("rates", "v_final", "initial_weights", "weight_delta", "weights"):
        dense_value = dense[key]
        crs_value = crs[key].toarray() if sparse.issparse(crs[key]) else crs[key]
        np.testing.assert_allclose(
            dense_value, crs_value, rtol=1e-12, atol=1e-12
        )
    initial = crs["initial_weights"]
    final = crs["weights"]
    assert sparse.isspmatrix_csr(final)
    assert final.nnz == initial.nnz
    assert np.array_equal(initial.indptr, final.indptr)


def test_dopamine_deltas_accept_list_and_tuple():
    deltas = np.zeros(N_STEPS)
    deltas[500] = 0.02
    as_array = simulate_lif_network_stdp(**SMALL, dopamine_deltas=deltas)
    as_list = simulate_lif_network_stdp(**SMALL, dopamine_deltas=deltas.tolist())
    as_tuple = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=tuple(deltas.tolist())
    )
    assert np.allclose(_dense(as_array["weight_delta"]), _dense(as_list["weight_delta"]))
    assert np.allclose(_dense(as_array["weight_delta"]), _dense(as_tuple["weight_delta"]))


@pytest.mark.parametrize(
    "wrapper",
    [simulate_lif_network_stdp, simulate_lif_network_stdp_sparse],
)
def test_dopamine_deltas_validation_bad_length_and_values(wrapper):
    with pytest.raises(ValueError, match="must have length 1500"):
        wrapper(**SMALL, dopamine_deltas=[0.0] * 10)
    with pytest.raises(ValueError, match="dopamine_deltas must be finite"):
        wrapper(**SMALL, dopamine_deltas=[np.nan] * N_STEPS)
    with pytest.raises(ValueError, match="dopamine_deltas must be finite"):
        wrapper(**SMALL, dopamine_deltas=[0.0] * (N_STEPS - 1) + [np.inf])
    with pytest.raises(ValueError, match="dopamine_deltas must be a sequence"):
        wrapper(**SMALL, dopamine_deltas=0.5)
    with pytest.raises(ValueError, match="one-dimensional"):
        wrapper(**SMALL, dopamine_deltas=np.zeros((2, N_STEPS // 2)))


@pytest.mark.parametrize(
    "wrapper",
    [simulate_lif_network_stdp, simulate_lif_network_stdp_sparse],
)
def test_dopamine_deltas_mutually_exclusive_with_times(wrapper):
    with pytest.raises(ValueError, match="must not both be given"):
        wrapper(
            **SMALL,
            dopamine_times=[50.0],
            dopamine_deltas=np.zeros(N_STEPS),
        )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(dopamine_baseline=-0.1), "dopamine_baseline must be finite and non-negative"),
        (dict(dopamine_baseline=np.nan), "dopamine_baseline must be finite and non-negative"),
        (dict(dopamine_tau=0.0), "dopamine_tau must be finite and positive"),
        (dict(eligibility_tau=-1.0), "eligibility_tau must be finite and positive"),
    ],
)
def test_dopamine_deltas_validation_reward_scalars(kwargs, message):
    with pytest.raises(ValueError, match=message):
        simulate_lif_network_stdp(
            **SMALL, dopamine_deltas=np.zeros(N_STEPS), **kwargs
        )
