"""Tests for signed dopamine deltas (RPE) in conductance-based STDP networks."""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import _sample_network_weights
from spiking_lab.plasticity import (
    _simulate_conductance_stdp_dynamics,
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_conductance_stdp_sparse,
)
from spiking_lab.reward import rescorla_wagner_rpe

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)
TRIPLET = dict(a3_plus=0.00062, a3_minus=0.000023)
N_STEPS = 1500
COND_W_MAX = 0.1
WRAPPERS = (
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_conductance_stdp_sparse,
)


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
        tau_exc=5.0,
        tau_inh=10.0,
        v_rest=-65.0,
        v_reset=-70.0,
        v_th=-55.0,
        r_m=10.0,
        t_ref=2,
        e_exc=0.0,
        e_inh=-80.0,
        tau_plus=20.0,
        tau_minus=20.0,
        w_min=0.0,
        w_max=COND_W_MAX,
        a_plus=0.001,
        a_minus=0.00105,
    )
    common.update(overrides)
    return common


def _sample():
    return _sample_network_weights(
        SMALL["n_exc"],
        SMALL["n_inh"],
        SMALL["p_connect"],
        0.01,
        0.05,
        SMALL["seed"],
        sparse_weights=False,
    )


def _spikes_equal(left, right):
    if len(left) != len(right):
        return False
    return all(np.array_equal(a, b) for a, b in zip(left, right))


# ---------------------------------------------------------------------------
# Wrapper-level signed dopamine deltas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_conductance_zero_dopamine_deltas_match_empty_times(wrapper):
    disabled = wrapper(**SMALL, dopamine_times=[])
    zeros = wrapper(**SMALL, dopamine_deltas=np.zeros(N_STEPS))
    assert disabled["weight_updates"] == 0
    assert zeros["weight_updates"] == 0
    assert np.allclose(_dense(zeros["weight_delta"]), 0.0)
    assert np.array_equal(
        _dense(zeros["weights"]), _dense(zeros["initial_weights"])
    )
    assert np.array_equal(
        _dense(disabled["weight_delta"]), _dense(zeros["weight_delta"])
    )


def test_conductance_unmodulated_stdp_still_updates_weights():
    direct = simulate_lif_network_conductance_stdp(**SMALL)
    assert direct["weight_updates"] > 0


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_conductance_single_positive_rpe_delta_matches_explicit_release(wrapper):
    rpe = _deltas_from_rpe([50.0], [0.02])
    assert rpe["deltas"] == pytest.approx([0.02])
    assert rpe["dopamine_deltas"][500] == pytest.approx(0.02)
    by_times = wrapper(**SMALL, dopamine_times=[50.0], dopamine_amount=0.02)
    by_deltas = wrapper(**SMALL, dopamine_deltas=rpe["dopamine_deltas"])
    assert by_times["weight_updates"] > 0
    assert np.allclose(
        _dense(by_times["weight_delta"]), _dense(by_deltas["weight_delta"])
    )
    assert np.allclose(_dense(by_times["weights"]), _dense(by_deltas["weights"]))
    assert _spikes_equal(by_times["spike_times"], by_deltas["spike_times"])


def test_conductance_negative_rpe_mirrors_positive_rpe_weight_delta():
    # Reward at the last simulation step: weights change once, with no later
    # spike feedback, so positive and negative jumps mirror each other exactly.
    positive = simulate_lif_network_conductance_stdp(
        **SMALL, dopamine_times=[149.9], dopamine_amount=0.002
    )
    negative = simulate_lif_network_conductance_stdp(
        **SMALL,
        dopamine_deltas=_deltas_from_rpe([149.9], [-0.002])["dopamine_deltas"],
    )
    delta_pos = _dense(positive["weight_delta"])
    delta_neg = _dense(negative["weight_delta"])
    assert positive["weight_updates"] > 0
    assert negative["weight_updates"] > 0
    assert np.allclose(delta_pos + delta_neg, 0.0)
    assert np.any(delta_pos != 0.0)


def test_conductance_extinction_rpe_drives_signed_release_pattern():
    rpe = _deltas_from_rpe([50.0, 100.0], [0.8, 0.0], value_lr=0.5)
    assert rpe["deltas"] == pytest.approx([0.8, -0.4])
    for wrapper in WRAPPERS:
        result = wrapper(**SMALL, dopamine_deltas=rpe["dopamine_deltas"])
        assert result["weight_updates"] > 0
        assert np.all(np.isfinite(_dense(result["weights"])))


def test_conductance_dopamine_deltas_accept_list_and_tuple():
    deltas = np.zeros(N_STEPS)
    deltas[500] = 0.02
    as_array = simulate_lif_network_conductance_stdp(
        **SMALL, dopamine_deltas=deltas
    )
    as_list = simulate_lif_network_conductance_stdp(
        **SMALL, dopamine_deltas=deltas.tolist()
    )
    as_tuple = simulate_lif_network_conductance_stdp(
        **SMALL, dopamine_deltas=tuple(deltas.tolist())
    )
    for other in (as_list, as_tuple):
        assert np.allclose(
            _dense(as_array["weight_delta"]), _dense(other["weight_delta"])
        )


def test_conductance_dopamine_deltas_core_times_and_deltas_equivalent():
    base = _sample()
    deltas = np.zeros(N_STEPS)
    deltas[500] = 0.02
    by_times = _simulate_conductance_stdp_dynamics(
        base.copy(), **_core_common(dopamine_times=[50.0], dopamine_amount=0.02)
    )
    by_deltas = _simulate_conductance_stdp_dynamics(
        base.copy(), **_core_common(dopamine_deltas=deltas)
    )
    assert by_times["weight_updates"] == by_deltas["weight_updates"] > 0
    for key in ("rates", "v_final", "initial_weights", "weight_delta", "weights"):
        np.testing.assert_allclose(
            by_times[key], by_deltas[key], rtol=1e-12, atol=1e-12
        )
    assert _spikes_equal(by_times["spike_times"], by_deltas["spike_times"])


def test_conductance_dopamine_deltas_sparse_wrapper_preserves_csr_structure():
    rpe = _deltas_from_rpe([50.0], [0.02])
    result = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, dopamine_deltas=rpe["dopamine_deltas"]
    )
    initial = result["initial_weights"]
    final = result["weights"]
    assert result["weight_updates"] > 0
    assert sparse.isspmatrix_csr(final)
    assert final.nnz == initial.nnz
    assert np.array_equal(initial.indptr, final.indptr)
    assert np.array_equal(initial.indices, final.indices)
    assert sparse.isspmatrix_csr(result["weight_delta"])
    assert result["weight_delta"].nnz > 0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            dict(dopamine_baseline=-0.1),
            "dopamine_baseline must be finite and non-negative",
        ),
        (
            dict(dopamine_baseline=np.nan),
            "dopamine_baseline must be finite and non-negative",
        ),
        (dict(dopamine_tau=0.0), "dopamine_tau must be finite and positive"),
        (dict(eligibility_tau=-1.0), "eligibility_tau must be finite and positive"),
    ],
)
def test_conductance_dopamine_deltas_validation_reward_scalars(kwargs, message):
    with pytest.raises(ValueError, match=message):
        simulate_lif_network_conductance_stdp(
            **SMALL, dopamine_deltas=np.zeros(N_STEPS), **kwargs
        )


def test_conductance_dopamine_deltas_with_homeostasis_dense_and_sparse():
    rpe = _deltas_from_rpe([50.0, 100.0], [0.8, 0.0], value_lr=0.5)
    for fn in WRAPPERS:
        result = fn(
            **SMALL,
            dopamine_deltas=rpe["dopamine_deltas"],
            homeostasis_interval=50.0,
            homeostasis_target_mean=0.02,
        )
        events = result["homeostasis_events"]
        assert [event["time_ms"] for event in events] == [50.0, 100.0, 150.0]
        assert result["weight_updates"] > 0
        weights = result["weights"]
        initial = result["initial_weights"]
        if sparse.issparse(weights):
            assert sparse.isspmatrix_csr(weights)
            assert np.array_equal(weights.indptr, initial.indptr)
            assert np.array_equal(weights.indices, initial.indices)
            assert weights.nnz == initial.nnz
            weights_dense = weights.toarray()
        else:
            weights_dense = weights
        assert np.all(np.isfinite(weights_dense))
        e_rows = weights_dense[: SMALL["n_exc"], :]
        assert np.all(e_rows >= 0.0)
        assert np.all(e_rows <= COND_W_MAX)


def test_conductance_dopamine_deltas_zero_connections_produce_no_updates():
    dense = simulate_lif_network_conductance_stdp(
        n_exc=10,
        n_inh=5,
        p_connect=0.0,
        g_exc=0.01,
        g_inh=0.05,
        duration=100.0,
        dt=0.1,
        seed=0,
        dopamine_deltas=np.zeros(1000),
    )
    assert dense["weight_updates"] == 0
    assert np.all(dense["weights"] == 0.0)
    crs = simulate_lif_network_conductance_stdp_sparse(
        n_exc=10,
        n_inh=5,
        p_connect=0.0,
        g_exc=0.01,
        g_inh=0.05,
        duration=100.0,
        dt=0.1,
        seed=0,
        dopamine_deltas=np.zeros(1000),
    )
    assert crs["weight_updates"] == 0
    assert crs["weights"].nnz == 0


# ---------------------------------------------------------------------------
# Core-level dense / CSR parity with signed dopamine deltas
# ---------------------------------------------------------------------------


def test_conductance_dopamine_deltas_core_dense_and_csr_match_pair():
    rpe = _deltas_from_rpe([50.0, 120.0], [0.02, 0.0], value_lr=0.5)
    assert rpe["deltas"] == pytest.approx([0.02, -0.01])
    base = _sample()
    common = _core_common(dopamine_deltas=rpe["dopamine_deltas"])
    dense = _simulate_conductance_stdp_dynamics(base.copy(), **common)
    crs = _simulate_conductance_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **common
    )
    assert dense["weight_updates"] == crs["weight_updates"] > 0
    assert _spikes_equal(dense["spike_neurons"], crs["spike_neurons"])
    assert _spikes_equal(dense["spike_times"], crs["spike_times"])
    assert np.array_equal(dense["counts"], crs["counts"])
    for key in ("rates", "v_final", "initial_weights", "weight_delta", "weights"):
        dense_value = dense[key]
        crs_value = crs[key].toarray() if sparse.issparse(crs[key]) else crs[key]
        np.testing.assert_allclose(
            dense_value, crs_value, rtol=1e-12, atol=1e-12
        )


def test_conductance_dopamine_deltas_core_csr_preserves_structure():
    rpe = _deltas_from_rpe([50.0, 120.0], [0.02, 0.0], value_lr=0.5)
    base = _sample()
    common = _core_common(dopamine_deltas=rpe["dopamine_deltas"])
    crs = _simulate_conductance_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **common
    )
    initial = crs["initial_weights"]
    final = crs["weights"]
    assert sparse.isspmatrix_csr(final)
    assert final.nnz == initial.nnz
    assert np.array_equal(initial.indptr, final.indptr)
    assert np.array_equal(initial.indices, final.indices)


def test_conductance_dopamine_deltas_with_triplet_core_dense_and_csr_match():
    rpe = _deltas_from_rpe([50.0, 120.0], [0.02, 0.0], value_lr=0.5)
    base = _sample()
    common = _core_common(dopamine_deltas=rpe["dopamine_deltas"], **TRIPLET)
    dense = _simulate_conductance_stdp_dynamics(base.copy(), **common)
    crs = _simulate_conductance_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **common
    )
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


# ---------------------------------------------------------------------------
# Validation on the conductance wrappers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_conductance_dopamine_deltas_validation_bad_length_and_values(wrapper):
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


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_conductance_dopamine_deltas_mutually_exclusive_with_times(wrapper):
    with pytest.raises(ValueError, match="must not both be given"):
        wrapper(
            **SMALL,
            dopamine_times=[50.0],
            dopamine_deltas=np.zeros(N_STEPS),
        )
