"""Tests for optional dopamine-modulated STDP in conductance-based networks."""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import (
    _sample_network_weights,
    simulate_lif_network_conductance,
)
from spiking_lab.plasticity import (
    _simulate_conductance_stdp_dynamics,
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_conductance_stdp_sparse,
)

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)
TRIPLET = dict(a3_plus=0.00062, a3_minus=0.000023)
REWARD = dict(dopamine_times=[50.0], dopamine_amount=0.02)
COND_W_MAX = 0.1
EXPECTED_KEYS = {
    "spike_times",
    "spike_neurons",
    "rates",
    "counts",
    "weights",
    "v_final",
    "initial_weights",
    "weight_delta",
    "weight_updates",
    "homeostasis_events",
}
WRAPPERS = (
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_conductance_stdp_sparse,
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


def _dense_arrays(result):
    def dense(value):
        return value.toarray() if sparse.issparse(value) else value

    return (
        dense(result["weights"]),
        dense(result["initial_weights"]),
        dense(result["weight_delta"]),
    )


def _positive_mask(initial):
    return initial[: SMALL["n_exc"], :] > 0.0


def test_public_conductance_wrappers_reject_invalid_reward_params():
    for fn in WRAPPERS:
        with pytest.raises(ValueError, match="dopamine_times"):
            fn(**SMALL, dopamine_times=[-1.0])
        with pytest.raises(ValueError, match="dopamine_times"):
            fn(**SMALL, dopamine_times=[150.0])
        with pytest.raises(ValueError, match="dopamine_amount"):
            fn(**SMALL, dopamine_times=[50.0], dopamine_amount=0.0)
        with pytest.raises(ValueError, match="dopamine_baseline"):
            fn(**SMALL, dopamine_times=[50.0], dopamine_baseline=-0.5)
        with pytest.raises(ValueError, match="dopamine_tau"):
            fn(**SMALL, dopamine_times=[50.0], dopamine_tau=0.0)
        with pytest.raises(ValueError, match="eligibility_tau"):
            fn(**SMALL, dopamine_times=[50.0], eligibility_tau=0.0)


def test_reward_disabled_matches_default_dense():
    default = simulate_lif_network_conductance_stdp(**SMALL)
    explicit = simulate_lif_network_conductance_stdp(
        **SMALL,
        dopamine_times=None,
        dopamine_amount=0.37,
        dopamine_baseline=0.2,
        dopamine_tau=55.0,
        eligibility_tau=33.0,
    )
    assert default["weight_updates"] == explicit["weight_updates"] > 0
    assert np.array_equal(default["weights"], explicit["weights"])
    assert np.array_equal(default["weight_delta"], explicit["weight_delta"])
    assert np.array_equal(default["spike_times"], explicit["spike_times"])
    assert set(default) == EXPECTED_KEYS

    default_triplet = simulate_lif_network_conductance_stdp(**SMALL, **TRIPLET)
    explicit_triplet = simulate_lif_network_conductance_stdp(
        **SMALL,
        **TRIPLET,
        dopamine_times=None,
        dopamine_amount=0.37,
        dopamine_baseline=0.2,
        dopamine_tau=55.0,
        eligibility_tau=33.0,
    )
    assert np.array_equal(default_triplet["weights"], explicit_triplet["weights"])
    assert np.array_equal(
        default_triplet["spike_times"], explicit_triplet["spike_times"]
    )


def test_reward_disabled_matches_default_sparse():
    default = simulate_lif_network_conductance_stdp_sparse(**SMALL)
    explicit = simulate_lif_network_conductance_stdp_sparse(
        **SMALL,
        dopamine_times=None,
        dopamine_amount=0.37,
        dopamine_baseline=0.2,
        dopamine_tau=55.0,
        eligibility_tau=33.0,
    )
    assert sparse.isspmatrix_csr(default["weights"])
    assert sparse.isspmatrix_csr(explicit["weights"])
    assert default["weight_updates"] == explicit["weight_updates"] > 0
    assert np.array_equal(default["weights"].toarray(), explicit["weights"].toarray())
    assert np.array_equal(
        default["weight_delta"].toarray(), explicit["weight_delta"].toarray()
    )
    assert np.array_equal(default["spike_times"], explicit["spike_times"])
    assert set(default) == EXPECTED_KEYS

    default_triplet = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, **TRIPLET
    )
    explicit_triplet = simulate_lif_network_conductance_stdp_sparse(
        **SMALL,
        **TRIPLET,
        dopamine_times=None,
        dopamine_amount=0.37,
        dopamine_baseline=0.2,
        dopamine_tau=55.0,
        eligibility_tau=33.0,
    )
    assert np.array_equal(
        default_triplet["weights"].toarray(), explicit_triplet["weights"].toarray()
    )
    assert np.array_equal(
        default_triplet["spike_times"], explicit_triplet["spike_times"]
    )


def test_reward_empty_times_blocks_direct_pair_stdp_dense():
    gated = simulate_lif_network_conductance_stdp(**SMALL, dopamine_times=[])
    static = simulate_lif_network_conductance_stdp(
        **SMALL, a_plus=0.0, a_minus=0.0
    )
    baseline = simulate_lif_network_conductance(
        n_exc=SMALL["n_exc"],
        n_inh=SMALL["n_inh"],
        p_connect=SMALL["p_connect"],
        duration=SMALL["duration"],
        dt=SMALL["dt"],
        seed=SMALL["seed"],
    )
    weights, initial, delta = _dense_arrays(gated)
    assert gated["weight_updates"] == 0
    assert np.all(delta == 0.0)
    assert np.array_equal(weights, initial)
    assert np.array_equal(gated["spike_times"], static["spike_times"])
    assert np.allclose(weights, static["weights"])
    assert np.array_equal(gated["spike_times"], baseline["spike_times"])


def test_reward_empty_times_blocks_direct_pair_stdp_sparse():
    gated = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, dopamine_times=[]
    )
    static = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, a_plus=0.0, a_minus=0.0
    )
    assert sparse.isspmatrix_csr(gated["weights"])
    assert sparse.isspmatrix_csr(gated["weight_delta"])
    assert gated["weight_updates"] == 0
    assert gated["weight_delta"].nnz == 0
    assert np.array_equal(
        gated["weights"].toarray(), gated["initial_weights"].toarray()
    )
    assert np.array_equal(gated["weights"].indptr, gated["initial_weights"].indptr)
    assert np.array_equal(gated["spike_times"], static["spike_times"])


def test_reward_release_changes_only_existing_plastic_edges_dense():
    result = simulate_lif_network_conductance_stdp(**SMALL, **REWARD)
    weights, initial, delta = _dense_arrays(result)
    assert result["weight_updates"] > 0
    assert np.abs(delta).max() > 0.0
    assert np.all(np.isfinite(weights))
    assert np.all(weights[: SMALL["n_exc"], :] >= 0.0)
    assert np.all(weights[: SMALL["n_exc"], :] <= COND_W_MAX)
    assert np.array_equal(
        weights[SMALL["n_exc"] :, :], initial[SMALL["n_exc"] :, :]
    )
    assert np.all(delta[SMALL["n_exc"] :, :] == 0.0)
    zero_mask = initial[: SMALL["n_exc"], :] == 0.0
    assert np.all(delta[: SMALL["n_exc"], :][zero_mask] == 0.0)
    assert np.all(weights[: SMALL["n_exc"], :][zero_mask] == 0.0)
    positive_mask = _positive_mask(initial)
    assert np.abs(delta[: SMALL["n_exc"], :][positive_mask]).sum() > 0.0
    assert np.allclose(delta, weights - initial)


def test_reward_release_changes_weights_sparse_preserves_csr_structure():
    result = simulate_lif_network_conductance_stdp_sparse(**SMALL, **REWARD)
    weights = result["weights"]
    initial = result["initial_weights"]
    delta = result["weight_delta"]
    assert sparse.isspmatrix_csr(result["weights"])
    assert sparse.isspmatrix_csr(initial)
    assert sparse.isspmatrix_csr(delta)
    assert result["weight_updates"] > 0
    assert np.array_equal(weights.indptr, initial.indptr)
    assert np.array_equal(weights.indices, initial.indices)
    assert weights.nnz == initial.nnz
    final_dense = weights.toarray()
    initial_dense = initial.toarray()
    delta_dense = delta.toarray()
    assert np.all(np.isfinite(final_dense))
    assert np.array_equal(
        final_dense[SMALL["n_exc"] :, :], initial_dense[SMALL["n_exc"] :, :]
    )
    zero_mask = initial_dense[: SMALL["n_exc"], :] == 0.0
    assert np.all(final_dense[: SMALL["n_exc"], :][zero_mask] == 0.0)
    assert np.all(delta_dense[: SMALL["n_exc"], :][zero_mask] == 0.0)
    assert np.abs(delta_dense).max() > 0.0
    assert np.all(final_dense[: SMALL["n_exc"], :] >= 0.0)
    assert np.all(final_dense[: SMALL["n_exc"], :] <= COND_W_MAX)


def test_positive_baseline_without_release_changes_weights_dense():
    result = simulate_lif_network_conductance_stdp(
        **SMALL, dopamine_times=[], dopamine_baseline=0.005
    )
    weights, initial, delta = _dense_arrays(result)
    assert result["weight_updates"] > 0
    assert int(result["counts"].sum()) > 0
    mask = _positive_mask(initial)
    assert np.any(delta[: SMALL["n_exc"], :][mask] != 0.0)
    assert np.all(delta[: SMALL["n_exc"], :][~mask] == 0.0)
    assert np.all(np.isfinite(weights))
    assert np.all(weights[: SMALL["n_exc"], :] >= 0.0)
    assert np.all(weights[: SMALL["n_exc"], :] <= COND_W_MAX)
    assert np.array_equal(
        weights[SMALL["n_exc"] :, :], initial[SMALL["n_exc"] :, :]
    )


def test_positive_baseline_without_release_changes_weights_sparse():
    result = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, dopamine_times=[], dopamine_baseline=0.005
    )
    initial = result["initial_weights"].toarray()
    delta = result["weight_delta"].toarray()
    assert result["weight_updates"] > 0
    assert int(result["counts"].sum()) > 0
    mask = _positive_mask(initial)
    assert np.any(delta[: SMALL["n_exc"], :][mask] != 0.0)
    assert np.all(delta[: SMALL["n_exc"], :][~mask] == 0.0)
    assert np.array_equal(
        result["weights"].indptr, result["initial_weights"].indptr
    )
    assert result["weights"].nnz == result["initial_weights"].nnz


def test_reward_baseline_offsets_release_effect_monotonically():
    means = []
    initial = None
    for baseline in (0.0, 0.005, 0.01, 0.02):
        result = simulate_lif_network_conductance_stdp(
            **SMALL,
            dopamine_times=[50.0],
            dopamine_amount=0.02,
            dopamine_baseline=baseline,
        )
        if initial is None:
            initial = result["initial_weights"]
        delta = result["weight_delta"]
        mask = _positive_mask(initial)
        means.append(float(delta[: SMALL["n_exc"], :][mask].mean()))
        assert result["weight_updates"] > 0
    assert means[0] > means[1] > means[2] > means[3]
    assert means[0] > 0.0
    assert means[-1] < 0.0


def test_reward_low_amplitude_weight_change_scales_with_amount():
    smaller = simulate_lif_network_conductance_stdp(
        **SMALL, dopamine_times=[50.0], dopamine_amount=0.0005
    )
    larger = simulate_lif_network_conductance_stdp(
        **SMALL, dopamine_times=[50.0], dopamine_amount=0.001
    )
    assert np.array_equal(smaller["spike_times"], larger["spike_times"])
    assert smaller["weight_updates"] == larger["weight_updates"] > 0
    np.testing.assert_allclose(
        larger["weight_delta"],
        2.0 * smaller["weight_delta"],
        rtol=1e-9,
        atol=1e-15,
    )


def test_reward_release_at_start_and_near_end_is_applied():
    for release in (0.0, 149.9):
        result = simulate_lif_network_conductance_stdp(
            **SMALL, dopamine_times=[release], dopamine_amount=0.02
        )
        weights, initial, delta = _dense_arrays(result)
        assert result["weight_updates"] > 0
        assert np.abs(delta).max() > 0.0
        assert np.all(np.isfinite(weights))
        assert np.all(weights[: SMALL["n_exc"], :] >= 0.0)
        assert np.all(weights[: SMALL["n_exc"], :] <= COND_W_MAX)


def test_reward_with_triplet_differs_from_pair_reward():
    pair_reward = simulate_lif_network_conductance_stdp(**SMALL, **REWARD)
    zero_triplet = simulate_lif_network_conductance_stdp(
        **SMALL, **REWARD, a3_plus=0.0, a3_minus=0.0
    )
    triplet_reward = simulate_lif_network_conductance_stdp(
        **SMALL, **REWARD, **TRIPLET
    )
    assert np.array_equal(pair_reward["weights"], zero_triplet["weights"])
    assert not np.allclose(pair_reward["weights"], triplet_reward["weights"])
    mask = _positive_mask(pair_reward["initial_weights"])
    pair_mean = float(
        pair_reward["weight_delta"][: SMALL["n_exc"], :][mask].mean()
    )
    triplet_mean = float(
        triplet_reward["weight_delta"][: SMALL["n_exc"], :][mask].mean()
    )
    assert triplet_mean > pair_mean
    for result in (pair_reward, zero_triplet, triplet_reward):
        assert result["weight_updates"] > 0
        assert np.all(np.isfinite(result["weights"]))


def test_reward_core_dense_and_csr_match_pair():
    base = _sample()
    common = _core_common(dopamine_times=[50.0], dopamine_amount=0.02)
    dense = _simulate_conductance_stdp_dynamics(base.copy(), **common)
    crs = _simulate_conductance_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **common
    )
    assert dense["weight_updates"] == crs["weight_updates"] > 0
    for key in ("spike_times", "spike_neurons", "counts"):
        assert np.array_equal(dense[key], crs[key])
    for key in ("rates", "v_final", "initial_weights", "weight_delta", "weights"):
        dense_value = dense[key]
        crs_value = crs[key].toarray() if sparse.issparse(crs[key]) else crs[key]
        np.testing.assert_allclose(dense_value, crs_value, rtol=1e-12, atol=1e-12)


def test_reward_core_dense_and_csr_match_with_triplet():
    base = _sample()
    common = _core_common(dopamine_times=[50.0], dopamine_amount=0.02, **TRIPLET)
    dense = _simulate_conductance_stdp_dynamics(base.copy(), **common)
    crs = _simulate_conductance_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **common
    )
    assert dense["weight_updates"] == crs["weight_updates"] > 0
    for key in ("spike_times", "spike_neurons", "counts"):
        assert np.array_equal(dense[key], crs[key])
    for key in ("rates", "v_final", "initial_weights", "weight_delta", "weights"):
        dense_value = dense[key]
        crs_value = crs[key].toarray() if sparse.issparse(crs[key]) else crs[key]
        np.testing.assert_allclose(dense_value, crs_value, rtol=1e-12, atol=1e-12)


def test_reward_homeostasis_events_compatible_dense_and_sparse():
    for fn in WRAPPERS:
        result = fn(
            **SMALL,
            **REWARD,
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


def test_reward_multiple_releases_accumulate():
    amounts = dict(dopamine_amount=0.005)
    varied = [
        simulate_lif_network_conductance_stdp(
            **SMALL, dopamine_times=times, **amounts
        )
        for times in ([0.0], [0.0, 50.0], [0.0, 50.0, 100.0])
    ]
    varied_sums = [
        float(np.abs(_dense_arrays(r)[2]).sum()) for r in varied
    ]
    assert varied_sums[0] > 0.0
    assert varied_sums[0] < varied_sums[1] < varied_sums[2]

    repeated = [
        simulate_lif_network_conductance_stdp(
            **SMALL, dopamine_times=[50.0] * count, **amounts
        )
        for count in (1, 2, 3)
    ]
    repeated_sums = [
        float(np.abs(_dense_arrays(r)[2]).sum()) for r in repeated
    ]
    assert repeated_sums[0] > 0.0
    assert repeated_sums[0] < repeated_sums[1] < repeated_sums[2]
    for result in (*varied, *repeated):
        assert result["weight_updates"] > 0


def test_reward_zero_connections_produce_no_updates():
    dense = simulate_lif_network_conductance_stdp(
        n_exc=10,
        n_inh=5,
        p_connect=0.0,
        g_exc=0.01,
        g_inh=0.05,
        duration=100.0,
        dt=0.1,
        seed=0,
        **REWARD,
    )
    assert dense["weight_updates"] == 0
    assert np.all(dense["weights"] == 0.0)
    assert np.all(dense["weight_delta"] == 0.0)
    crs = simulate_lif_network_conductance_stdp_sparse(
        n_exc=10,
        n_inh=5,
        p_connect=0.0,
        g_exc=0.01,
        g_inh=0.05,
        duration=100.0,
        dt=0.1,
        seed=0,
        **REWARD,
    )
    assert crs["weight_updates"] == 0
    assert crs["weights"].nnz == 0
    assert crs["weight_delta"].nnz == 0
