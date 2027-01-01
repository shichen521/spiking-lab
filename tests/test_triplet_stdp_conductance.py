"""Tests for optional all-to-all triplet STDP in conductance-based networks."""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import _sample_network_weights
from spiking_lab.plasticity import (
    _simulate_conductance_stdp_dynamics,
    _validate_triplet_params,
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_conductance_stdp_sparse,
)

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)
TRIPLET = dict(a3_plus=0.00062, a3_minus=0.000023)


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
        w_max=0.1,
        a_plus=0.001,
        a_minus=0.00105,
    )
    common.update(overrides)
    return common


def _sample(base=None):
    if base is not None:
        return base
    return _sample_network_weights(
        SMALL["n_exc"],
        SMALL["n_inh"],
        SMALL["p_connect"],
        0.01,
        0.05,
        SMALL["seed"],
        sparse_weights=False,
    )


def test_validate_triplet_params_switch_and_errors():
    assert _validate_triplet_params(None, None, 101.0, 110.0) is False
    assert _validate_triplet_params(0.00062, 0.0, 101.0, 110.0) is True
    with pytest.raises(ValueError, match="set together"):
        _validate_triplet_params(0.00062, None, 101.0, 110.0)
    with pytest.raises(ValueError, match="set together"):
        _validate_triplet_params(None, 0.000023, 101.0, 110.0)
    for a3_plus, a3_minus in [
        (-0.1, 0.0),
        (0.0, -0.1),
        (float("nan"), 0.0),
        (0.0, float("inf")),
    ]:
        with pytest.raises(ValueError, match="finite and non-negative"):
            _validate_triplet_params(a3_plus, a3_minus, 101.0, 110.0)
    for tau_plus_triplet, tau_minus_triplet in [
        (0.0, 110.0),
        (-1.0, 110.0),
        (float("nan"), 110.0),
        (101.0, 0.0),
        (101.0, float("inf")),
    ]:
        with pytest.raises(ValueError, match="finite and positive"):
            _validate_triplet_params(
                0.00062, 0.000023, tau_plus_triplet, tau_minus_triplet
            )


def test_default_triplet_off_and_zero_a3_match_pair_dense():
    pair = simulate_lif_network_conductance_stdp(**SMALL)
    off = simulate_lif_network_conductance_stdp(
        **SMALL,
        a3_plus=None,
        a3_minus=None,
        tau_plus_triplet=101.0,
        tau_minus_triplet=110.0,
    )
    zero = simulate_lif_network_conductance_stdp(
        **SMALL, a3_plus=0.0, a3_minus=0.0
    )
    for other in (off, zero):
        assert pair["weight_updates"] == other["weight_updates"]
        assert np.array_equal(pair["spike_times"], other["spike_times"])
        assert np.array_equal(pair["spike_neurons"], other["spike_neurons"])
        assert np.array_equal(pair["weights"], other["weights"])
        assert np.array_equal(pair["weight_delta"], other["weight_delta"])


def test_default_triplet_off_and_zero_a3_match_pair_sparse():
    pair = simulate_lif_network_conductance_stdp_sparse(**SMALL)
    off = simulate_lif_network_conductance_stdp_sparse(
        **SMALL,
        a3_plus=None,
        a3_minus=None,
        tau_plus_triplet=101.0,
        tau_minus_triplet=110.0,
    )
    zero = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, a3_plus=0.0, a3_minus=0.0
    )
    for other in (off, zero):
        assert pair["weight_updates"] == other["weight_updates"]
        assert np.array_equal(pair["spike_times"], other["spike_times"])
        assert np.array_equal(pair["spike_neurons"], other["spike_neurons"])
        assert np.array_equal(
            pair["weights"].toarray(), other["weights"].toarray()
        )
        assert np.array_equal(
            pair["weight_delta"].toarray(), other["weight_delta"].toarray()
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"a3_plus": 0.00062},
        {"a3_minus": 0.000023},
        {"a3_plus": -0.001, "a3_minus": 0.0},
        {"a3_plus": 0.0, "a3_minus": -0.001},
        {"a3_plus": float("nan"), "a3_minus": 0.0},
        {"a3_plus": 0.0, "a3_minus": float("inf")},
        {"a3_plus": 0.00062, "a3_minus": 0.000023, "tau_plus_triplet": 0.0},
        {"a3_plus": 0.00062, "a3_minus": 0.000023, "tau_minus_triplet": -1.0},
        {
            "a3_plus": 0.00062,
            "a3_minus": 0.000023,
            "tau_plus_triplet": float("inf"),
        },
        {
            "a3_plus": 0.00062,
            "a3_minus": 0.000023,
            "tau_minus_triplet": float("nan"),
        },
    ],
)
def test_public_wrappers_reject_invalid_triplet_parameters(overrides):
    for fn in (
        simulate_lif_network_conductance_stdp,
        simulate_lif_network_conductance_stdp_sparse,
    ):
        with pytest.raises(ValueError):
            fn(**SMALL, **overrides)


def test_dense_triplet_plus_only_potentiates_within_bounds():
    result = simulate_lif_network_conductance_stdp(
        **SMALL, a_plus=0.0, a_minus=0.0, a3_plus=0.00062, a3_minus=0.0
    )
    initial = result["initial_weights"]
    final = result["weights"]
    delta = result["weight_delta"]
    assert result["weight_updates"] > 0
    assert np.all(delta >= 0.0)
    assert np.any(delta[: SMALL["n_exc"], :] > 0.0)
    assert np.allclose(delta, final - initial)
    assert np.all(final[: SMALL["n_exc"], :] >= 0.0)
    assert np.all(final[: SMALL["n_exc"], :] <= 0.1)
    assert np.array_equal(
        final[SMALL["n_exc"] :, :], initial[SMALL["n_exc"] :, :]
    )
    zero_mask = initial[: SMALL["n_exc"], :] == 0.0
    assert np.all(final[: SMALL["n_exc"], :][zero_mask] == 0.0)


def test_dense_triplet_minus_only_depresses_within_bounds():
    result = simulate_lif_network_conductance_stdp(
        **SMALL, a_plus=0.0, a_minus=0.0, a3_plus=0.0, a3_minus=0.000023
    )
    initial = result["initial_weights"]
    final = result["weights"]
    delta = result["weight_delta"]
    assert result["weight_updates"] > 0
    assert np.all(delta <= 0.0)
    assert np.any(delta[: SMALL["n_exc"], :] < 0.0)
    assert np.allclose(delta, final - initial)
    assert np.all(final[: SMALL["n_exc"], :] >= 0.0)
    assert np.all(final[: SMALL["n_exc"], :] <= 0.1)
    assert np.array_equal(
        final[SMALL["n_exc"] :, :], initial[SMALL["n_exc"] :, :]
    )
    zero_mask = initial[: SMALL["n_exc"], :] == 0.0
    assert np.all(final[: SMALL["n_exc"], :][zero_mask] == 0.0)


@pytest.mark.parametrize(
    "a3_plus,a3_minus,sign",
    [(0.00062, 0.0, 1.0), (0.0, 0.000023, -1.0)],
)
def test_sparse_triplet_only_potentiates_or_depresses(a3_plus, a3_minus, sign):
    result = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, a_plus=0.0, a_minus=0.0, a3_plus=a3_plus, a3_minus=a3_minus
    )
    initial = result["initial_weights"].toarray()
    final = result["weights"].toarray()
    delta = result["weight_delta"].toarray()
    assert sparse.isspmatrix_csr(result["weights"])
    assert sparse.isspmatrix_csr(result["weight_delta"])
    assert result["weight_updates"] > 0
    assert np.all(delta * sign >= 0.0)
    assert np.any(delta[: SMALL["n_exc"], :] * sign > 0.0)
    assert np.allclose(delta, final - initial)
    assert np.all(final[: SMALL["n_exc"], :] >= 0.0)
    assert np.all(final[: SMALL["n_exc"], :] <= 0.1)
    assert np.array_equal(
        final[SMALL["n_exc"] :, :], initial[SMALL["n_exc"] :, :]
    )
    zero_mask = initial[: SMALL["n_exc"], :] == 0.0
    assert np.all(final[: SMALL["n_exc"], :][zero_mask] == 0.0)


def test_dense_triplet_changes_weights_more_than_pair():
    pair = simulate_lif_network_conductance_stdp(**SMALL)
    triplet = simulate_lif_network_conductance_stdp(**SMALL, **TRIPLET)
    assert pair["weight_updates"] > 0
    assert triplet["weight_updates"] > 0
    pair_delta = pair["weight_delta"][: SMALL["n_exc"], :]
    triplet_delta = triplet["weight_delta"][: SMALL["n_exc"], :]
    assert not np.allclose(pair_delta, triplet_delta)
    assert np.abs(triplet_delta).sum() > np.abs(pair_delta).sum()


def test_sparse_triplet_changes_weights_more_than_pair():
    pair = simulate_lif_network_conductance_stdp_sparse(**SMALL)
    triplet = simulate_lif_network_conductance_stdp_sparse(**SMALL, **TRIPLET)
    assert pair["weight_updates"] > 0
    assert triplet["weight_updates"] > 0
    pair_delta = pair["weight_delta"].toarray()[: SMALL["n_exc"], :]
    triplet_delta = triplet["weight_delta"].toarray()[: SMALL["n_exc"], :]
    assert not np.allclose(pair_delta, triplet_delta)
    assert np.abs(triplet_delta).sum() > np.abs(pair_delta).sum()


def test_triplet_core_dense_and_csr_match_on_same_weights():
    base = _sample()
    for amplitudes in (
        {"a_plus": 0.0, "a_minus": 0.0},
        {"a_plus": 0.001, "a_minus": 0.00105},
    ):
        common = _core_common(**amplitudes, **TRIPLET)
        dense = _simulate_conductance_stdp_dynamics(base.copy(), **common)
        crs = _simulate_conductance_stdp_dynamics(
            sparse.csr_matrix(base.copy()), **common
        )
        assert isinstance(dense["weights"], np.ndarray)
        assert sparse.isspmatrix_csr(crs["weights"])
        assert dense["weight_updates"] > 0
        for key in ("spike_times", "spike_neurons", "counts"):
            assert np.array_equal(dense[key], crs[key])
        assert dense["weight_updates"] == crs["weight_updates"]
        for key in (
            "rates",
            "v_final",
            "initial_weights",
            "weight_delta",
            "weights",
        ):
            dense_value = dense[key]
            crs_value = (
                crs[key].toarray() if sparse.issparse(crs[key]) else crs[key]
            )
            np.testing.assert_allclose(
                dense_value, crs_value, rtol=1e-12, atol=1e-12
            )


def test_core_triplet_uses_slow_traces_and_differs_from_pair():
    base = _sample()
    common = _core_common()
    pair = _simulate_conductance_stdp_dynamics(base.copy(), **common)
    triplet = _simulate_conductance_stdp_dynamics(
        base.copy(), **common, **TRIPLET
    )
    assert triplet["weight_updates"] > 0
    assert np.any(triplet["weight_delta"] != 0.0)
    assert not np.allclose(triplet["weights"], pair["weights"])
    short_slow = _simulate_conductance_stdp_dynamics(
        base.copy(),
        **common,
        **TRIPLET,
        tau_plus_triplet=20.0,
        tau_minus_triplet=20.0,
    )
    assert not np.allclose(triplet["weights"], short_slow["weights"])


def test_sparse_triplet_preserves_csr_structure_and_masks():
    triple = simulate_lif_network_conductance_stdp_sparse(**SMALL, **TRIPLET)
    final = triple["weights"]
    initial = triple["initial_weights"]
    assert sparse.isspmatrix_csr(final)
    assert sparse.isspmatrix_csr(initial)
    assert np.array_equal(final.indptr, initial.indptr)
    assert np.array_equal(final.indices, initial.indices)
    final_dense = final.toarray()
    initial_dense = initial.toarray()
    assert np.array_equal(
        final_dense[SMALL["n_exc"] :, :],
        initial_dense[SMALL["n_exc"] :, :],
    )
    zero_mask = initial_dense[: SMALL["n_exc"], :] == 0.0
    assert np.all(final_dense[: SMALL["n_exc"], :][zero_mask] == 0.0)
    assert triple["weight_updates"] > 0


def test_triplet_zero_connections_produce_no_updates():
    dense = simulate_lif_network_conductance_stdp(
        n_exc=10,
        n_inh=5,
        p_connect=0.0,
        duration=100.0,
        dt=0.1,
        seed=0,
        **TRIPLET,
    )
    assert dense["weight_updates"] == 0
    assert np.all(dense["weights"] == 0.0)
    crs = simulate_lif_network_conductance_stdp_sparse(
        n_exc=10,
        n_inh=5,
        p_connect=0.0,
        duration=100.0,
        dt=0.1,
        seed=0,
        **TRIPLET,
    )
    assert crs["weight_updates"] == 0
    assert crs["weights"].nnz == 0


def test_triplet_is_compatible_with_homeostasis():
    for fn in (
        simulate_lif_network_conductance_stdp,
        simulate_lif_network_conductance_stdp_sparse,
    ):
        result = fn(
            **SMALL,
            **TRIPLET,
            homeostasis_interval=25.0,
            homeostasis_target_mean=0.02,
        )
        events = result["homeostasis_events"]
        assert [event["time_ms"] for event in events] == [
            25.0,
            50.0,
            75.0,
            100.0,
            125.0,
            150.0,
        ]
        assert result["weight_updates"] > 0
        weights = result["weights"]
        initial = result["initial_weights"]
        if sparse.issparse(weights):
            assert sparse.isspmatrix_csr(weights)
            weights = weights.toarray()
            initial = initial.toarray()
        mask = initial[: SMALL["n_exc"], : SMALL["n_exc"]] > 0.0
        final_e2e = weights[: SMALL["n_exc"], : SMALL["n_exc"]][mask]
        assert np.isclose(final_e2e.mean(), 0.02, atol=1e-9)
        assert np.isclose(events[-1]["mean_after"], 0.02, atol=1e-9)
        zero_mask = ~mask
        assert np.all(
            weights[: SMALL["n_exc"], : SMALL["n_exc"]][zero_mask] == 0.0
        )
