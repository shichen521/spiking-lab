"""Tests for online pair-based STDP in the dense LIF network."""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import _sample_network_weights, simulate_lif_network
from spiking_lab.plasticity import _simulate_stdp_dynamics, simulate_lif_network_stdp

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)


def test_zero_plasticity_matches_baseline_network_exactly():
    baseline = simulate_lif_network(**SMALL)
    unchanged = simulate_lif_network_stdp(**SMALL, a_plus=0.0, a_minus=0.0)
    assert np.array_equal(unchanged["spike_times"], baseline["spike_times"])
    assert np.array_equal(unchanged["spike_neurons"], baseline["spike_neurons"])
    assert np.allclose(unchanged["weights"], baseline["weights"])
    assert np.allclose(unchanged["v_final"], baseline["v_final"])
    assert unchanged["weight_updates"] == 0
    assert np.all(unchanged["weight_delta"] == 0.0)


def test_plasticity_changes_only_existing_excitatory_synapses():
    result = simulate_lif_network_stdp(**SMALL)
    initial = result["initial_weights"]
    final = result["weights"]
    delta = result["weight_delta"]
    assert result["weight_updates"] > 0
    assert np.any(delta[: SMALL["n_exc"], :] > 0.0)
    assert np.any(delta[: SMALL["n_exc"], :] < 0.0)
    assert np.allclose(delta, final - initial)
    # Inhibitory rows are fixed.
    assert np.array_equal(final[SMALL["n_exc"] :, :], initial[SMALL["n_exc"] :, :])
    # Zero-weight excitatory connections are not created by plasticity.
    zero_mask = initial[: SMALL["n_exc"], :] == 0.0
    assert np.all(final[: SMALL["n_exc"], :][zero_mask] == 0.0)
    # Existing excitatory weights stay non-negative and never exceed w_max.
    assert np.all(final[: SMALL["n_exc"], :] >= 0.0)
    assert np.all(final[: SMALL["n_exc"], :] <= 1.0)


def test_stdp_is_deterministic_for_fixed_seed():
    first = simulate_lif_network_stdp(**SMALL)
    second = simulate_lif_network_stdp(**SMALL)
    assert np.array_equal(first["spike_times"], second["spike_times"])
    assert np.array_equal(first["spike_neurons"], second["spike_neurons"])
    assert np.array_equal(first["weights"], second["weights"])
    other = simulate_lif_network_stdp(**{**SMALL, "seed": 1})
    assert not np.array_equal(first["weights"], other["weights"])


def test_ltp_only_potentiates_and_ltd_only_depresses_with_clipping():
    plus = simulate_lif_network_stdp(**SMALL, a_plus=0.01, a_minus=0.0)
    minus = simulate_lif_network_stdp(**SMALL, a_plus=0.0, a_minus=0.0105)
    assert np.any(plus["weight_delta"][: SMALL["n_exc"], :] > 0.0)
    assert np.all(plus["weight_delta"][: SMALL["n_exc"], :] >= 0.0)
    assert np.any(minus["weight_delta"][: SMALL["n_exc"], :] < 0.0)
    assert np.all(minus["weight_delta"][: SMALL["n_exc"], :] <= 0.0)

    saturating = simulate_lif_network_stdp(
        **SMALL, a_plus=0.1, a_minus=0.1, w_min=0.09, w_max=0.11
    )
    exc_weights = saturating["weights"][: SMALL["n_exc"], :]
    connected = saturating["initial_weights"][: SMALL["n_exc"], :] > 0.0
    connected_weights = exc_weights[connected]
    assert np.all(connected_weights >= 0.09)
    assert np.all(connected_weights <= 0.11)
    assert np.any(np.isclose(connected_weights, 0.11))
    assert np.any(np.isclose(connected_weights, 0.09))
    # Saturation must not create weights on unconnected pairs.
    assert np.all(exc_weights[~connected] == 0.0)


def test_no_connections_means_no_weight_updates():
    result = simulate_lif_network_stdp(
        n_exc=10, n_inh=5, p_connect=0.0, duration=100.0, dt=0.1, seed=0
    )
    assert result["weight_updates"] == 0
    assert np.all(result["weight_delta"] == 0.0)
    assert np.all(result["weights"] == 0.0)


def test_invalid_stdp_parameters_raise_value_error():
    for overrides in [
        {"a_plus": -0.01},
        {"a_minus": -0.01},
        {"tau_plus": 0.0},
        {"tau_minus": -1.0},
        {"w_min": -0.01},
        {"w_min": 0.5, "w_max": 0.2},
    ]:
        with pytest.raises(ValueError):
            simulate_lif_network_stdp(**SMALL, **overrides)


def test_stdp_core_dense_and_csr_match_on_same_weights():
    base = _sample_network_weights(
        SMALL["n_exc"],
        SMALL["n_inh"],
        SMALL["p_connect"],
        0.1,
        0.5,
        SMALL["seed"],
        sparse_weights=False,
    )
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
    )
    for amplitudes in ({"a_plus": 0.0, "a_minus": 0.0}, {"a_plus": 0.01, "a_minus": 0.0105}):
        dense = _simulate_stdp_dynamics(base.copy(), **common, **amplitudes)
        crs = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **common, **amplitudes)
        assert isinstance(dense["weights"], np.ndarray)
        assert sparse.isspmatrix_csr(crs["weights"])
        for key in ("spike_times", "spike_neurons", "counts"):
            assert np.array_equal(dense[key], crs[key])
        assert dense["weight_updates"] == crs["weight_updates"]
        for key in ("rates", "v_final", "initial_weights", "weight_delta", "weights"):
            dense_value = dense[key]
            crs_value = crs[key].toarray() if sparse.issparse(crs[key]) else crs[key]
            np.testing.assert_allclose(dense_value, crs_value, rtol=1e-12, atol=1e-12)
        assert np.allclose(crs["weight_delta"].toarray(), crs["weights"].toarray() - base)
