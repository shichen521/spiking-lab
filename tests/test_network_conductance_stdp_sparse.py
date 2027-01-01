"""Tests for online pair-based STDP in the sparse conductance LIF network."""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import simulate_lif_network_conductance_sparse
from spiking_lab.plasticity import simulate_lif_network_conductance_stdp_sparse

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)


def test_zero_plasticity_sparse_conductance_matches_baseline_exactly():
    baseline = simulate_lif_network_conductance_sparse(**SMALL)
    unchanged = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, a_plus=0.0, a_minus=0.0
    )
    assert np.array_equal(unchanged["spike_times"], baseline["spike_times"])
    assert np.array_equal(unchanged["spike_neurons"], baseline["spike_neurons"])
    for key in ("weights", "initial_weights", "weight_delta"):
        assert sparse.isspmatrix_csr(unchanged[key])
    assert np.array_equal(
        unchanged["weights"].toarray(), baseline["weights"].toarray()
    )
    assert np.allclose(unchanged["v_final"], baseline["v_final"])
    assert unchanged["weight_updates"] == 0
    assert unchanged["weight_delta"].count_nonzero() == 0


def test_sparse_conductance_plasticity_only_changes_existing_exc_edges():
    result = simulate_lif_network_conductance_stdp_sparse(**SMALL)
    final = result["weights"]
    initial = result["initial_weights"]
    delta = result["weight_delta"]
    n_exc = SMALL["n_exc"]
    final_dense = final.toarray()
    initial_dense = initial.toarray()
    delta_dense = delta.toarray()
    assert result["weight_updates"] > 0
    assert np.any(delta_dense[:n_exc, :] > 0.0)
    assert np.any(delta_dense[:n_exc, :] < 0.0)
    assert np.allclose(delta_dense, final_dense - initial_dense)
    assert np.array_equal(final_dense[n_exc:, :], initial_dense[n_exc:, :])
    zero_mask = initial_dense[:n_exc, :] == 0.0
    assert np.all(final_dense[:n_exc, :][zero_mask] == 0.0)
    exc = final_dense[:n_exc, :]
    assert np.all(exc >= 0.0)
    assert np.all(exc <= 0.1)
    assert result["weight_updates"] >= delta.count_nonzero()


def test_sparse_conductance_stdp_is_deterministic_and_seed_dependent():
    first = simulate_lif_network_conductance_stdp_sparse(**SMALL)
    second = simulate_lif_network_conductance_stdp_sparse(**SMALL)
    assert np.array_equal(first["spike_times"], second["spike_times"])
    assert np.array_equal(first["spike_neurons"], second["spike_neurons"])
    assert np.array_equal(first["weights"].toarray(), second["weights"].toarray())
    other = simulate_lif_network_conductance_stdp_sparse(**{**SMALL, "seed": 1})
    assert not np.array_equal(first["weights"].toarray(), other["weights"].toarray())


def test_sparse_conductance_stdp_saturates_at_weight_bounds():
    result = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, a_plus=0.05, a_minus=0.05, w_min=0.009, w_max=0.011
    )
    n_exc = SMALL["n_exc"]
    final = result["weights"].toarray()[:n_exc, :]
    initial = result["initial_weights"].toarray()[:n_exc, :]
    connected = initial > 0.0
    weights = final[connected]
    assert np.all(weights >= 0.009)
    assert np.all(weights <= 0.011)
    assert np.any(np.isclose(weights, 0.011))
    assert np.any(np.isclose(weights, 0.009))
    assert np.all(final[~connected] == 0.0)
    assert result["weight_delta"].count_nonzero() > 0


def test_sparse_conductance_stdp_no_connections_and_invalid_parameters():
    empty = simulate_lif_network_conductance_stdp_sparse(
        n_exc=10, n_inh=5, p_connect=0.0, duration=100.0, dt=0.1, seed=0
    )
    assert empty["weight_updates"] == 0
    assert empty["weights"].count_nonzero() == 0
    assert empty["weight_delta"].count_nonzero() == 0
    assert empty["weights"].shape == (15, 15)
    # Background drive still evokes spikes without any synapses.
    assert empty["spike_times"].size > 0
    for overrides in [
        {"tau_inh": 0.0},
        {"e_exc": np.nan},
        {"a_plus": -0.01},
        {"a_minus": -0.01},
        {"tau_plus": 0.0},
        {"tau_minus": -1.0},
        {"w_min": -0.01},
        {"w_min": 0.5, "w_max": 0.2},
    ]:
        with pytest.raises(ValueError):
            simulate_lif_network_conductance_stdp_sparse(**SMALL, **overrides)
