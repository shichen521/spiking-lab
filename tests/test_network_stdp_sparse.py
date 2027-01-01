"""Tests for online pair-based STDP in the sparse CSR LIF network."""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import simulate_lif_network_sparse
from spiking_lab.plasticity import simulate_lif_network_stdp_sparse

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)


def test_zero_plasticity_sparse_matches_sparse_baseline_exactly():
    baseline = simulate_lif_network_sparse(**SMALL)
    unchanged = simulate_lif_network_stdp_sparse(**SMALL, a_plus=0.0, a_minus=0.0)
    assert np.array_equal(unchanged["spike_times"], baseline["spike_times"])
    assert np.array_equal(unchanged["spike_neurons"], baseline["spike_neurons"])
    assert np.array_equal(unchanged["weights"].toarray(), baseline["weights"].toarray())
    assert np.allclose(unchanged["v_final"], baseline["v_final"])
    assert unchanged["weight_updates"] == 0
    assert unchanged["weight_delta"].count_nonzero() == 0


def test_sparse_plasticity_changes_only_existing_excitatory_edges():
    result = simulate_lif_network_stdp_sparse(**SMALL)
    final = result["weights"]
    initial = result["initial_weights"]
    final_dense = final.toarray()
    initial_dense = initial.toarray()
    delta_dense = result["weight_delta"].toarray()
    assert sparse.isspmatrix_csr(final)
    assert sparse.isspmatrix_csr(result["weight_delta"])
    assert result["weight_updates"] > 0
    assert np.any(delta_dense[: SMALL["n_exc"], :] > 0.0)
    assert np.any(delta_dense[: SMALL["n_exc"], :] < 0.0)
    assert np.allclose(delta_dense, final_dense - initial_dense)
    assert np.array_equal(
        final_dense[SMALL["n_exc"] :, :], initial_dense[SMALL["n_exc"] :, :]
    )
    zero_mask = initial_dense[: SMALL["n_exc"], :] == 0.0
    assert np.all(final_dense[: SMALL["n_exc"], :][zero_mask] == 0.0)
    exc = final_dense[: SMALL["n_exc"], :]
    assert np.all(exc >= 0.0)
    assert np.all(exc <= 1.0)
    assert result["weight_updates"] >= np.count_nonzero(delta_dense)


def test_sparse_stdp_is_deterministic_and_depends_on_seed():
    first = simulate_lif_network_stdp_sparse(**SMALL)
    second = simulate_lif_network_stdp_sparse(**SMALL)
    assert np.array_equal(first["spike_times"], second["spike_times"])
    assert np.array_equal(first["spike_neurons"], second["spike_neurons"])
    assert np.array_equal(first["weights"].toarray(), second["weights"].toarray())
    other = simulate_lif_network_stdp_sparse(**{**SMALL, "seed": 1})
    assert not np.array_equal(first["weights"].toarray(), other["weights"].toarray())


def test_sparse_stdp_saturates_at_weight_bounds():
    result = simulate_lif_network_stdp_sparse(
        **SMALL, a_plus=0.1, a_minus=0.1, w_min=0.09, w_max=0.11
    )
    final_dense = result["weights"].toarray()
    initial_dense = result["initial_weights"].toarray()
    connected = initial_dense[: SMALL["n_exc"], :] > 0.0
    weights = final_dense[: SMALL["n_exc"], :][connected]
    assert np.all(weights >= 0.09)
    assert np.all(weights <= 0.11)
    assert np.any(np.isclose(weights, 0.11))
    assert np.any(np.isclose(weights, 0.09))
    assert np.all(final_dense[: SMALL["n_exc"], :][~connected] == 0.0)


def test_sparse_stdp_no_connections_and_invalid_parameters():
    empty = simulate_lif_network_stdp_sparse(
        n_exc=10, n_inh=5, p_connect=0.0, duration=100.0, dt=0.1, seed=0
    )
    assert empty["weight_updates"] == 0
    assert empty["weights"].nnz == 0
    for overrides in [
        {"a_plus": -0.01},
        {"a_minus": -0.01},
        {"tau_plus": 0.0},
        {"tau_minus": -1.0},
        {"w_min": -0.01},
        {"w_min": 0.5, "w_max": 0.2},
    ]:
        with pytest.raises(ValueError):
            simulate_lif_network_stdp_sparse(**SMALL, **overrides)
