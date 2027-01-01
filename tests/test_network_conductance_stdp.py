"""Tests for online pair-based STDP in the conductance-based LIF network."""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import simulate_lif_network_conductance
from spiking_lab.plasticity import (
    _simulate_conductance_stdp_dynamics,
    simulate_lif_network_conductance_stdp,
)

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)


def test_zero_plasticity_conductance_matches_baseline_exactly():
    baseline = simulate_lif_network_conductance(**SMALL)
    unchanged = simulate_lif_network_conductance_stdp(
        **SMALL, a_plus=0.0, a_minus=0.0
    )
    assert np.array_equal(unchanged["spike_times"], baseline["spike_times"])
    assert np.array_equal(unchanged["spike_neurons"], baseline["spike_neurons"])
    assert np.array_equal(unchanged["weights"], baseline["weights"])
    assert np.allclose(unchanged["v_final"], baseline["v_final"])
    assert unchanged["weight_updates"] == 0
    assert np.count_nonzero(unchanged["weight_delta"]) == 0


def test_conductance_plasticity_changes_only_existing_excitatory_edges():
    result = simulate_lif_network_conductance_stdp(**SMALL)
    final = result["weights"]
    initial = result["initial_weights"]
    delta = result["weight_delta"]
    assert result["weight_updates"] > 0
    assert np.any(delta[: SMALL["n_exc"], :] > 0.0)
    assert np.any(delta[: SMALL["n_exc"], :] < 0.0)
    assert np.allclose(delta, final - initial)
    assert np.array_equal(final[SMALL["n_exc"] :, :], initial[SMALL["n_exc"] :, :])
    zero_mask = initial[: SMALL["n_exc"], :] == 0.0
    assert np.all(final[: SMALL["n_exc"], :][zero_mask] == 0.0)
    exc = final[: SMALL["n_exc"], :]
    assert np.all(exc >= 0.0)
    assert np.all(exc <= 0.1)
    assert result["weight_updates"] >= np.count_nonzero(delta)


def test_conductance_stdp_is_deterministic_and_depends_on_seed():
    first = simulate_lif_network_conductance_stdp(**SMALL)
    second = simulate_lif_network_conductance_stdp(**SMALL)
    assert np.array_equal(first["spike_times"], second["spike_times"])
    assert np.array_equal(first["spike_neurons"], second["spike_neurons"])
    assert np.array_equal(first["weights"], second["weights"])
    other = simulate_lif_network_conductance_stdp(**{**SMALL, "seed": 1})
    assert not np.array_equal(first["weights"], other["weights"])


def test_conductance_stdp_saturates_at_weight_bounds():
    result = simulate_lif_network_conductance_stdp(
        **SMALL, a_plus=0.05, a_minus=0.05, w_min=0.009, w_max=0.011
    )
    final = result["weights"][: SMALL["n_exc"], :]
    initial = result["initial_weights"][: SMALL["n_exc"], :]
    connected = initial > 0.0
    weights = final[connected]
    assert np.all(weights >= 0.009)
    assert np.all(weights <= 0.011)
    assert np.any(np.isclose(weights, 0.011))
    assert np.any(np.isclose(weights, 0.009))
    assert np.all(final[~connected] == 0.0)
    assert np.count_nonzero(result["weight_delta"]) > 0


def test_conductance_stdp_no_connections_and_invalid_parameters():
    empty = simulate_lif_network_conductance_stdp(
        n_exc=10, n_inh=5, p_connect=0.0, duration=100.0, dt=0.1, seed=0
    )
    assert empty["weight_updates"] == 0
    assert np.count_nonzero(empty["weights"]) == 0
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
            simulate_lif_network_conductance_stdp(**SMALL, **overrides)


def test_conductance_stdp_core_dense_and_csr_match_on_same_weights():
    """The shared core must agree exactly for dense and CSR copies of one matrix."""
    dense_weights = simulate_lif_network_conductance_stdp(
        **SMALL, a_plus=0.0, a_minus=0.0
    )["initial_weights"]
    dynamics = dict(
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
        t_ref=2.0,
        e_exc=0.0,
        e_inh=-80.0,
        tau_plus=20.0,
        tau_minus=20.0,
        w_min=0.0,
        w_max=0.1,
    )
    core_dense = None
    for a_plus, a_minus in ((0.0, 0.0), (0.001, 0.00105)):
        common = {**dynamics, "a_plus": a_plus, "a_minus": a_minus}
        dense = _simulate_conductance_stdp_dynamics(dense_weights.copy(), **common)
        csr = _simulate_conductance_stdp_dynamics(
            sparse.csr_matrix(dense_weights), **common
        )
        assert np.array_equal(dense["spike_times"], csr["spike_times"])
        assert np.array_equal(dense["spike_neurons"], csr["spike_neurons"])
        assert np.allclose(dense["rates"], csr["rates"])
        assert np.array_equal(dense["counts"], csr["counts"])
        assert np.allclose(dense["v_final"], csr["v_final"])
        assert np.array_equal(dense["weights"], csr["weights"].toarray())
        assert np.array_equal(
            dense["initial_weights"], csr["initial_weights"].toarray()
        )
        assert np.array_equal(dense["weight_delta"], csr["weight_delta"].toarray())
        assert dense["weight_updates"] == csr["weight_updates"]
        assert sparse.isspmatrix_csr(csr["weights"])
        assert sparse.isspmatrix_csr(csr["initial_weights"])
        assert sparse.isspmatrix_csr(csr["weight_delta"])
        if (a_plus, a_minus) == (0.001, 0.00105):
            core_dense = dense
    public = simulate_lif_network_conductance_stdp(**SMALL)
    assert core_dense is not None
    assert np.array_equal(public["weights"], core_dense["weights"])
    assert np.array_equal(public["spike_times"], core_dense["spike_times"])
