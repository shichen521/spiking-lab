"""Tests for the sparse-connectivity LIF network."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import _simulate_network_dynamics, simulate_lif_network_sparse

DYN = dict(
    i_bg=1.2,
    duration=200.0,
    dt=0.1,
    tau_m=20.0,
    tau_syn=5.0,
    v_rest=-65.0,
    v_reset=-70.0,
    v_th=-55.0,
    r_m=10.0,
    t_ref=2.0,
)


def test_sparse_weights_are_csr_with_type_signs():
    res = simulate_lif_network_sparse(
        n_exc=10,
        n_inh=3,
        p_connect=0.5,
        weight_exc=0.2,
        weight_inh=0.7,
        seed=0,
        **DYN,
    )
    w = res["weights"]
    assert sparse.isspmatrix_csr(w)
    assert w.shape == (13, 13)
    assert w.nnz > 0
    exc_rows = w[:10].toarray()
    inh_rows = w[10:].toarray()
    assert set(np.unique(exc_rows)) <= {0.0, 0.2}
    assert set(np.unique(inh_rows)) <= {0.0, -0.7}

    empty = simulate_lif_network_sparse(
        n_exc=5, n_inh=5, p_connect=0.0, seed=0, **{**DYN, "i_bg": 0.0}
    )
    assert empty["weights"].nnz == 0
    assert empty["spike_times"].size == 0

    full = simulate_lif_network_sparse(
        n_exc=5, n_inh=5, p_connect=1.0, seed=0, **DYN
    )
    assert full["weights"].nnz == 100
    assert np.all(full["weights"][:5].toarray() == 0.1)
    assert np.all(full["weights"][5:].toarray() == -0.5)


def test_sparse_and_dense_dynamics_match_for_same_weights():
    res = simulate_lif_network_sparse(
        n_exc=30, n_inh=10, p_connect=0.3, seed=1, **DYN
    )
    w = res["weights"]
    a = _simulate_network_dynamics(w, 40, **DYN)
    b = _simulate_network_dynamics(w.toarray(), 40, **DYN)
    assert a["spike_times"].size == b["spike_times"].size > 0
    assert np.array_equal(a["spike_times"], b["spike_times"])
    assert np.array_equal(a["spike_neurons"], b["spike_neurons"])
    assert np.array_equal(a["counts"], b["counts"])
    assert np.allclose(a["v_final"], b["v_final"], atol=1e-12)


def test_sparse_network_seed_reproducibility():
    a = simulate_lif_network_sparse(
        n_exc=30, n_inh=10, p_connect=0.3, seed=0, **DYN
    )
    b = simulate_lif_network_sparse(
        n_exc=30, n_inh=10, p_connect=0.3, seed=0, **DYN
    )
    assert np.array_equal(a["spike_times"], b["spike_times"])
    assert np.array_equal(a["spike_neurons"], b["spike_neurons"])
    wa, wb = a["weights"], b["weights"]
    assert wa.nnz == wb.nnz
    assert np.array_equal(wa.indptr, wb.indptr)
    assert np.array_equal(wa.indices, wb.indices)
    assert np.array_equal(wa.data, wb.data)

    c = simulate_lif_network_sparse(
        n_exc=30, n_inh=10, p_connect=0.3, seed=1, **DYN
    )
    assert (a["weights"] != c["weights"]).nnz > 0


def test_sparse_network_invalid_arguments():
    with pytest.raises(ValueError):
        simulate_lif_network_sparse(n_exc=-1, n_inh=5)
    with pytest.raises(ValueError):
        simulate_lif_network_sparse(n_exc=0, n_inh=0)
    with pytest.raises(ValueError):
        simulate_lif_network_sparse(p_connect=1.1)
    with pytest.raises(ValueError):
        simulate_lif_network_sparse(dt=0.0)
    with pytest.raises(ValueError):
        simulate_lif_network_sparse(weight_inh=-0.1)


def test_sparse_network_scales_beyond_dense_sizes():
    res = simulate_lif_network_sparse(
        n_exc=1000, n_inh=250, p_connect=0.02, seed=0, **{**DYN, "duration": 50.0}
    )
    w = res["weights"]
    assert sparse.isspmatrix_csr(w)
    assert w.shape == (1250, 1250)
    # Binomial(N, p) summed over N rows: mean 31250, sd ~175; avoid a tight bound.
    assert 29000 < w.nnz < 33500
    assert w.nnz < 1250 * 1250 * 0.05
    assert res["spike_times"].size > 0
    assert np.all(res["counts"] >= 0)
    assert res["rates"].shape == (1250,)
