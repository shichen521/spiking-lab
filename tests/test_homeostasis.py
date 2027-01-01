"""Tests for homeostatic synaptic scaling of excitatory weights."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.homeostasis import homeostatic_synaptic_scaling
from spiking_lab.plasticity import simulate_lif_network_stdp_sparse


def _sample_matrix() -> np.ndarray:
    rng = np.random.default_rng(0)
    w = np.zeros((6, 6), dtype=float)
    w[:4, :4] = rng.uniform(0.1, 0.5, size=(4, 4))
    w[0, 1] = 0.0  # zero-weight excitatory pairs are non-connections
    w[:4, 4:] = 0.3  # inhibitory targets from excitatory neurons
    w[4:, :] = 0.2  # inhibitory presynaptic weights
    return w


def test_dense_scaling_restores_target_mean_and_preserves_zeros_and_inhibition():
    w = _sample_matrix()
    block = w[:4, :4]
    mask = block > 0
    before = float(block[mask].mean())
    target = 0.4
    res = homeostatic_synaptic_scaling(w, 4, target, weight_max=1.0)
    out = res["weights"]
    assert isinstance(out, np.ndarray)
    assert np.isclose(res["mean_before"], before)
    assert np.isclose(res["scale"], target / before)
    assert np.isclose(res["mean_after"], target)
    assert np.isclose(float(out[:4, :4][mask].mean()), target)
    assert np.all(out[:4, :4][~mask] == 0.0)
    assert np.array_equal(out[:4, 4:], w[:4, 4:])
    assert np.array_equal(out[4:, :], w[4:, :])
    assert res["n_scaled"] == int(mask.sum())
    assert res["n_clipped"] == 0
    assert np.isclose(w[:4, :4][mask].mean(), before)  # input unchanged


def test_sparse_csr_scaling_matches_dense_and_keeps_structure():
    w = _sample_matrix()
    dense = homeostatic_synaptic_scaling(w, 4, 0.35, weight_max=1.0)
    csr = sparse.csr_matrix(w)
    res = homeostatic_synaptic_scaling(csr, 4, 0.35, weight_max=1.0)
    out = res["weights"]
    assert sparse.isspmatrix_csr(out)
    assert np.array_equal(out.indptr, csr.indptr)
    assert np.array_equal(out.indices, csr.indices)
    assert np.allclose(out.toarray(), dense["weights"])
    assert out.nnz == csr.nnz
    assert np.isclose(res["mean_after"], 0.35)
    assert res["n_scaled"] == dense["n_scaled"]


def test_scaling_clips_to_bounds_and_counts_clipped_entries():
    w = np.array([[0.01, 0.99], [0.5, 0.5]])
    res = homeostatic_synaptic_scaling(w, 2, 0.8, weight_max=0.9)
    out = res["weights"]
    assert np.all((out >= 0.0) & (out <= 0.9))
    assert res["n_clipped"] > 0
    assert np.isclose(res["mean_after"], float(out.mean()))
    assert res["mean_after"] < 0.8


def test_scaling_validation_errors():
    w = np.eye(2)
    with pytest.raises(ValueError, match="positive"):
        homeostatic_synaptic_scaling(w, 2, 0.0)
    with pytest.raises(ValueError, match="exceed"):
        homeostatic_synaptic_scaling(w, 2, 1.1, weight_max=1.0)
    with pytest.raises(ValueError, match="no positive"):
        homeostatic_synaptic_scaling(np.zeros((3, 3)), 2, 0.5)
    with pytest.raises(ValueError, match="n_exc"):
        homeostatic_synaptic_scaling(w, 0, 0.5)
    with pytest.raises(ValueError, match="square"):
        homeostatic_synaptic_scaling(np.zeros((2, 3)), 2, 0.5)


def test_scaling_applied_after_sparse_network_stdp_restores_initial_mean():
    res = simulate_lif_network_stdp_sparse(
        n_exc=20,
        n_inh=10,
        p_connect=0.2,
        duration=80.0,
        seed=0,
    )
    initial = res["initial_weights"]
    final = res["weights"]
    init_block = initial[:20, :20]
    init_values = init_block.data[init_block.data > 0]
    target = float(init_values.mean())
    scaled = homeostatic_synaptic_scaling(final, 20, target, weight_max=1.0)
    assert sparse.isspmatrix_csr(scaled["weights"])
    out = scaled["weights"]
    row20 = out[:20, :20]
    final_block = final[:20, :20]
    assert row20.nnz == final_block.nnz
    assert np.all(row20.data[row20.data > 0] > 0)
    final_values = final_block.data[final_block.data > 0]
    assert np.isclose(scaled["mean_before"], float(final_values.mean()))
    assert np.isclose(scaled["mean_after"], target, rtol=1e-12)
    assert np.allclose(out[20:, :].toarray(), final[20:, :].toarray())
