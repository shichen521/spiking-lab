"""Tests for the conductance-based LIF network."""

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import (
    _simulate_conductance_dynamics,
    simulate_lif_network_conductance,
    simulate_lif_network_conductance_sparse,
)


COND_KW = dict(
    n_exc=40,
    n_inh=10,
    p_connect=0.1,
    g_exc=0.01,
    g_inh=0.05,
    i_bg=1.2,
    duration=200.0,
    dt=0.1,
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
    seed=0,
)


def test_conductance_output_and_weight_signs():
    res = simulate_lif_network_conductance(**COND_KW)
    n_total = COND_KW["n_exc"] + COND_KW["n_inh"]
    assert res["weights"].shape == (n_total, n_total)
    assert np.all(res["weights"][: COND_KW["n_exc"], :] >= 0.0)
    assert np.all(res["weights"][: COND_KW["n_exc"], :] <= COND_KW["g_exc"])
    assert np.all(res["weights"][COND_KW["n_exc"] :, :] <= 0.0)
    assert np.all(res["weights"][COND_KW["n_exc"] :, :] >= -COND_KW["g_inh"])
    assert res["counts"].sum() == res["spike_times"].size > 0
    assert np.allclose(res["rates"], res["counts"] / (COND_KW["duration"] / 1000.0))


def test_conductance_sparse_and_dense_dynamics_match_for_same_weights():
    dense_res = simulate_lif_network_conductance(**COND_KW)
    dense_w = dense_res["weights"]
    dyn = {
        k: COND_KW[k]
        for k in (
            "i_bg",
            "duration",
            "dt",
            "tau_m",
            "tau_exc",
            "tau_inh",
            "v_rest",
            "v_reset",
            "v_th",
            "r_m",
            "t_ref",
            "e_exc",
            "e_inh",
        )
    }
    n_exc = COND_KW["n_exc"]
    n_total = n_exc + COND_KW["n_inh"]
    a = _simulate_conductance_dynamics(dense_w, n_exc, n_total, **dyn)
    b = _simulate_conductance_dynamics(
        sparse.csr_matrix(dense_w), n_exc, n_total, **dyn
    )
    assert np.array_equal(a["spike_neurons"], b["spike_neurons"])
    assert np.array_equal(a["spike_times"], b["spike_times"])
    assert np.array_equal(a["counts"], b["counts"])
    assert np.max(np.abs(a["v_final"] - b["v_final"])) < 1e-12


def test_conductance_sparse_seed_and_csr_weights():
    r1 = simulate_lif_network_conductance_sparse(**COND_KW)
    r2 = simulate_lif_network_conductance_sparse(**COND_KW)
    r3 = simulate_lif_network_conductance_sparse(**{**COND_KW, "seed": 1})
    assert sparse.isspmatrix_csr(r1["weights"])
    assert np.array_equal(r1["weights"].toarray(), r2["weights"].toarray())
    assert np.array_equal(r1["counts"], r2["counts"])
    assert not np.array_equal(r1["weights"].toarray(), r3["weights"].toarray())


def test_conductance_invalid_arguments():
    for kwargs in (
        {"n_exc": 0, "n_inh": 0},
        {"duration": -1.0},
        {"dt": 0.0},
        {"p_connect": 1.5},
        {"tau_exc": 0.0},
        {"tau_exc": -1.0},
        {"tau_inh": 0.0},
        {"tau_inh": -1.0},
        {"g_exc": -0.01},
        {"g_inh": -0.05},
        {"e_exc": float("nan")},
        {"e_inh": float("inf")},
    ):
        with pytest.raises(ValueError):
            simulate_lif_network_conductance(**kwargs)
        with pytest.raises(ValueError):
            simulate_lif_network_conductance_sparse(**kwargs)


def test_conductance_exc_conductance_drives_and_inhibition_shunts():
    base = simulate_lif_network_conductance(**COND_KW)
    no_inh = simulate_lif_network_conductance(**{**COND_KW, "g_inh": 0.0})
    no_exc = simulate_lif_network_conductance(**{**COND_KW, "g_exc": 0.0})
    quiescent = simulate_lif_network_conductance(**{**COND_KW, "i_bg": 0.0})
    assert base["counts"].sum() > 0
    assert no_inh["counts"].sum() > base["counts"].sum()
    assert no_exc["counts"].sum() < base["counts"].sum()
    assert quiescent["counts"].sum() == 0
