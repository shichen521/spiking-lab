"""Tests for online homeostatic scaling inside the conductance STDP loops."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from spiking_lab.network import _sample_network_weights, simulate_lif_network_conductance
from spiking_lab.plasticity import (
    _simulate_conductance_stdp_dynamics,
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_conductance_stdp_sparse,
)

SMALL = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)
TARGET = 0.02  # microsiemens, twice the default initial g_exc=0.01 uS


def _e2e_mean(weights, n_exc=40):
    block = weights[:n_exc, :n_exc]
    if sparse.issparse(block):
        block = block.toarray()
    return float(block[block > 0].mean())


def test_disabled_homeostasis_keeps_conductance_stdp_behaviour():
    base = simulate_lif_network_conductance(**SMALL)
    unchanged = simulate_lif_network_conductance_stdp(**SMALL, a_plus=0.0, a_minus=0.0)
    assert unchanged["homeostasis_events"] == []
    assert np.array_equal(unchanged["spike_times"], base["spike_times"])
    assert np.array_equal(unchanged["spike_neurons"], base["spike_neurons"])
    assert np.allclose(unchanged["weights"], base["weights"])


def test_online_scaling_events_restore_mean_and_preserve_structure():
    res = simulate_lif_network_conductance_stdp(
        **SMALL, homeostasis_interval=30.0, homeostasis_target_mean=TARGET
    )
    events = res["homeostasis_events"]
    assert [event["time_ms"] for event in events] == [30.0, 60.0, 90.0, 120.0, 150.0]
    for event in events:
        assert set(event) >= {
            "time_ms",
            "step",
            "mean_before",
            "mean_after",
            "scale",
            "n_scaled",
            "n_clipped",
        }
        assert event["n_scaled"] > 0
        assert np.isclose(event["mean_after"], TARGET)

    initial = res["initial_weights"]
    final = res["weights"]
    conn = initial[:40, :40] > 0.0
    assert all(event["n_scaled"] == int(conn.sum()) for event in events)
    assert np.array_equal(final[:40, :40] > 0.0, conn)
    values = final[:40, :40][conn]
    assert np.all(values >= 0.0)
    assert np.all(values <= 0.1)
    assert np.isclose(float(values.mean()), TARGET)
    # Only the E->E block is scaled; inhibitory rows stay untouched.
    assert np.array_equal(final[40:, :], initial[40:, :])


def test_public_sparse_conductance_wrapper_supports_homeostasis():
    res = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, homeostasis_interval=30.0, homeostasis_target_mean=TARGET
    )
    assert sparse.isspmatrix_csr(res["weights"])
    assert sparse.isspmatrix_csr(res["initial_weights"])
    events = res["homeostasis_events"]
    assert [event["time_ms"] for event in events] == [30.0, 60.0, 90.0, 120.0, 150.0]
    for event in events:
        assert event["n_scaled"] > 0
        assert np.isclose(event["mean_after"], TARGET)
    initial = res["initial_weights"].toarray()
    final = res["weights"].toarray()
    conn = initial[:40, :40] > 0.0
    assert all(event["n_scaled"] == int(conn.sum()) for event in events)
    assert np.array_equal(final[:40, :40] > 0.0, conn)
    values = final[:40, :40][conn]
    assert np.all(values >= 0.0)
    assert np.all(values <= 0.1)
    assert np.isclose(float(values.mean()), TARGET)
    assert np.array_equal(final[40:, :], initial[40:, :])


def test_online_homeostasis_dense_and_sparse_agree():
    base = _sample_network_weights(40, 10, 0.1, 0.01, 0.05, 0, sparse_weights=False)
    common = dict(
        n_exc=40,
        n_inh=10,
        i_bg=1.2,
        duration=150.0,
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
        a_plus=0.001,
        a_minus=0.00105,
        tau_plus=20.0,
        tau_minus=20.0,
        w_min=0.0,
        w_max=0.1,
        homeostasis_interval=50.0,
        homeostasis_target_mean=TARGET,
    )
    dense = _simulate_conductance_stdp_dynamics(base.copy(), **common)
    sp = _simulate_conductance_stdp_dynamics(sparse.csr_matrix(base.copy()), **common)
    assert sparse.isspmatrix_csr(sp["weights"])
    for key in ("spike_times", "spike_neurons", "counts"):
        assert np.array_equal(dense[key], sp[key])
    assert np.allclose(dense["weights"], sp["weights"].toarray(), rtol=1e-12, atol=1e-12)
    assert len(dense["homeostasis_events"]) == len(sp["homeostasis_events"]) == 3
    for a, b in zip(dense["homeostasis_events"], sp["homeostasis_events"]):
        for key in (
            "time_ms",
            "step",
            "mean_before",
            "mean_after",
            "scale",
            "n_scaled",
            "n_clipped",
        ):
            assert np.isclose(a[key], b[key])


def test_online_scaling_scales_only_e_to_e_block_at_boundaries():
    res = simulate_lif_network_conductance_stdp(
        n_exc=8,
        n_inh=4,
        p_connect=0.5,
        g_exc=0.01,
        g_inh=0.05,
        i_bg=0.0,
        duration=20.0,
        dt=0.1,
        seed=0,
        a_plus=0.0,
        a_minus=0.0,
        homeostasis_interval=10.0,
        homeostasis_target_mean=TARGET,
    )
    events = res["homeostasis_events"]
    assert [event["time_ms"] for event in events] == [10.0, 20.0]
    assert np.isclose(events[0]["scale"], 2.0)
    assert np.isclose(events[1]["scale"], 1.0)
    initial = res["initial_weights"]
    final = res["weights"]
    assert np.allclose(final[:8, :8], TARGET * (initial[:8, :8] > 0.0))
    assert np.array_equal(final[:8, 8:], initial[:8, 8:])
    assert np.array_equal(final[8:, :], initial[8:, :])
    assert len(res["spike_times"]) == 0
    assert res["weight_updates"] == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"homeostasis_interval": 20.0},
        {"homeostasis_target_mean": 0.02},
        {"homeostasis_interval": -10.0, "homeostasis_target_mean": 0.02},
        {"homeostasis_interval": 0.0, "homeostasis_target_mean": 0.02},
        {"homeostasis_interval": 20.05, "homeostasis_target_mean": 0.02},
        {"homeostasis_interval": 20.0, "homeostasis_target_mean": 0.0},
        {"homeostasis_interval": 20.0, "homeostasis_target_mean": 0.15},
        {"homeostasis_interval": float("nan"), "homeostasis_target_mean": 0.02},
        {"homeostasis_interval": 20.0, "homeostasis_target_mean": float("inf")},
    ],
)
def test_online_homeostasis_invalid_parameters_raise(overrides):
    with pytest.raises(ValueError):
        simulate_lif_network_conductance_stdp(**SMALL, **overrides)


def test_online_homeostasis_target_below_w_min_raises():
    with pytest.raises(ValueError):
        simulate_lif_network_conductance_stdp(
            **SMALL,
            w_min=0.005,
            homeostasis_interval=20.0,
            homeostasis_target_mean=0.002,
        )


def test_online_homeostasis_controls_long_run_conductance_drift():
    long = dict(
        n_exc=30,
        n_inh=10,
        p_connect=0.2,
        duration=600.0,
        dt=0.1,
        seed=0,
        a_plus=0.02,
        a_minus=0.005,
    )
    free = simulate_lif_network_conductance_stdp(**long)
    ctrl = simulate_lif_network_conductance_stdp(
        **long, homeostasis_interval=100.0, homeostasis_target_mean=0.01
    )
    assert free["homeostasis_events"] == []
    assert len(ctrl["homeostasis_events"]) == 6
    free_mean = _e2e_mean(free["weights"], 30)
    ctrl_mean = _e2e_mean(ctrl["weights"], 30)
    assert abs(ctrl_mean - 0.01) < abs(free_mean - 0.01)
    assert np.isclose(ctrl_mean, 0.01, rtol=1e-9)
    assert np.all(np.isfinite(ctrl["weights"]))
    conn = ctrl["initial_weights"][:30, :30] > 0.0
    values = ctrl["weights"][:30, :30][conn]
    assert np.all(values >= 0.0)
    assert np.all(values <= 0.1)
