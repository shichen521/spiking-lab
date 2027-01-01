"""Tests for the deterministic LIF network simulation."""

import numpy as np
import pytest

from spiking_lab.network import simulate_lif_network


NETWORK_KW = dict(
    n_exc=40,
    n_inh=10,
    p_connect=0.1,
    weight_exc=0.1,
    weight_inh=0.5,
    i_bg=1.2,
    duration=200.0,
    dt=0.1,
    seed=0,
)


def test_network_output_shapes_and_rates():
    res = simulate_lif_network(**NETWORK_KW)
    times = res["spike_times"]
    neurons = res["spike_neurons"]
    n_total = 50
    assert times.shape == neurons.shape
    assert times.size > 0
    assert np.all((times >= 0.0) & (times < NETWORK_KW["duration"]))
    assert np.all((neurons >= 0) & (neurons < n_total))
    assert res["counts"].sum() == times.size
    assert res["rates"].shape == (n_total,)
    assert np.allclose(res["rates"], res["counts"] / (NETWORK_KW["duration"] / 1000.0))
    assert res["weights"].shape == (n_total, n_total)
    assert np.all(res["weights"][NETWORK_KW["n_exc"]:, :] <= 0.0)
    assert np.any(res["weights"][NETWORK_KW["n_exc"]:, :] < 0.0)
    assert np.all(res["rates"] >= 0.0)


def test_network_reproducible_with_seed():
    res1 = simulate_lif_network(**NETWORK_KW)
    res2 = simulate_lif_network(**NETWORK_KW)
    assert np.array_equal(res1["spike_times"], res2["spike_times"])
    assert np.array_equal(res1["spike_neurons"], res2["spike_neurons"])
    assert np.array_equal(res1["weights"], res2["weights"])
    res3 = simulate_lif_network(**{**NETWORK_KW, "seed": 1})
    assert not np.array_equal(res1["weights"], res3["weights"])


def test_network_no_input_is_quiescent():
    res = simulate_lif_network(
        n_exc=20, n_inh=5, i_bg=0.0, duration=100.0, seed=3
    )
    assert res["spike_times"].size == 0
    assert res["rates"].sum() == 0.0


def test_network_invalid_arguments():
    with pytest.raises(ValueError):
        simulate_lif_network(n_exc=0, n_inh=0)
    with pytest.raises(ValueError):
        simulate_lif_network(dt=0.0)
    with pytest.raises(ValueError):
        simulate_lif_network(duration=-1.0)
    for kwargs in (
        {"n_exc": -1, "n_inh": 5},
        {"n_exc": 5, "n_inh": -1},
        {"p_connect": 1.5},
        {"p_connect": -0.1},
        {"tau_m": 0.0},
        {"tau_syn": -1.0},
        {"t_ref": -0.1},
        {"weight_exc": -0.1},
        {"weight_inh": -0.5},
    ):
        with pytest.raises(ValueError):
            simulate_lif_network(**kwargs)
