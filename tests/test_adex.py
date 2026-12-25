import numpy as np

from spiking_lab.models import simulate_adex


def test_adex_spikes_and_adaptation_current():
    res = simulate_adex(np.full(10000, 700.0))
    assert res["spike_count"] == 9
    assert res["spike_times"][0] == 24.8
    assert res["w"].max() > 200.0
    assert res["v"].min() >= -70.6


def test_adex_adaptation_reduces_firing():
    without = simulate_adex(np.full(10000, 700.0), b=0.0)
    with_b = simulate_adex(np.full(10000, 700.0))
    assert without["spike_count"] == 30
    assert with_b["spike_count"] == 9
    assert with_b["spike_count"] < without["spike_count"]


def test_adex_quiescent_and_reproducible():
    quiet = simulate_adex(np.zeros(1000))
    assert quiet["spike_count"] == 0
    a = simulate_adex(np.full(2000, 700.0), noise_std=10.0, seed=3)
    b = simulate_adex(np.full(2000, 700.0), noise_std=10.0, seed=3)
    assert np.array_equal(a["spike_times"], b["spike_times"])
    assert np.allclose(a["v"], b["v"])
