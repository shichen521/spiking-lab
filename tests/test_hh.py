import numpy as np

from spiking_lab.models import simulate_hh


def test_hh_resting_potential():
    n = 4000  # 40 ms at dt=0.01
    res = simulate_hh(np.zeros(n), dt=0.01)
    assert res["spike_count"] == 0
    assert -66.0 < res["v"][-1] < -64.0


def test_hh_sustained_current_elicits_spikes():
    n = 10000  # 100 ms
    res = simulate_hh(np.full(n, 10.0), dt=0.01)
    assert res["spike_count"] >= 1
    # spike peaks should overshoot 0 mV
    assert res["v"].max() > 0.0


def test_hh_deterministic():
    n = 5000
    a = simulate_hh(np.full(n, 10.0), dt=0.01)
    b = simulate_hh(np.full(n, 10.0), dt=0.01)
    assert np.array_equal(a["v"], b["v"])
    assert a["spike_count"] == b["spike_count"]
