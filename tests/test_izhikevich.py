import numpy as np

from spiking_lab.models import simulate_izhikevich


def test_izhikevich_silent_without_input():
    n = 2000  # 200 ms at dt=0.1
    res = simulate_izhikevich(np.zeros(n), dt=0.1)
    assert res["spike_count"] == 0
    assert np.all(res["v"] < 30.0)
    assert -75.0 < res["v"][-1] < -60.0


def test_izhikevich_tonic_spiking():
    n = 2000  # 200 ms
    res = simulate_izhikevich(np.full(n, 10.0), dt=0.1)
    assert res["spike_count"] >= 3
    isi = np.diff(res["spike_times"])
    assert np.all(isi > 0)


def test_izhikevich_deterministic():
    n = 2000
    a = simulate_izhikevich(np.full(n, 10.0), dt=0.1)
    b = simulate_izhikevich(np.full(n, 10.0), dt=0.1)
    assert np.array_equal(a["v"], b["v"])
    assert a["spike_count"] == b["spike_count"]
