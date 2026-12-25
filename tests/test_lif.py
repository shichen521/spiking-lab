import numpy as np

from spiking_lab.models import simulate_lif


def test_lif_silent_without_input():
    n = 2000  # 200 ms at dt=0.1
    res = simulate_lif(np.zeros(n), dt=0.1)
    assert res["spike_count"] == 0
    assert np.allclose(res["v"], -65.0)


def test_lif_tonic_spiking_with_sustained_input():
    n = 4000  # 400 ms
    res = simulate_lif(np.full(n, 1.5), dt=0.1, r_m=10.0)
    assert res["spike_count"] >= 10
    # mean inter-spike interval should be close to 20 ms for strong drive
    isi = np.diff(res["spike_times"])
    assert np.all(isi > 0)


def test_lif_fixed_seed_reproducible():
    n = 2000
    a = simulate_lif(np.full(n, 1.2), dt=0.1, noise_std=0.2, seed=7)
    b = simulate_lif(np.full(n, 1.2), dt=0.1, noise_std=0.2, seed=7)
    c = simulate_lif(np.full(n, 1.2), dt=0.1, noise_std=0.2, seed=8)
    assert np.array_equal(a["v"], b["v"])
    assert a["spike_count"] == b["spike_count"]
    assert not np.array_equal(a["v"], c["v"])
