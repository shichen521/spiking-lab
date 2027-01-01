import numpy as np
import pytest

from spiking_lab.analysis import (
    fano_factor,
    firing_rates,
    isi_cv,
    population_rate_histogram,
    spike_counts,
)


def test_spike_counts_and_firing_rates():
    counts = spike_counts([0, 0, 2, 2, 2, 3], 4)
    assert list(counts) == [2, 0, 3, 1]
    rates, returned_counts = firing_rates([0, 0, 2, 2, 2, 3], 4, 1000.0)
    assert np.array_equal(returned_counts, counts)
    assert np.allclose(rates, [2.0, 0.0, 3.0, 1.0])


def test_isi_cv_regular_and_irregular():
    # neuron 0: regular 10 ms intervals -> CV 0
    # neuron 1: ISIs alternating 10 and 20 ms (mean 15, std 5) -> CV = 1/3
    # neuron 2: too few spikes -> nan
    times = [0.0, 10.0, 20.0, 30.0] + [0.0, 10.0, 30.0, 40.0, 60.0] + [0.0, 10.0]
    neurons = [0, 0, 0, 0] + [1, 1, 1, 1, 1] + [2, 2]
    cv = isi_cv(times, neurons, 3)
    assert np.isclose(cv[0], 0.0)
    assert np.isclose(cv[1], 1.0 / 3.0)
    assert np.isnan(cv[2])


def test_fano_factor_windowed():
    # neuron 0: 3 spikes in 4 windows of 10 ms -> counts [1, 1, 1, 0]
    # mean = 0.75, variance = 0.1875 -> Fano = 0.25
    # neuron 1: one spike -> counts [1, 0, 0, 0] -> Fano = 0.75
    # neuron 2: no spikes -> nan
    times = [5.0, 15.0, 25.0, 5.0]
    neurons = [0, 0, 0, 1]
    fano = fano_factor(times, neurons, 3, duration=40.0, bin_ms=10.0)
    assert np.isclose(fano[0], 0.25)
    assert np.isclose(fano[1], 0.75)
    assert np.isnan(fano[2])


def test_population_rate_histogram():
    # 10 neurons, 20 spikes in the first 1 ms bin in a 2 ms window
    times = [0.0] * 20 + [1.5]
    edges, rates = population_rate_histogram(
        times, population_size=10, duration=2.0, bin_ms=1.0
    )
    assert np.allclose(edges, [0.0, 1.0, 2.0])
    assert np.allclose(rates, [2000.0, 100.0])


def test_bin_edges_truncated_final_window():
    # duration 25 ms with 10 ms bins -> windows [0,10), [10,20), [20,25].
    # neuron 0 counts [1, 1, 0]: mean 2/3, variance 2/9 -> Fano 1/3.
    fano = fano_factor([1.0, 12.0], [0, 0], 1, duration=25.0, bin_ms=10.0)
    assert np.isclose(fano[0], 1.0 / 3.0)
    edges, rates = population_rate_histogram(
        [1.0, 12.0, 22.0], population_size=2, duration=25.0, bin_ms=10.0
    )
    assert np.allclose(edges, [0.0, 10.0, 20.0, 25.0])
    # Last bin is 5 ms wide: 1 spike / (0.005 s * 2 neurons) = 100 Hz.
    assert np.allclose(rates, [50.0, 50.0, 100.0])


def test_empty_inputs_and_nan_boundaries():
    assert list(spike_counts([], 3)) == [0, 0, 0]
    rates, counts = firing_rates([], 3, 1000.0)
    assert np.allclose(rates, 0.0)
    assert list(counts) == [0, 0, 0]

    # No neurons with spikes: CV is nan everywhere.
    assert np.all(np.isnan(isi_cv([], [], 3)))
    # Exactly three spikes -> two ISIs [10, 20] -> mean 15, std 5, CV 1/3.
    cv = isi_cv([0.0, 10.0, 30.0], [0, 0, 0], 1)
    assert np.isclose(cv[0], 1.0 / 3.0)
    # Simultaneous spikes -> mean ISI 0 -> CV undefined (nan).
    cv = isi_cv([0.0, 0.0, 0.0], [0, 0, 0], 1)
    assert np.isnan(cv[0])

    # Empty spike list -> zero-rate histogram over the full duration.
    edges, hist = population_rate_histogram(
        [], population_size=4, duration=30.0, bin_ms=10.0
    )
    assert np.allclose(edges, [0.0, 10.0, 20.0, 30.0])
    assert np.allclose(hist, 0.0)


def test_analysis_invalid_arguments():
    with pytest.raises(ValueError):
        firing_rates([0], 1, 0.0)
    with pytest.raises(ValueError):
        firing_rates([0], 1, -10.0)
    for kwargs in (
        {"duration": 0.0},
        {"duration": -1.0},
        {"bin_ms": 0.0},
        {"bin_ms": -2.0},
    ):
        with pytest.raises(ValueError):
            fano_factor(
                [1.0], [0], 1, **{"duration": 10.0, "bin_ms": 1.0, **kwargs}
            )
    for kwargs in (
        {"population_size": 0},
        {"population_size": -1},
        {"duration": 0.0},
        {"bin_ms": 0.0},
        {"bin_ms": -1.0},
    ):
        with pytest.raises(ValueError):
            population_rate_histogram(
                [1.0],
                **{"population_size": 2, "duration": 10.0, "bin_ms": 1.0, **kwargs},
            )
