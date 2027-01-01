"""Summary statistics for spike trains.

All time arguments are in ms, firing rates are in Hz. Functions do not
depend on the simulator internals and can be used with any spike list
produced by :mod:`spiking_lab`.
"""

from __future__ import annotations

import numpy as np


def _bin_edges(duration: float, bin_ms: float) -> np.ndarray:
    """Bin edges from 0 to ``duration``; the final window may be truncated."""
    n_full = int(np.floor(duration / bin_ms + 1e-9))
    edges = np.arange(n_full + 1, dtype=float) * bin_ms
    if duration - edges[-1] > 1e-9 * max(1.0, duration):
        edges = np.append(edges, duration)
    else:
        edges[-1] = duration
    return edges


def spike_counts(spike_neurons, n_neurons: int) -> np.ndarray:
    """Return the number of spikes per neuron (length ``n_neurons``)."""
    neurons = np.asarray(spike_neurons, dtype=int)
    if neurons.size == 0:
        return np.zeros(n_neurons, dtype=int)
    return np.bincount(neurons, minlength=n_neurons)


def firing_rates(spike_neurons, n_neurons: int, duration: float):
    """Return per-neuron firing rates (Hz) and spike counts."""
    counts = spike_counts(spike_neurons, n_neurons)
    if duration <= 0:
        raise ValueError("duration must be positive")
    return counts / (duration / 1000.0), counts


def isi_cv(spike_times, spike_neurons, n_neurons: int) -> np.ndarray:
    """Return the coefficient of variation of ISIs for every neuron.

    Neurons with fewer than three spikes get ``nan`` (two spikes define a
    single ISI whose standard deviation is undefined).
    """
    times = np.asarray(spike_times, dtype=float)
    neurons = np.asarray(spike_neurons, dtype=int)
    cv = np.full(n_neurons, np.nan)
    for idx in range(n_neurons):
        t = np.sort(times[neurons == idx])
        if t.size < 3:
            continue
        isi = np.diff(t)
        mean = float(isi.mean())
        if mean > 0:
            cv[idx] = float(isi.std() / mean)
    return cv


def fano_factor(
    spike_times,
    spike_neurons,
    n_neurons: int,
    duration: float,
    bin_ms: float = 10.0,
) -> np.ndarray:
    """Return the windowed Fano factor (variance / mean) for every neuron.

    Spike counts are binned in non-overlapping windows of ``bin_ms``; if
    ``duration`` is not a multiple of ``bin_ms``, the final window is
    truncated at ``duration``. Neurons without any spike get ``nan``.
    """
    if duration <= 0 or bin_ms <= 0:
        raise ValueError("duration and bin_ms must be positive")
    times = np.asarray(spike_times, dtype=float)
    neurons = np.asarray(spike_neurons, dtype=int)
    edges = _bin_edges(duration, bin_ms)
    fano = np.full(n_neurons, np.nan)
    for idx in range(n_neurons):
        t = times[neurons == idx]
        if t.size == 0:
            continue
        counts, _ = np.histogram(t, bins=edges)
        mean = float(counts.mean())
        if mean > 0:
            fano[idx] = float(counts.var() / mean)
    return fano


def population_rate_histogram(
    spike_times,
    population_size: int,
    duration: float,
    bin_ms: float = 1.0,
):
    """Return ``(edges, rates_hz)`` of the population rate histogram.

    ``rates_hz`` is the mean firing rate of a single neuron in each bin
    (spikes per bin divided by bin width and population size), so it can be
    compared directly with single-neuron firing rates. If ``duration`` is
    not a multiple of ``bin_ms``, the final window is truncated at
    ``duration``.
    """
    if population_size <= 0:
        raise ValueError("population_size must be positive")
    if duration <= 0 or bin_ms <= 0:
        raise ValueError("duration and bin_ms must be positive")
    times = np.asarray(spike_times, dtype=float)
    edges = _bin_edges(duration, bin_ms)
    counts, edges = np.histogram(times, bins=edges)
    widths_s = np.diff(edges) / 1000.0
    rates_hz = counts / (widths_s * population_size)
    return edges, rates_hz
