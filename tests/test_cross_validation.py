"""Cross-checks against an independent simulator (skipped if brian2 absent)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_HAS_BRIAN2 = importlib.util.find_spec("brian2") is not None
requires_brian2 = pytest.mark.skipif(
    not _HAS_BRIAN2, reason="optional dependency brian2 is not installed"
)

from spiking_lab.models import (
    simulate_adex,
    simulate_hh,
    simulate_izhikevich,
    simulate_lif,
)
from spiking_lab.network import simulate_lif_network
from spiking_lab.stdp import stdp_pair_change


def _load_bench():
    bench = Path(__file__).resolve().parents[1] / "benchmarks" / "compare_brian2_lif.py"
    spec = importlib.util.spec_from_file_location("compare_brian2_lif", bench)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@requires_brian2
def test_lif_matches_brian2_euler():
    mod = _load_bench()
    n, dt, i_na = 2000, 0.1, 1.5
    ours = simulate_lif(np.full(n, i_na), dt=dt)
    v_ref, spikes_ref = mod.brian2_lif(n=n, dt_ms=dt, i_na=i_na)

    assert np.max(np.abs(np.asarray(ours["v"]) - v_ref)) < 1e-9
    assert len(ours["spike_times"]) == len(spikes_ref) == 7
    assert np.max(np.abs(ours["spike_times"] - spikes_ref)) < 1e-9


@requires_brian2
def test_izhikevich_matches_brian2_euler():
    mod = _load_bench()
    n, dt, i_value = 4000, 0.1, 10.0
    ours = simulate_izhikevich(np.full(n, i_value), dt=dt)
    v_ref, u_ref, spikes_ref = mod.brian2_izhikevich(n=n, dt_ms=dt, i_value=i_value)

    assert np.max(np.abs(np.asarray(ours["v"]) - v_ref)) < 1e-9
    assert np.max(np.abs(np.asarray(ours["u"]) - u_ref)) < 1e-9
    assert len(ours["spike_times"]) == len(spikes_ref) == 10
    assert np.max(np.abs(ours["spike_times"] - spikes_ref)) < 1e-9


@requires_brian2
def test_hh_matches_brian2_rk4():
    mod = _load_bench()
    n, dt, i_ext = 10000, 0.01, 10.0
    ours = simulate_hh(np.full(n, i_ext), dt=dt)
    v_ref, spikes_ref = mod.brian2_hh(n_neurons=n, dt_ms=dt, i_ext=i_ext)

    assert np.max(np.abs(np.asarray(ours["v"]) - v_ref)) < 1e-9
    assert len(ours["spike_times"]) == len(spikes_ref) == 7
    assert np.max(np.abs(ours["spike_times"] - spikes_ref)) < 1e-9


@requires_brian2
def test_adex_matches_brian2_euler():
    mod = _load_bench()
    n_neurons, dt_ms, current_pA = 5000, 0.1, 700.0
    ours = simulate_adex(np.full(n_neurons, current_pA), dt=dt_ms)
    v_ref, w_ref, spikes_ref = mod.brian2_adex(
        n_neurons=n_neurons, dt_ms=dt_ms, current_pA=current_pA
    )

    assert np.max(np.abs(np.asarray(ours["v"]) - v_ref)) < 1e-9
    assert np.max(np.abs(np.asarray(ours["w"]) - w_ref)) < 1e-9
    assert len(ours["spike_times"]) == len(spikes_ref) == 5
    assert np.max(np.abs(ours["spike_times"] - spikes_ref)) < 1e-9


@requires_brian2
def test_stdp_pair_matches_brian2():
    mod = _load_bench()
    for dt_ms in (10.0, -10.0):
        ours = 0.5 + stdp_pair_change(dt_ms)
        ref = mod.brian2_stdp_pair(dt_ms)
        assert abs(ours - ref) < 1e-9


@requires_brian2
def test_lif_network_matches_brian2_euler():
    bench = Path(__file__).resolve().parents[1] / "benchmarks" / "compare_brian2_network.py"
    spec = importlib.util.spec_from_file_location("compare_brian2_network", bench)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    params = dict(mod.NETWORK_KW, n_exc=40, n_inh=10, duration=200.0)
    ours = simulate_lif_network(**params)
    t_ref, n_ref = mod.brian2_lif_network(ours["weights"], params)
    t_ours, n_ours = mod._sorted_spikes(ours["spike_times"], ours["spike_neurons"])

    assert t_ours.size == t_ref.size > 0
    assert np.array_equal(n_ours, n_ref)
    assert np.max(np.abs(t_ours - t_ref)) < 1e-9
    expected_counts = np.bincount(n_ref, minlength=ours["counts"].size)
    assert np.array_equal(ours["counts"], expected_counts)


@requires_brian2
def test_lif_network_statistics_match_brian2():
    benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"

    def _load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    net = _load(benchmarks / "compare_brian2_network.py", "compare_brian2_network_stats_net")
    stats = _load(
        benchmarks / "compare_brian2_network_stats.py",
        "compare_brian2_network_stats_bench",
    )

    params = dict(net.NETWORK_KW, n_exc=40, n_inh=10, duration=200.0)
    ours = simulate_lif_network(**params)
    t_ref, n_ref = net.brian2_lif_network(ours["weights"], params)
    t_ours, n_ours = net._sorted_spikes(ours["spike_times"], ours["spike_neurons"])
    n_total = ours["counts"].size

    s_ours = stats.compute_summary_stats(
        t_ours, n_ours, n_total, params["duration"], bin_ms=10.0
    )
    s_ref = stats.compute_summary_stats(
        t_ref, n_ref, n_total, params["duration"], bin_ms=10.0
    )
    comparison = stats.compare_summary_stats(s_ours, s_ref)
    assert comparison["passed"] is True
    assert s_ours["mean_rate_hz"] > 0
    assert np.all(np.isfinite(s_ours["rate_hist_hz"]))
    assert np.any(np.isfinite(s_ours["fano"]))
    assert np.any(np.isfinite(s_ours["cv"]))

    # The comparator must reject a perturbed histogram (guards against a
    # vacuous pass when both simulators produce the same input).
    s_bad = dict(s_ref)
    s_bad["rate_hist_hz"] = s_ref["rate_hist_hz"].copy()
    s_bad["rate_hist_hz"][0] += 1.0
    assert stats.compare_summary_stats(s_ours, s_bad)["passed"] is False


@requires_brian2
def test_lif_network_conductance_matches_brian2_euler():
    bench = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "compare_brian2_conductance.py"
    )
    spec = importlib.util.spec_from_file_location("compare_brian2_conductance", bench)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    from spiking_lab.network import simulate_lif_network_conductance

    params = dict(mod.CONDUCTANCE_KW, n_exc=40, n_inh=10, duration=200.0)
    ours = simulate_lif_network_conductance(**params)
    t_ref, n_ref = mod.brian2_lif_network_conductance(ours["weights"], params)
    t_ours, n_ours = mod._sorted_spikes(ours["spike_times"], ours["spike_neurons"])

    assert t_ours.size == t_ref.size > 0
    assert np.array_equal(n_ours, n_ref)
    assert np.max(np.abs(t_ours - t_ref)) < 1e-9
    expected_counts = np.bincount(n_ref, minlength=ours["counts"].size)
    assert np.array_equal(ours["counts"], expected_counts)
    assert np.max(np.abs(n_ours - n_ref)) == 0
