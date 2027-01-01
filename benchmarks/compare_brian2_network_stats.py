"""Cross-validate network summary statistics against Brian2.

Runs the recurrent LIF network of ``compare_brian2_network.py`` in both
simulators, then computes the population mean rate, the population rate
histogram, per-neuron windowed Fano factor and per-neuron ISI CV with
``spiking_lab.analysis`` on each simulator's spike train.  The two sets of
statistics must agree within ``TOL``; this verifies that the analysis
pipeline is fed independently produced spike trains and that the derived
network-level metrics are simulator-independent.

Requires an importable ``brian2`` (``pip install brian2``).  Run from the
repository root with ``python benchmarks/compare_brian2_network_stats.py``.
Writes ``benchmarks/results/brian2_network_stats_crosscheck.json`` and exits
non-zero if the statistics disagree.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_brian2_network import NETWORK_KW, _sorted_spikes, brian2_lif_network
from spiking_lab.analysis import (
    fano_factor,
    firing_rates,
    isi_cv,
    population_rate_histogram,
)
from spiking_lab.network import simulate_lif_network

TOL = 1e-9


def compute_summary_stats(
    spike_times,
    spike_neurons,
    n_neurons: int,
    duration: float,
    bin_ms: float = 10.0,
) -> dict:
    """Compute network-level summary statistics from one spike train set."""
    times = np.asarray(spike_times, dtype=float)
    neurons = np.asarray(spike_neurons, dtype=int)
    edges, rate_hist = population_rate_histogram(
        times, n_neurons, duration, bin_ms=bin_ms
    )
    rates, counts = firing_rates(neurons, n_neurons, duration)
    fano = fano_factor(times, neurons, n_neurons, duration, bin_ms=bin_ms)
    cv = isi_cv(times, neurons, n_neurons)
    return {
        "n_neurons": int(n_neurons),
        "duration_ms": float(duration),
        "bin_ms": float(bin_ms),
        "mean_rate_hz": float(rates.mean()),
        "counts": counts,
        "edges_ms": edges,
        "rate_hist_hz": rate_hist,
        "fano": fano,
        "cv": cv,
    }


def _masked_diff(ours, brian2):
    """Compare two float arrays that may contain paired NaNs."""
    x = np.asarray(ours, dtype=float)
    y = np.asarray(brian2, dtype=float)
    if x.shape != y.shape:
        return False, None, False
    nan_match = bool(np.array_equal(np.isnan(x), np.isnan(y)))
    mask = ~np.isnan(x) & ~np.isnan(y)
    max_diff = float(np.max(np.abs(x[mask] - y[mask]))) if mask.any() else 0.0
    return nan_match, max_diff, True


def compare_summary_stats(ours: dict, brian2: dict, tol: float = TOL) -> dict:
    """Compare two ``compute_summary_stats`` results within ``tol``."""
    nan_rate_match = bool(
        np.isfinite(ours["mean_rate_hz"]) == np.isfinite(brian2["mean_rate_hz"])
    )
    rate_diff = (
        abs(float(ours["mean_rate_hz"]) - float(brian2["mean_rate_hz"]))
        if nan_rate_match
        else None
    )
    mean_rate_match = bool(
        nan_rate_match
        and (
            rate_diff is not None
            and (np.isnan(rate_diff) or rate_diff <= tol)
        )
    )

    edges_match = bool(
        ours["edges_ms"].shape == brian2["edges_ms"].shape
        and np.allclose(ours["edges_ms"], brian2["edges_ms"], rtol=0.0, atol=0.0)
    )
    rate_hist_match, rate_hist_diff, rate_hist_shape_ok = _masked_diff(
        ours["rate_hist_hz"], brian2["rate_hist_hz"]
    )
    hist_match = bool(edges_match and rate_hist_shape_ok and rate_hist_match
                      and rate_hist_diff is not None and rate_hist_diff <= tol)

    fano_nan_match, fano_diff, fano_shape_ok = _masked_diff(ours["fano"], brian2["fano"])
    fano_mask_o = np.isfinite(ours["fano"])
    fano_mask_r = np.isfinite(brian2["fano"])
    fano_n = int(fano_mask_o.sum())
    fano_mean_o = float(np.mean(ours["fano"][fano_mask_o])) if fano_n else None
    fano_mean_r = float(np.mean(brian2["fano"][fano_mask_r])) if fano_n else None
    fano_match = bool(
        fano_shape_ok
        and fano_nan_match
        and fano_n == int(fano_mask_r.sum())
        and fano_diff is not None
        and fano_diff <= tol
    )

    cv_nan_match, cv_diff, cv_shape_ok = _masked_diff(ours["cv"], brian2["cv"])
    cv_mask_o = np.isfinite(ours["cv"])
    cv_mask_r = np.isfinite(brian2["cv"])
    cv_n = int(cv_mask_o.sum())
    cv_mean_o = float(np.mean(ours["cv"][cv_mask_o])) if cv_n else None
    cv_mean_r = float(np.mean(brian2["cv"][cv_mask_r])) if cv_n else None
    cv_match = bool(
        cv_shape_ok
        and cv_nan_match
        and cv_n == int(cv_mask_r.sum())
        and cv_diff is not None
        and cv_diff <= tol
    )

    passed = bool(mean_rate_match and hist_match and fano_match and cv_match)
    return {
        "passed": passed,
        "tolerance": float(tol),
        "population_mean_rate_hz": {
            "ours": float(ours["mean_rate_hz"]),
            "brian2": float(brian2["mean_rate_hz"]),
            "abs_diff": rate_diff,
            "match": mean_rate_match,
        },
        "population_rate_histogram": {
            "bin_ms": float(ours["bin_ms"]),
            "n_bins": int(ours["rate_hist_hz"].size),
            "edges_match": edges_match,
            "max_abs_diff_hz": rate_hist_diff,
            "match": hist_match,
        },
        "fano_factor": {
            "bin_ms": float(ours["bin_ms"]),
            "n_neurons_with_spikes": fano_n,
            "ours_mean": fano_mean_o,
            "brian2_mean": fano_mean_r,
            "max_abs_diff": fano_diff,
            "match": fano_match,
        },
        "isi_cv": {
            "n_neurons_ge3_spikes": cv_n,
            "ours_mean": cv_mean_o,
            "brian2_mean": cv_mean_r,
            "max_abs_diff": cv_diff,
            "match": cv_match,
        },
    }


def main() -> int:
    import brian2

    params = NETWORK_KW
    ours = simulate_lif_network(**params)
    t_ours, n_ours = _sorted_spikes(ours["spike_times"], ours["spike_neurons"])
    t_ref, n_ref = brian2_lif_network(ours["weights"], params)
    n_total = ours["counts"].size

    stats_ours = compute_summary_stats(
        t_ours, n_ours, n_total, params["duration"], bin_ms=10.0
    )
    stats_ref = compute_summary_stats(
        t_ref, n_ref, n_total, params["duration"], bin_ms=10.0
    )
    comparison = compare_summary_stats(stats_ours, stats_ref, tol=TOL)
    passed = bool(comparison["passed"])

    result = {
        "passed": passed,
        "brian2_version": brian2.__version__,
        "params": {
            k: (float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else v)
            for k, v in params.items()
        },
        "ours_spike_count": int(t_ours.size),
        "brian2_spike_count": int(t_ref.size),
        "metrics": comparison,
    }
    out = Path(__file__).resolve().parent / "results" / "brian2_network_stats_crosscheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    m = comparison
    print(
        f"{'PASS' if passed else 'FAIL'}: mean_rate ours={m['population_mean_rate_hz']['ours']:.6f} "
        f"brian2={m['population_mean_rate_hz']['brian2']:.6f} Hz "
        f"hist_max_diff={m['population_rate_histogram']['max_abs_diff_hz']} "
        f"fano_mean={m['fano_factor']['ours_mean']:.6f} "
        f"isi_cv_mean={m['isi_cv']['ours_mean']:.6f} -> {out}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
