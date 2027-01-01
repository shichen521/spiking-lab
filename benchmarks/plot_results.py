"""Plot benchmark figures (PNG) from the saved JSON results."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
OUT = ROOT / "docs" / "images"


def _plot_network_stdp_diagnostics(json_name, png_name, title):
    data = json.loads((RESULTS / json_name).read_text(encoding="utf-8"))
    diag = data["diagnostics"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, label, time_key, neuron_key in (
        (axes[0, 0], "baseline", "baseline_time_ms", "baseline_neurons"),
        (axes[0, 1], "STDP", "stdp_time_ms", "stdp_neurons"),
    ):
        ax.scatter(
            diag[time_key],
            diag[neuron_key],
            s=4,
            alpha=0.65,
            linewidths=0,
        )
        ax.set_xlim(0.0, diag["duration_ms"])
        ax.set_ylim(-1, diag["n_neurons"])
        ax.set_title(f"{title}: {label} raster")
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("neuron index")
        ax.grid(alpha=0.2)

    bin_ms = float(diag["bin_ms"])
    edges = np.arange(0.0, float(diag["duration_ms"]) + bin_ms, bin_ms)
    rate_ax = axes[1, 0]
    for label, time_key, color in (
        ("baseline", "baseline_time_ms", "tab:blue"),
        ("STDP", "stdp_time_ms", "tab:orange"),
    ):
        counts, _ = np.histogram(
            np.asarray(diag[time_key], dtype=float), bins=edges
        )
        rate_hz = counts / (bin_ms / 1000.0) / float(diag["n_neurons"])
        rate_ax.step(edges[:-1], rate_hz, where="post", label=label, color=color)
    rate_ax.set_title(f"{title}: population rate ({bin_ms:g} ms bins)")
    rate_ax.set_xlabel("time (ms)")
    rate_ax.set_ylabel("rate (Hz)")
    rate_ax.legend()
    rate_ax.grid(alpha=0.2)

    weight_ax = axes[1, 1]
    if "initial_exc_weights_uS" in diag:
        weight_unit = "uS"
        weight_label = "peak conductance (uS)"
    else:
        weight_unit = "nA"
        weight_label = "synaptic weight (nA)"
    initial = np.asarray(
        diag[f"initial_exc_weights_{weight_unit}"], dtype=float
    )
    final = np.asarray(diag[f"final_exc_weights_{weight_unit}"], dtype=float)
    lo = float(min(initial.min(), final.min()))
    hi = float(max(initial.max(), final.max()))
    bins = np.linspace(lo, hi if hi > lo else lo + 1e-6, 25)
    weight_ax.hist(initial, bins=bins, alpha=0.55, label="initial", color="tab:gray")
    weight_ax.hist(final, bins=bins, alpha=0.65, label="after STDP", color="tab:green")
    weight_ax.set_title(f"{title}: plastic excitatory weights")
    weight_ax.set_xlabel(weight_label)
    weight_ax.set_ylabel("synapse count")
    weight_ax.legend()
    weight_ax.grid(alpha=0.2)

    fig.suptitle(f"{title} network STDP diagnostics")
    fig.tight_layout()
    fig.savefig(OUT / png_name, dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    fi = json.loads((RESULTS / "fi_curve.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, name in zip(axes, ("lif", "izhikevich", "hh")):
        rows = fi[name]
        ax.plot([r["I"] for r in rows], [r["rate_hz"] for r in rows], marker="o")
        ax.set_title(f"{name} f-I curve")
        ax.set_xlabel("I")
        ax.set_ylabel("rate (Hz)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fi_curves.png", dpi=130)
    plt.close(fig)

    stdp = json.loads((RESULTS / "toy_stdp.json").read_text(encoding="utf-8"))
    trace = stdp["trace"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([h["trial"] for h in trace], [h["w"][0] for h in trace],
            label="preferred synapse")
    ax.plot([h["trial"] for h in trace], [h["w"][1] for h in trace],
            label="non-preferred synapse")
    ax.legend()
    ax.set_xlabel("trial")
    ax.set_ylabel("weight")
    ax.set_title("STDP associative learning")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "stdp_learning.png", dpi=130)
    plt.close(fig)

    task = json.loads((RESULTS / "toy_task.json").read_text(encoding="utf-8"))
    h = task["history"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([x["trial"] for x in h], [x["w"][0] for x in h], label="synapse 0 (cue A)")
    ax.plot([x["trial"] for x in h], [x["w"][1] for x in h], label="synapse 1 (cue B)")
    ax.legend()
    ax.set_xlabel("trial")
    ax.set_ylabel("weight")
    ax.set_title("SNN cue-learning toy task")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "toy_task.png", dpi=130)
    plt.close(fig)


    conv = json.loads((RESULTS / "dt_convergence.json").read_text(encoding="utf-8"))
    rows = conv["rows"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog([r["dt_ms"] for r in rows], [r["abs_error_mV"] for r in rows], "o-")
    ax.set_xlabel("dt (ms)")
    ax.set_ylabel("|V(20 ms) - V_ref| (mV)")
    ax.set_title("HH RK4 temporal convergence")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "dt_convergence.png", dpi=130)
    plt.close(fig)

    ana = json.loads((RESULTS / "lif_analytic.json").read_text(encoding="utf-8"))
    arows = ana["rows"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["I"] for r in arows], [r["rate_hz"] for r in arows], "o-", label="simulated")
    ax.plot([r["I"] for r in arows], [r["analytic_rate_hz"] for r in arows], "x--", label="analytic")
    ax.set_xlabel("I (nA)")
    ax.set_ylabel("rate (Hz)")
    ax.set_title("LIF f-I: simulation vs closed form")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "lif_analytic.png", dpi=130)
    plt.close(fig)

    adex = json.loads((RESULTS / "adex_adaptation.json").read_text(encoding="utf-8"))
    xrows = adex["rows"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["I_pA"] for r in xrows], [r["rate_hz_no_adapt"] for r in xrows], "o-", label="b=0")
    ax.plot([r["I_pA"] for r in xrows], [r["rate_hz_adapt"] for r in xrows], "s--", label="b=80.5 pA")
    ax.set_xlabel("I (pA)")
    ax.set_ylabel("firing rate (Hz)")
    ax.set_title("AdEx adaptation: rate vs input current (1000 ms)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "adex_adaptation.png", dpi=130)
    plt.close(fig)

    _plot_network_stdp_diagnostics(
        "network_conductance_stdp_demo.json",
        "network_conductance_stdp_diagnostics.png",
        "Dense conductance LIF",
    )
    _plot_network_stdp_diagnostics(
        "network_conductance_stdp_sparse_demo.json",
        "network_conductance_stdp_sparse_diagnostics.png",
        "Sparse CSR conductance LIF",
    )
    _plot_network_stdp_diagnostics(
        "network_stdp_demo.json",
        "network_stdp_diagnostics.png",
        "Dense current-based LIF",
    )
    _plot_network_stdp_diagnostics(
        "network_stdp_sparse_demo.json",
        "network_stdp_sparse_diagnostics.png",
        "Sparse CSR current-based LIF",
    )

    print("figures written to", OUT)


if __name__ == "__main__":
    sys.exit(main())
