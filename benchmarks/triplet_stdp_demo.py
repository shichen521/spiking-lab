"""Demo: all-to-all triplet STDP in the current-based LIF network.

Runs the dense 80E+20I current-based LIF network STDP benchmark across five
background-drive levels (``i_bg`` 1.1 .. 1.6) and compares pair-based STDP with
the optional all-to-all triplet rule (``a3_plus=0.0062``, ``a3_minus=0.00023``,
slow traces ``tau_plus_triplet=101 ms``, ``tau_minus_triplet=110 ms``, following
Pfister & Gerstner 2006 and the NEST ``stdp_triplet_synapse`` defaults). It also
runs the sparse CSR simulator at the default drive to confirm the same
qualitative amplification.

Saves the metrics and config to ``benchmarks/results/triplet_stdp_demo.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spiking_lab.plasticity import (  # noqa: E402
    simulate_lif_network_stdp,
    simulate_lif_network_stdp_sparse,
)

N_EXC, N_INH = 80, 20
CONFIG = {
    "n_exc": N_EXC,
    "n_inh": N_INH,
    "p_connect": 0.1,
    "i_bg": 1.2,
    "duration": 300.0,
    "dt": 0.1,
    "seed": 0,
    "a_plus": 0.01,
    "a_minus": 0.0105,
    "tau_plus": 20.0,
    "tau_minus": 20.0,
    "w_min": 0.0,
    "w_max": 1.0,
}
TRIPLET = {
    "a3_plus": 0.0062,
    "a3_minus": 0.00023,
    "tau_plus_triplet": 101.0,
    "tau_minus_triplet": 110.0,
}
DRIVES = [1.1, 1.2, 1.3, 1.4, 1.6]


def _to_dense(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value, dtype=float)


def _metrics(result) -> dict:
    initial = _to_dense(result["initial_weights"])
    final = _to_dense(result["weights"])
    delta = _to_dense(result["weight_delta"])
    init_e2e = initial[:N_EXC, :N_EXC]
    final_e2e = final[:N_EXC, :N_EXC]
    delta_e2e = delta[:N_EXC, :N_EXC]
    conn = init_e2e > 0.0
    d = delta_e2e[conn]
    values = final_e2e[conn]
    return {
        "spikes": int(len(result["spike_times"])),
        "mean_rate_hz": float(result["rates"].mean()),
        "weight_updates": int(result["weight_updates"]),
        "e2e_initial_connections": int(conn.sum()),
        "e2e_initial_mean_nA": float(init_e2e[conn].mean()),
        "e2e_final_mean_nA": float(values.mean()),
        "e2e_mean_delta_nA": float(d.mean()),
        "e2e_sum_delta_nA": float(d.sum()),
        "e2e_mean_abs_delta_nA": float(np.abs(d).mean()),
        "e2e_max_delta_nA": float(d.max()),
        "e2e_min_delta_nA": float(d.min()),
        "e2e_final_min_nA": float(values.min()),
        "e2e_final_max_nA": float(values.max()),
        "fraction_at_w_max": float(
            np.mean(np.isclose(values, CONFIG["w_max"]))
        ),
        "zero_connections_preserved": bool(np.all(final_e2e[~conn] == 0.0)),
        "inhibitory_rows_unchanged": bool(
            np.array_equal(final[N_EXC:, :], initial[N_EXC:, :])
        ),
        "all_finite": bool(np.all(np.isfinite(final))),
    }


def main() -> None:
    sweep = []
    for i_bg in DRIVES:
        config = {**CONFIG, "i_bg": i_bg}
        pair = simulate_lif_network_stdp(**config)
        triplet = simulate_lif_network_stdp(**config, **TRIPLET)
        pair_metrics = _metrics(pair)
        triplet_metrics = _metrics(triplet)
        mean_abs_ratio = (
            triplet_metrics["e2e_mean_abs_delta_nA"]
            / pair_metrics["e2e_mean_abs_delta_nA"]
        )
        sum_delta_ratio = (
            triplet_metrics["e2e_sum_delta_nA"] / pair_metrics["e2e_sum_delta_nA"]
        )
        sweep.append(
            {
                "i_bg": i_bg,
                "pair": pair_metrics,
                "triplet": triplet_metrics,
                "mean_abs_delta_ratio_triplet_over_pair": float(mean_abs_ratio),
                "sum_delta_ratio_triplet_over_pair": float(sum_delta_ratio),
            }
        )

    sparse_pair = simulate_lif_network_stdp_sparse(**CONFIG)
    sparse_triplet = simulate_lif_network_stdp_sparse(**CONFIG, **TRIPLET)
    sparse_pair_metrics = _metrics(sparse_pair)
    sparse_triplet_metrics = _metrics(sparse_triplet)

    checks = {
        "triplet_mean_abs_delta_exceeds_pair_all_drives": bool(
            all(
                row["triplet"]["e2e_mean_abs_delta_nA"]
                > row["pair"]["e2e_mean_abs_delta_nA"]
                for row in sweep
            )
        ),
        "mean_abs_delta_ratio_increases_with_drive": bool(
            all(
                later["mean_abs_delta_ratio_triplet_over_pair"]
                > earlier["mean_abs_delta_ratio_triplet_over_pair"]
                for earlier, later in zip(sweep, sweep[1:])
            )
        ),
        "all_drive_runs_spike_and_update": bool(
            all(
                row[name]["spikes"] > 0 and row[name]["weight_updates"] > 0
                for row in sweep
                for name in ("pair", "triplet")
            )
        ),
        "triplet_weights_in_bounds_and_finite": bool(
            all(
                row["triplet"]["e2e_final_min_nA"] >= CONFIG["w_min"]
                and row["triplet"]["e2e_final_max_nA"] <= CONFIG["w_max"]
                and row["triplet"]["all_finite"]
                for row in sweep
            )
        ),
        "structural_zeros_preserved_all_triplet_runs": bool(
            all(row["triplet"]["zero_connections_preserved"] for row in sweep)
            and sparse_triplet_metrics["zero_connections_preserved"]
        ),
        "inhibitory_rows_unchanged_all_triplet_runs": bool(
            all(row["triplet"]["inhibitory_rows_unchanged"] for row in sweep)
            and sparse_triplet_metrics["inhibitory_rows_unchanged"]
        ),
        "sparse_csr_output": bool(
            sparse.isspmatrix_csr(sparse_pair["weights"])
            and sparse.isspmatrix_csr(sparse_triplet["weights"])
        ),
        "sparse_triplet_mean_abs_delta_exceeds_pair": bool(
            sparse_triplet_metrics["e2e_mean_abs_delta_nA"]
            > sparse_pair_metrics["e2e_mean_abs_delta_nA"]
        ),
    }

    payload = {
        "description": (
            "All-to-all triplet STDP in the current-based LIF network: dense "
            "80E+20I, 300 ms, seed 0, drive sweep i_bg 1.1..1.6, pair vs triplet; "
            "weights in nA clipped to [w_min, w_max]"
        ),
        "reference": (
            "Pfister & Gerstner (2006) J Neurosci 26(38):9673-9682 "
            "doi:10.1523/JNEUROSCI.1425-06.2006; NEST stdp_triplet_synapse "
            "defaults (tau_x=101 ms, tau_y=110 ms, A3+=0.0062, A3-=0.00023)"
        ),
        "rule": (
            "All-to-all trace-based triplet rule: on post spike "
            "dw += r1*(a_plus + a3_plus*o2); on pre spike "
            "dw -= o1*(a_minus + a3_minus*r2); r1/o1 are the pair traces "
            "(tau_plus/tau_minus), r2/o2 the slow pre/post traces "
            "(tau_plus_triplet/tau_minus_triplet). Not nearest-neighbour; "
            "current-based dense/sparse networks only."
        ),
        "config": CONFIG,
        "triplet": TRIPLET,
        "drives": DRIVES,
        "sweep": sweep,
        "sparse_check_i_bg_1_2": {
            "pair": sparse_pair_metrics,
            "triplet": sparse_triplet_metrics,
        },
        "checks": checks,
    }

    out_path = ROOT / "benchmarks" / "results" / "triplet_stdp_demo.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary_rows = [
        {
            "i_bg": row["i_bg"],
            "pair_spikes": row["pair"]["spikes"],
            "triplet_spikes": row["triplet"]["spikes"],
            "pair_mean_delta_nA": row["pair"]["e2e_mean_delta_nA"],
            "triplet_mean_delta_nA": row["triplet"]["e2e_mean_delta_nA"],
            "triplet_mean_abs_delta_nA": row["triplet"]["e2e_mean_abs_delta_nA"],
            "mean_abs_delta_ratio": row["mean_abs_delta_ratio_triplet_over_pair"],
        }
        for row in sweep
    ]
    print(json.dumps({"sweep": summary_rows, "checks": checks}, ensure_ascii=False, indent=2))
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
