"""Demo: dopamine-modulated (three-factor) STDP in the current-based LIF network.

Runs the dense 80E+20I current-based LIF network at 300 ms, seed 0, i_bg 1.2 with
the optional reward rule: pair/triplet STDP increments accumulate in a per-edge
eligibility trace (``eligibility_tau=1000 ms``) and weights integrate
``dw/dt = c * (n - dopamine_baseline)`` with a global dopamine trace ``n``
(``dopamine_tau=200 ms``) that jumps by ``dopamine_amount`` at each release time
(analytical integration; Izhikevich 2007, NEST ``stdp_dopamine_synapse``). It
compares direct pair STDP, gated-off runs (empty release list), release-time,
amount and baseline sweeps, triplet compatibility, and sparse CSR runs.

Saves the metrics and config to ``benchmarks/results/reward_stdp_demo.json``.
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
REWARD_DEFAULTS = {
    "dopamine_amount": 0.01,
    "dopamine_baseline": 0.0,
    "dopamine_tau": 200.0,
    "eligibility_tau": 1000.0,
}
RELEASE_TIMES = [0.0, 50.0, 100.0, 200.0, 290.0]
AMOUNTS = [0.001, 0.005, 0.01, 0.02, 0.05]
BASELINES = [0.0, 0.005, 0.01, 0.02]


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
        "fraction_at_w_max": float(np.mean(np.isclose(values, CONFIG["w_max"]))),
        "zero_connections_preserved": bool(np.all(final_e2e[~conn] == 0.0)),
        "inhibitory_rows_unchanged": bool(
            np.array_equal(final[N_EXC:, :], initial[N_EXC:, :])
        ),
        "all_finite": bool(np.all(np.isfinite(final))),
    }


def _reward(times, **overrides):
    reward = dict(dopamine_times=times, **REWARD_DEFAULTS)
    reward.update(overrides)
    return reward


def main() -> None:
    direct_pair = _metrics(simulate_lif_network_stdp(**CONFIG))
    direct_triplet = _metrics(simulate_lif_network_stdp(**CONFIG, **TRIPLET))
    gated_empty = _metrics(simulate_lif_network_stdp(**CONFIG, dopamine_times=[]))
    static = _metrics(
        simulate_lif_network_stdp(
            **{**CONFIG, "a_plus": 0.0, "a_minus": 0.0}
        )
    )
    baseline_only = _metrics(
        simulate_lif_network_stdp(
            **CONFIG, dopamine_times=[], dopamine_baseline=0.005
        )
    )

    release_sweep = []
    for release_time in RELEASE_TIMES:
        metrics = _metrics(
            simulate_lif_network_stdp(
                **CONFIG, **_reward([release_time], dopamine_amount=0.01)
            )
        )
        release_sweep.append({"release_time": release_time, "metrics": metrics})

    amount_sweep = []
    for amount in AMOUNTS:
        metrics = _metrics(
            simulate_lif_network_stdp(
                **CONFIG, **_reward([100.0], dopamine_amount=amount)
            )
        )
        amount_sweep.append({"amount": amount, "metrics": metrics})

    baseline_sweep = []
    for baseline in BASELINES:
        metrics = _metrics(
            simulate_lif_network_stdp(
                **CONFIG,
                **_reward(
                    [100.0],
                    dopamine_amount=0.01,
                    dopamine_baseline=baseline,
                ),
            )
        )
        baseline_sweep.append({"baseline": baseline, "metrics": metrics})

    triplet_reward = _metrics(
        simulate_lif_network_stdp(
            **CONFIG,
            **_reward([100.0], dopamine_amount=0.01),
            **TRIPLET,
        )
    )

    sparse_runs = {}
    for name, extra in (("pair", {}), ("triplet", TRIPLET)):
        result = simulate_lif_network_stdp_sparse(
            **CONFIG, **_reward([100.0], dopamine_amount=0.01), **extra
        )
        metrics = _metrics(result)
        metrics["csr_output"] = bool(sparse.isspmatrix_csr(result["weights"]))
        metrics["csr_structure_preserved"] = bool(
            np.array_equal(result["weights"].indptr, result["initial_weights"].indptr)
            and np.array_equal(
                result["weights"].indices, result["initial_weights"].indices
            )
            and result["weights"].nnz == result["initial_weights"].nnz
        )
        sparse_runs[name] = metrics

    all_metrics = {
        "direct_pair": direct_pair,
        "direct_triplet": direct_triplet,
        "gated_empty": gated_empty,
        "static": static,
        "baseline_only": baseline_only,
        "triplet_reward": triplet_reward,
    }
    sweep_metrics = (
        [row["metrics"] for row in release_sweep]
        + [row["metrics"] for row in amount_sweep]
        + [row["metrics"] for row in baseline_sweep]
        + list(sparse_runs.values())
    )
    release_amounts = [row["metrics"]["e2e_mean_abs_delta_nA"] for row in amount_sweep]
    baseline_means = [row["metrics"]["e2e_mean_delta_nA"] for row in baseline_sweep]
    reward_t100 = release_sweep[RELEASE_TIMES.index(100.0)]["metrics"]
    pair_reward_t100 = amount_sweep[AMOUNTS.index(0.01)]["metrics"]

    checks = {
        "empty_release_list_gates_off_direct_stdp": bool(
            gated_empty["weight_updates"] == 0
            and gated_empty["e2e_mean_abs_delta_nA"] == 0.0
            and gated_empty["spikes"] == static["spikes"]
        ),
        "baseline_without_release_changes_weights_and_depresses_mean": bool(
            baseline_only["weight_updates"] > 0
            and baseline_only["e2e_mean_delta_nA"] < 0.0
            and baseline_only["e2e_mean_abs_delta_nA"] > 0.0
        ),
        "release_time_sweep_all_change_weights": bool(
            all(
                row["metrics"]["weight_updates"] > 0
                and row["metrics"]["e2e_mean_abs_delta_nA"] > 0.0
                for row in release_sweep
            )
        ),
        "reward_at_100_mean_abs_delta_below_direct_pair": bool(
            reward_t100["e2e_mean_abs_delta_nA"]
            < direct_pair["e2e_mean_abs_delta_nA"]
        ),
        "mean_abs_delta_increases_with_amount_at_fixed_release": bool(
            all(later > earlier for earlier, later in zip(release_amounts, release_amounts[1:]))
        ),
        "mean_delta_decreases_with_baseline_at_fixed_release": bool(
            all(later < earlier for earlier, later in zip(baseline_means, baseline_means[1:]))
            and baseline_means[0] > 0.0
            and baseline_means[-1] < 0.0
        ),
        "triplet_reward_amplifies_pair_reward": bool(
            triplet_reward["e2e_mean_delta_nA"]
            > pair_reward_t100["e2e_mean_delta_nA"]
            and triplet_reward["e2e_mean_abs_delta_nA"]
            > pair_reward_t100["e2e_mean_abs_delta_nA"]
        ),
        "reward_weights_in_bounds_and_finite_all_runs": bool(
            all(
                metrics["all_finite"]
                and metrics["e2e_final_min_nA"] >= CONFIG["w_min"]
                and metrics["e2e_final_max_nA"] <= CONFIG["w_max"]
                for metrics in [*all_metrics.values(), *sweep_metrics]
            )
        ),
        "structural_zeros_preserved_all_runs": bool(
            all(
                metrics["zero_connections_preserved"]
                for metrics in [*all_metrics.values(), *sweep_metrics]
            )
        ),
        "inhibitory_rows_unchanged_all_runs": bool(
            all(
                metrics["inhibitory_rows_unchanged"]
                for metrics in [*all_metrics.values(), *sweep_metrics]
            )
        ),
        "no_weights_clipped_at_w_max_in_sweeps": bool(
            all(
                metrics["fraction_at_w_max"] == 0.0
                for metrics in sweep_metrics
            )
        ),
        "sparse_reward_csr_output_and_structure": bool(
            all(
                sparse_runs[name]["csr_output"]
                and sparse_runs[name]["csr_structure_preserved"]
                for name in ("pair", "triplet")
            )
        ),
        "sparse_reward_runs_change_weights": bool(
            all(
                sparse_runs[name]["weight_updates"] > 0
                and sparse_runs[name]["e2e_mean_abs_delta_nA"] > 0.0
                for name in ("pair", "triplet")
            )
        ),
        "triplet_reward_differs_from_direct_triplet": bool(
            not np.isclose(
                triplet_reward["e2e_mean_abs_delta_nA"],
                direct_triplet["e2e_mean_abs_delta_nA"],
            )
        ),
    }

    payload = {
        "description": (
            "Dopamine-modulated (three-factor) STDP in the current-based LIF "
            "network: dense 80E+20I, 300 ms, seed 0, i_bg 1.2; release-time, "
            "amount, and baseline sweeps; triplet compatibility; sparse CSR "
            "checks; weights in nA clipped to [w_min, w_max]"
        ),
        "reference": (
            "Izhikevich (2007) Cerebral Cortex 17(10):2443-2452 "
            "doi:10.1093/cercor/bhl152; NEST stdp_dopamine_synapse "
            "(eligibility tau_c=1000 ms, dopamine tau_n=200 ms, baseline b; "
            "Potjans et al. 2010 doi:10.3389/fncom.2010.00141)"
        ),
        "rule": (
            "Per-edge eligibility c accumulates pair/triplet STDP increments "
            "and decays with eligibility_tau; global dopamine n jumps "
            "dopamine_amount at each dopamine_times release and decays with "
            "dopamine_tau; weights integrate dw/dt = c*(n - dopamine_baseline) "
            "analytically per step and are clipped to [w_min, w_max]. When "
            "dopamine_times is given, direct weight updates are gated off "
            "(empty list => zero weight change). Current-based dense/sparse "
            "networks only."
        ),
        "config": CONFIG,
        "reward_defaults": REWARD_DEFAULTS,
        "triplet": TRIPLET,
        "release_times": RELEASE_TIMES,
        "amounts": AMOUNTS,
        "baselines": BASELINES,
        **all_metrics,
        "release_time_sweep": release_sweep,
        "amount_sweep": amount_sweep,
        "baseline_sweep": baseline_sweep,
        "sparse_reward_at_t100": sparse_runs,
        "checks": checks,
    }

    out_path = ROOT / "benchmarks" / "results" / "reward_stdp_demo.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "direct_pair_mean_abs_delta_nA": direct_pair["e2e_mean_abs_delta_nA"],
        "gated_empty_updates": gated_empty["weight_updates"],
        "release_sweep": [
            {
                "release_time": row["release_time"],
                "mean_delta_nA": row["metrics"]["e2e_mean_delta_nA"],
                "mean_abs_delta_nA": row["metrics"]["e2e_mean_abs_delta_nA"],
                "spikes": row["metrics"]["spikes"],
                "weight_updates": row["metrics"]["weight_updates"],
            }
            for row in release_sweep
        ],
        "amount_sweep": [
            {
                "amount": row["amount"],
                "mean_delta_nA": row["metrics"]["e2e_mean_delta_nA"],
                "mean_abs_delta_nA": row["metrics"]["e2e_mean_abs_delta_nA"],
                "spikes": row["metrics"]["spikes"],
            }
            for row in amount_sweep
        ],
        "baseline_sweep": [
            {
                "baseline": row["baseline"],
                "mean_delta_nA": row["metrics"]["e2e_mean_delta_nA"],
                "mean_abs_delta_nA": row["metrics"]["e2e_mean_abs_delta_nA"],
                "spikes": row["metrics"]["spikes"],
            }
            for row in baseline_sweep
        ],
        "triplet_reward_mean_delta_nA": triplet_reward["e2e_mean_delta_nA"],
        "checks": checks,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
