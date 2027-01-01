"""Conductance-based reward STDP driven by Rescorla-Wagner RPE (Round 27 demo).

Runs a dense conductance-based LIF network (80 excitatory, 20 inhibitory
neurons) with three-factor STDP gated by signed per-step dopamine deltas from
a Rescorla-Wagner prediction-error critic. Demonstrates: linear scaling with
reward value, negative deltas, value learning across outcomes, omission-driven
extinction, exact equivalence to explicit dopamine release times, zero-delta
gating, triplet compatibility, dense/CSR equivalence, and CSR structure
preservation.

Writes: benchmarks/results/reward_rpe_conductance_demo.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from spiking_lab.network import _sample_network_weights  # noqa: E402
from spiking_lab.plasticity import (  # noqa: E402
    _simulate_conductance_stdp_dynamics,
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_conductance_stdp_sparse,
)
from spiking_lab.reward import rescorla_wagner_rpe  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "reward_rpe_conductance_demo.json"

N_EXC = 80
N_INH = 20
CONFIG = dict(
    n_exc=N_EXC,
    n_inh=N_INH,
    p_connect=0.1,
    i_bg=1.2,
    duration=300.0,
    dt=0.1,
    seed=0,
    a_plus=0.001,
    a_minus=0.00105,
    tau_plus=20.0,
    tau_minus=20.0,
    w_min=0.0,
    w_max=0.1,
)
REWARD_DEFAULTS = dict(
    dopamine_baseline=0.0, dopamine_tau=200.0, eligibility_tau=1000.0
)
TRIPLET = dict(a3_plus=6.2e-05, a3_minus=2.3e-06)


def _to_dense(value):
    return (
        value.toarray()
        if sparse.issparse(value)
        else np.asarray(value, dtype=float)
    )


def _metrics(result):
    initial = _to_dense(result["initial_weights"])
    final = _to_dense(result["weights"])
    delta = _to_dense(result["weight_delta"])
    ee = initial[:N_EXC, :N_EXC] > 0
    ee_delta = delta[:N_EXC, :N_EXC][ee]
    spike_times = np.asarray(result["spike_times"])
    first_spike = float(np.min(spike_times)) if len(spike_times) else None
    return {
        "weight_updates": int(result["weight_updates"]),
        "spikes": int(np.sum(result["counts"])),
        "first_spike_ms": first_spike,
        "ee_mean_abs_delta_uS": float(np.mean(np.abs(ee_delta))),
        "ee_max_abs_delta_uS": float(np.max(np.abs(ee_delta))),
        "ee_signed_sum_uS": float(np.sum(ee_delta)),
        "fraction_at_w_max": float(
            np.mean(final[:N_EXC, :N_EXC][ee] >= CONFIG["w_max"] - 1e-12)
        ),
        "structural_zeros_preserved": bool(
            np.all(final[:N_EXC, :N_EXC][~ee] == 0.0)
        ),
        "inhibitory_rows_unchanged": bool(
            np.array_equal(initial[N_EXC:, :], final[N_EXC:, :])
        ),
        "weights_in_bounds": bool(
            np.all(final[:N_EXC, :N_EXC][ee] >= CONFIG["w_min"] - 1e-12)
            and np.all(final[:N_EXC, :N_EXC][ee] <= CONFIG["w_max"] + 1e-12)
        ),
        "all_finite": bool(
            np.all(np.isfinite(final)) and np.all(np.isfinite(delta))
        ),
    }


def _rpe_summary(rpe):
    return {
        "event_times": [float(v) for v in rpe["event_times"]],
        "event_steps": [int(v) for v in rpe["event_steps"]],
        "rewards": [float(v) for v in rpe["rewards"]],
        "deltas": [float(v) for v in rpe["deltas"]],
        "values_before": [float(v) for v in rpe["values_before"]],
        "values_after": [float(v) for v in rpe["values_after"]],
        "value_final": float(rpe["value_final"]),
        "value_lr": float(rpe["value_lr"]),
        "value_initial": float(rpe["value_initial"]),
    }


def _run(rpe, **overrides):
    kwargs = dict(CONFIG)
    kwargs.update(overrides)
    return simulate_lif_network_conductance_stdp(
        **kwargs, dopamine_deltas=rpe["dopamine_deltas"]
    )


def _core_common(**overrides):
    common = dict(
        n_exc=N_EXC,
        n_inh=N_INH,
        i_bg=CONFIG["i_bg"],
        duration=CONFIG["duration"],
        dt=CONFIG["dt"],
        tau_m=20.0,
        tau_exc=5.0,
        tau_inh=10.0,
        v_rest=-65.0,
        v_reset=-70.0,
        v_th=-55.0,
        r_m=10.0,
        t_ref=2.0,
        e_exc=0.0,
        e_inh=-80.0,
        tau_plus=CONFIG["tau_plus"],
        tau_minus=CONFIG["tau_minus"],
        w_min=CONFIG["w_min"],
        w_max=CONFIG["w_max"],
        a_plus=CONFIG["a_plus"],
        a_minus=CONFIG["a_minus"],
    )
    common.update(REWARD_DEFAULTS)
    common.update(overrides)
    return common


def _base():
    return _sample_network_weights(
        N_EXC,
        N_INH,
        CONFIG["p_connect"],
        0.01,
        0.05,
        CONFIG["seed"],
        sparse_weights=False,
    )


def main():
    duration = CONFIG["duration"]
    dt = CONFIG["dt"]

    # A. Single reward: weight change scales linearly with the RPE value.
    sweep_values = [0.0, 0.005, 0.01, 0.02, 0.04]
    single_sweep = {}
    for value in sweep_values:
        rpe = rescorla_wagner_rpe([50.0], [value], duration, dt)
        result = _run(rpe)
        metrics = _metrics(result)
        metrics["rpe_delta"] = float(rpe["deltas"][0])
        metrics["event_step"] = int(rpe["event_steps"][0])
        metrics["per_unit_gain"] = (
            metrics["ee_signed_sum_uS"] / value if value else 0.0
        )
        single_sweep[f"{value}"] = metrics
    single_spike_counts = {
        value: single_sweep[f"{value}"]["spikes"] for value in sweep_values
    }
    single_feedback = len(set(single_spike_counts.values())) > 1

    # B. Multi-event value learning across learning rates.
    lr_sweep = {}
    for value_lr in (0.0, 0.25, 0.5, 1.0):
        rpe = rescorla_wagner_rpe(
            [50.0, 120.0], [0.02, 0.0], duration, dt, value_lr=value_lr
        )
        result = _run(rpe)
        lr_sweep[f"{value_lr}"] = {
            "rpe": _rpe_summary(rpe),
            "metrics": _metrics(result),
        }
    lr_feedback = (
        len({entry["metrics"]["spikes"] for entry in lr_sweep.values()}) > 1
    )

    # C. Omission / extinction trajectory.
    ext_times = [50.0, 100.0, 150.0, 200.0, 250.0, 299.5]
    ext_rewards = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    extinction_rpe = rescorla_wagner_rpe(
        ext_times, ext_rewards, duration, dt, value_lr=0.25
    )
    extinction_result = _run(extinction_rpe)
    extinction = {
        "rpe": _rpe_summary(extinction_rpe),
        "metrics": _metrics(extinction_result),
    }

    # D. Equivalence: an RPE delta equals an explicit release event; a negative
    # delta at the last step mirrors the positive one exactly (no feedback).
    positive_rpe = rescorla_wagner_rpe([299.9], [0.02], duration, dt)
    negative_rpe = rescorla_wagner_rpe(
        [299.9], [0.0], duration, dt, value_initial=0.02
    )
    explicit_rpe = rescorla_wagner_rpe([50.0], [0.02], duration, dt)
    delta_run = _run(explicit_rpe)
    times_run = simulate_lif_network_conductance_stdp(
        **CONFIG, dopamine_times=[50.0], dopamine_amount=0.02
    )
    positive_run = _run(positive_rpe)
    negative_run = _run(negative_rpe)
    positive_delta = _to_dense(positive_run["weight_delta"])
    negative_delta = _to_dense(negative_run["weight_delta"])
    delta_vs_times = {
        "deltas": [float(v) for v in explicit_rpe["deltas"]],
        "times_release_amount": 0.02,
        "weights_allclose": bool(
            np.allclose(
                _to_dense(delta_run["weights"]),
                _to_dense(times_run["weights"]),
                rtol=0.0,
                atol=1e-15,
            )
        ),
        "weight_updates_equal": int(delta_run["weight_updates"])
        == int(times_run["weight_updates"]),
    }
    negative_mirror = {
        "positive_delta": float(positive_rpe["deltas"][0]),
        "negative_delta": float(negative_rpe["deltas"][0]),
        "sum_allclose_zero": bool(
            np.allclose(
                positive_delta + negative_delta, 0.0, rtol=0.0, atol=1e-15
            )
        ),
        "positive_updates": int(positive_run["weight_updates"]),
        "negative_updates": int(negative_run["weight_updates"]),
    }

    # E. Zero-delta gating: no dopamine change means no plasticity, while the
    # default plain-STDP path (no reward arguments) still updates connections.
    zero_deltas = rescorla_wagner_rpe([50.0], [0.0], duration, dt)
    zero_run = _run(zero_deltas)
    zero_initial = _to_dense(zero_run["initial_weights"])
    zero_final = _to_dense(zero_run["weights"])
    plain_run = simulate_lif_network_conductance_stdp(**CONFIG)
    zero_gate = {
        "rpe_delta": float(zero_deltas["deltas"][0]),
        "weight_updates": int(zero_run["weight_updates"]),
        "weights_equal_initial": bool(np.array_equal(zero_initial, zero_final)),
        "plain_st_stdp_weight_updates": int(plain_run["weight_updates"]),
        "plain_max_abs_delta": float(
            np.max(np.abs(_to_dense(plain_run["weight_delta"])))
        ),
    }

    # F. Triplet reward STDP + dense/CSR equivalence on one shared base matrix.
    multi_rpe = rescorla_wagner_rpe(
        [50.0, 120.0], [0.02, 0.0], duration, dt, value_lr=0.5
    )
    base = _base()
    core_dense = _simulate_conductance_stdp_dynamics(
        base.copy(),
        **_core_common(dopamine_deltas=multi_rpe["dopamine_deltas"]),
    )
    core_csr = _simulate_conductance_stdp_dynamics(
        sparse.csr_matrix(base.copy()),
        **_core_common(dopamine_deltas=multi_rpe["dopamine_deltas"]),
    )
    dense_csr = {
        "weight_updates_dense": int(core_dense["weight_updates"]),
        "weight_updates_csr": int(core_csr["weight_updates"]),
        "weights_allclose": bool(
            np.allclose(
                _to_dense(core_dense["weights"]),
                _to_dense(core_csr["weights"]),
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "weight_delta_allclose": bool(
            np.allclose(
                _to_dense(core_dense["weight_delta"]),
                _to_dense(core_csr["weight_delta"]),
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "spike_neurons_equal": bool(
            np.array_equal(
                core_dense["spike_neurons"], core_csr["spike_neurons"]
            )
        ),
    }
    wrapper_matches_core = bool(
        np.allclose(
            _to_dense(core_dense["weights"]),
            _to_dense(_run(multi_rpe)["weights"]),
            rtol=1e-12,
            atol=1e-12,
        )
    )

    triplet_common = _core_common(
        dopamine_deltas=multi_rpe["dopamine_deltas"], **TRIPLET
    )
    triplet_dense = _simulate_conductance_stdp_dynamics(
        base.copy(), **triplet_common
    )
    triplet_csr = _simulate_conductance_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **triplet_common
    )
    triplet_rpe = {
        "config": TRIPLET,
        "weight_updates_dense": int(triplet_dense["weight_updates"]),
        "weight_updates_csr": int(triplet_csr["weight_updates"]),
        "weights_allclose": bool(
            np.allclose(
                _to_dense(triplet_dense["weights"]),
                _to_dense(triplet_csr["weights"]),
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "weight_delta_allclose": bool(
            np.allclose(
                _to_dense(triplet_dense["weight_delta"]),
                _to_dense(triplet_csr["weight_delta"]),
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "spikes": int(np.sum(triplet_dense["counts"])),
    }

    # G. CSR structure preservation and sparse-wrapper passthrough.
    initial_sparse = core_csr["initial_weights"]
    final_sparse = core_csr["weights"]
    csr_structure = {
        "is_csr": bool(sparse.isspmatrix_csr(final_sparse)),
        "nnz": int(final_sparse.nnz),
        "nnz_preserved": int(final_sparse.nnz) == int(initial_sparse.nnz),
        "indptr_preserved": bool(
            np.array_equal(initial_sparse.indptr, final_sparse.indptr)
        ),
        "indices_preserved": bool(
            np.array_equal(initial_sparse.indices, final_sparse.indices)
        ),
    }
    small = dict(
        n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0
    )
    sparse_rpe = rescorla_wagner_rpe(
        [50.0, 120.0], [0.02, 0.0], small["duration"], small["dt"], value_lr=0.5
    )
    sparse_wrapper = simulate_lif_network_conductance_stdp_sparse(
        **small, dopamine_deltas=sparse_rpe["dopamine_deltas"]
    )
    sparse_wrapper_result = {
        "is_csr": bool(sparse.isspmatrix_csr(sparse_wrapper["weights"])),
        "weight_updates": int(sparse_wrapper["weight_updates"]),
        "all_finite": bool(
            np.all(np.isfinite(sparse_wrapper["weights"].data))
        ),
    }

    # Checks.
    monotone = all(
        single_sweep[f"{a}"]["ee_signed_sum_uS"]
        < single_sweep[f"{b}"]["ee_signed_sum_uS"]
        for a, b in zip(sweep_values, sweep_values[1:])
    )
    grows_within_bounds = all(
        single_sweep[f"{value}"]["ee_signed_sum_uS"] > 0.0
        and single_sweep[f"{value}"]["ee_max_abs_delta_uS"] > 0.0
        and single_sweep[f"{value}"]["fraction_at_w_max"] == 0.0
        and single_sweep[f"{value}"]["structural_zeros_preserved"]
        and single_sweep[f"{value}"]["inhibitory_rows_unchanged"]
        and single_sweep[f"{value}"]["weights_in_bounds"]
        for value in sweep_values
        if value > 0.0
    )
    lr0 = lr_sweep["0.0"]["rpe"]
    lr1 = lr_sweep["1.0"]["rpe"]
    lrhalf = lr_sweep["0.5"]["rpe"]
    lr0_ok = bool(
        np.isclose(lr0["deltas"][0], 0.02, rtol=0, atol=1e-12)
        and np.isclose(lr0["deltas"][1], 0.0, rtol=0, atol=1e-15)
        and np.allclose(lr0["values_after"], [0.0, 0.0], atol=1e-15)
    )
    lr1_ok = bool(
        np.allclose(lr1["deltas"], [0.02, -0.02], rtol=0, atol=1e-12)
        and np.allclose(lr1["values_after"], [0.02, 0.0], rtol=0, atol=1e-12)
    )
    lrhalf_ok = bool(
        np.allclose(lrhalf["deltas"], [0.02, -0.01], rtol=0, atol=1e-12)
        and np.allclose(
            lrhalf["values_after"], [0.01, 0.005], rtol=0, atol=1e-12
        )
    )
    ext_deltas = extinction["rpe"]["deltas"]
    ext_expected = [1.0]
    value = 0.25
    for _ in range(len(ext_times) - 1):
        ext_expected.append(-value)
        value *= 0.75
    extinction_ok = bool(
        np.allclose(ext_deltas, ext_expected, rtol=0, atol=1e-12)
        and np.isclose(
            extinction["rpe"]["value_final"],
            0.25 * 0.75 ** (len(ext_times) - 1),
            rtol=0,
            atol=1e-15,
        )
        and all(
            abs(b) < abs(a) for a, b in zip(ext_deltas[1:], ext_deltas[2:])
        )
    )

    checks = {
        "single_sweep_reward_feedback_changes_spiking": bool(single_feedback),
        "single_sweep_zero_reward_blocks_plasticity": bool(
            single_sweep["0.0"]["weight_updates"] == 0
            and single_sweep["0.0"]["ee_max_abs_delta_uS"] == 0.0
        ),
        "single_sweep_positive_monotone": bool(monotone),
        "single_sweep_grows_weights_within_bounds": bool(grows_within_bounds),
        "multi_event_lr_zero_uses_raw_rewards": lr0_ok,
        "multi_event_lr_one_tracks_rewards": lr1_ok,
        "multi_event_lr_half_tracks_expected": lrhalf_ok,
        "multi_event_reward_feedback_changes_spiking": bool(lr_feedback),
        "extinction_matches_geometric_rpe": extinction_ok,
        "delta_matches_explicit_release_times": bool(
            delta_vs_times["weights_allclose"]
            and delta_vs_times["weight_updates_equal"]
        ),
        "negative_delta_mirrors_positive": bool(
            negative_mirror["sum_allclose_zero"]
            and negative_mirror["positive_updates"]
            == negative_mirror["negative_updates"]
        ),
        "zero_delta_gates_all_plasticity": bool(
            zero_gate["weight_updates"] == 0
            and zero_gate["weights_equal_initial"]
            and zero_gate["plain_st_stdp_weight_updates"] > 0
        ),
        "dense_csr_reward_pair_equivalent": bool(
            dense_csr["weight_updates_dense"] > 0
            and dense_csr["weight_updates_dense"]
            == dense_csr["weight_updates_csr"]
            and dense_csr["weights_allclose"]
            and dense_csr["weight_delta_allclose"]
            and dense_csr["spike_neurons_equal"]
        ),
        "wrapper_reward_dense_matches_core": bool(wrapper_matches_core),
        "triplet_reward_dense_csr_equivalent": bool(
            triplet_rpe["weight_updates_dense"] > 0
            and triplet_rpe["weight_updates_dense"]
            == triplet_rpe["weight_updates_csr"]
            and triplet_rpe["weights_allclose"]
            and triplet_rpe["weight_delta_allclose"]
        ),
        "csr_structure_preserved": bool(
            csr_structure["is_csr"]
            and csr_structure["nnz_preserved"]
            and csr_structure["indptr_preserved"]
            and csr_structure["indices_preserved"]
        ),
        "sparse_wrapper_accepts_deltas": bool(
            sparse_wrapper_result["is_csr"]
            and sparse_wrapper_result["weight_updates"] > 0
            and sparse_wrapper_result["all_finite"]
        ),
        "all_metrics_finite": bool(
            all(m["all_finite"] for m in single_sweep.values())
            and all(
                entry["metrics"]["all_finite"] for entry in lr_sweep.values()
            )
            and extinction["metrics"]["all_finite"]
        ),
    }

    payload = {
        "description": (
            "Conductance-based reward-modulated (three-factor) STDP driven by "
            "Rescorla-Wagner reward prediction errors (Round 27). Each event "
            "contributes a signed delta at its time step and gates the "
            "per-edge eligibility trace through the standard dopamine kernel "
            "(conductance weights in microsiemens, baseline 0)."
        ),
        "reference": (
            "Rescorla & Wagner (1972) stimulus competition; Izhikevich (2007) "
            "dopamine-modulated STDP doi:10.1093/cercor/bhl152; NEST "
            "stdp_dopamine_synapse; Fremaux & Gerstner (2016) three-factor "
            "reward-modulated STDP."
        ),
        "rule": (
            "value <- value + value_lr * (reward - value); "
            "delta_k = reward_k - value_before_k; "
            "dopamine_deltas[step_k] += delta_k."
        ),
        "config": CONFIG,
        "reward_defaults": REWARD_DEFAULTS,
        "triplet": TRIPLET,
        "single_reward_sweep": single_sweep,
        "multi_event_lr_sweep": lr_sweep,
        "extinction": extinction,
        "delta_vs_explicit_times": delta_vs_times,
        "negative_delta_mirror": negative_mirror,
        "zero_delta_gate": zero_gate,
        "dense_csr": dense_csr,
        "wrapper_matches_core": wrapper_matches_core,
        "triplet_rpe": triplet_rpe,
        "csr_structure": csr_structure,
        "sparse_wrapper_deltas": sparse_wrapper_result,
        "checks": checks,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("equivalence:", delta_vs_times)
    print("negative mirror:", negative_mirror)
    print("zero gate:", zero_gate)
    print("dense/csr:", dense_csr)
    print("triplet rpe:", triplet_rpe)
    print("single sweep spike counts:", single_spike_counts)
    print(
        "lr sweep spike counts:",
        {key: entry["metrics"]["spikes"] for key, entry in lr_sweep.items()},
    )
    print("extinction deltas:", ext_deltas)
    for key, value in checks.items():
        print(f"  [{'PASS' if value else 'FAIL'}] {key}")
    failed = [key for key, value in checks.items() if not value]
    print(f"checks: {len(checks) - len(failed)}/{len(checks)} true")
    print("saved:", OUT)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
