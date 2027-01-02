"""Reward-modulated STDP driven tabular Double Q-learning critic.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 6.7 "Maximization Bias and Double Learning",
boxed Double Q-learning algorithm. Two action-value tables Q_A and Q_B
are maintained. Each event updates one table U and bootstraps from the
other table O:

    A* = argmax_a' U(s', a')        (ties broken by first action index)
    delta = R + gamma * O(s', A*) - U(s, a)
    U(s, a) <- U(s, a) + alpha * delta

update_rule picks the updated table per event: "alternating" (event
index 0 updates A, 1 updates B, ...), "a" (always A) or "b" (always B).
The critic feeds the same step-level signed dopamine increment path
``dopamine_deltas`` as the other reward critics, gating three-factor
STDP in a dense current-based LIF network (80 excitatory, 20 inhibitory
neurons). The demo covers:

* hand-derived updates including selection from one table and
  evaluation from the other, and the contrast with single-table
  Q-learning maximization;
* update_rule sweeps ("alternating", "a", "b") and distinct initial
  tables;
* gamma and learning-rate sweeps and chain convergence to discounted
  returns;
* single-event reward sweep, multi-event learning-rate sweep, explicit
  release-time agreement, positive/negative mirror, zero-delta gating;
* dense/CSR equivalence on one shared base matrix (pair and triplet),
  wrapper-vs-core agreement, CSR structure preservation, sparse-wrapper
  acceptance, conductance-STDP acceptance, and continuation from the
  returned tables.

Writes: benchmarks/results/double_q_learning_demo.json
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
    _simulate_stdp_dynamics,
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_stdp,
    simulate_lif_network_stdp_sparse,
)
from spiking_lab.reward import double_q_learning_rpe  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "double_q_learning_demo.json"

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
    a_plus=0.01,
    a_minus=0.0105,
    tau_plus=20.0,
    tau_minus=20.0,
    w_min=0.0,
    w_max=1.0,
)
REWARD_DEFAULTS = dict(
    dopamine_baseline=0.0, dopamine_tau=200.0, eligibility_tau=1000.0
)
TRIPLET = dict(a3_plus=0.0062, a3_minus=0.00023)


def _to_dense(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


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
        "ee_mean_abs_delta": float(np.mean(np.abs(ee_delta))),
        "ee_max_abs_delta": float(np.max(np.abs(ee_delta))),
        "ee_signed_sum": float(np.sum(ee_delta)),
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


def _q_summary(result):
    return {
        "event_times": [float(v) for v in result["event_times"]],
        "event_steps": [int(v) for v in result["event_steps"]],
        "states": [int(v) for v in result["states"]],
        "actions": [int(v) for v in result["actions"]],
        "next_states": [
            None if v is None else int(v) for v in result["next_states"]
        ],
        "rewards": [float(v) for v in result["rewards"]],
        "deltas": [float(v) for v in result["deltas"]],
        "td_targets": [float(v) for v in result["td_targets"]],
        "q_values_before": [float(v) for v in result["q_values_before"]],
        "q_values_after": [float(v) for v in result["q_values_after"]],
        "updated_tables": list(result["updated_tables"]),
        "q_table_a": [
            [float(v) for v in row] for row in result["q_table_a"]
        ],
        "q_table_b": [
            [float(v) for v in row] for row in result["q_table_b"]
        ],
        "q_table": [[float(v) for v in row] for row in result["q_table"]],
        "dopamine_deltas": [float(v) for v in result["dopamine_deltas"]],
        "gamma": float(result["gamma"]),
        "learning_rate": float(result["learning_rate"]),
        "q_initial": result["q_initial"],
        "q_initial_b": result["q_initial_b"],
        "update_rule": result["update_rule"],
    }


def _dq(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states=2,
    n_actions=2,
    duration=120.0,
    dt=0.1,
    **kwargs,
):
    return double_q_learning_rpe(
        event_times,
        states,
        actions,
        rewards,
        next_states,
        n_states,
        n_actions,
        duration,
        dt,
        **kwargs,
    )


def _run_stdp(dopamine_deltas, **overrides):
    kwargs = dict(CONFIG)
    kwargs.update(overrides)
    return _metrics(
        simulate_lif_network_stdp(**kwargs, dopamine_deltas=dopamine_deltas)
    )


def _base_weights():
    return _sample_network_weights(
        20, 5, 0.2, 0.1, 0.5, 3, sparse_weights=False
    )


_CORE_COMMON = dict(
    n_exc=20, n_inh=5, i_bg=1.2, duration=120.0, dt=0.1, tau_m=20.0,
    tau_syn=5.0, v_rest=-65.0, v_reset=-70.0, v_th=-55.0, r_m=10.0,
    t_ref=2.0, a_plus=0.01, a_minus=0.0105, tau_plus=20.0, tau_minus=20.0,
    w_min=0.0, w_max=1.0, dopamine_baseline=0.0, dopamine_tau=200.0,
    eligibility_tau=1000.0,
)


def main():
    checks = {}

    # ---- hand-derived updates -------------------------------------------
    hand = _dq(
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        [1, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0],
        [0.4, 0.6, 0.0, 0.0, 0.5, 0.5],
        [None, None, 1, 1, 1, 1],
        duration=120.0,
        learning_rate=0.5,
    )
    hand_summary = _q_summary(hand)
    checks["double_q_hand_derivation_tables"] = bool(
        np.allclose(hand["q_table_a"], [[0.25, 0.0], [0.0, 0.2]], atol=1e-12)
        and np.allclose(hand["q_table_b"], [[0.25, 0.0], [0.3, 0.0]], atol=1e-12)
        and np.allclose(hand["q_table"], [[0.25, 0.0], [0.15, 0.1]], atol=1e-12)
    )
    checks["double_q_hand_derivation_deltas"] = bool(
        np.allclose(hand["deltas"], [0.4, 0.6, 0.0, 0.0, 0.5, 0.5], atol=1e-12)
        and hand["updated_tables"] == ["a", "b", "a", "b", "a", "b"]
    )
    # selection from U, evaluation from O: event 2's target is 0, whereas a
    # single-table max over A(1, .) would give gamma * 0.2 = 0.18
    single_max_target = 0.9 * 0.2
    checks["double_q_selection_evaluation_decoupled"] = bool(
        abs(hand["td_targets"][2] - 0.0) < 1e-12
        and abs(hand["td_targets"][2] - single_max_target) > 1e-9
        and abs(hand["td_targets"][3] - 0.0) < 1e-12
    )

    single_event = _dq([50.0], [0], [1], [1.0], [None], duration=120.0)
    single_event_summary = _q_summary(single_event)
    checks["double_q_single_event_terminal"] = bool(
        abs(single_event["deltas"][0] - 1.0) < 1e-12
        and single_event["updated_tables"] == ["a"]
        and np.allclose(single_event["q_table_b"], 0.0, atol=1e-12)
    )

    pattern = _dq(
        [10.0, 20.0, 30.0, 40.0, 50.0],
        [0, 0, 0, 0, 0], [0, 0, 0, 0, 0],
        [0.1, 0.1, 0.1, 0.1, 0.1], [None] * 5,
        duration=120.0,
    )
    checks["double_q_alternating_pattern"] = (
        pattern["updated_tables"] == ["a", "b", "a", "b", "a"]
    )

    # ---- update_rule sweep ----------------------------------------------
    rule_sweep = {}
    for rule in ("alternating", "a", "b"):
        res = _dq(
            [10.0, 20.0, 30.0], [0, 1, 0], [0, 0, 0], [1.0, 2.0, 3.0],
            [None, None, None], duration=120.0, update_rule=rule,
        )
        rule_sweep[rule] = _q_summary(res)
    checks["double_q_update_rule_a"] = bool(
        rule_sweep["a"]["updated_tables"] == ["a", "a", "a"]
        and np.allclose(rule_sweep["a"]["q_table_b"], 0.0, atol=1e-12)
    )
    checks["double_q_update_rule_b"] = bool(
        rule_sweep["b"]["updated_tables"] == ["b", "b", "b"]
        and np.allclose(rule_sweep["b"]["q_table_a"], 0.0, atol=1e-12)
    )

    distinct_b = _dq(
        [10.0], [0], [0], [0.0], [1],
        q_initial=0.0, q_initial_b=[[0.0, 0.0], [0.5, 0.25]],
        update_rule="a",
    )
    distinct_a = _dq(
        [10.0], [0], [0], [0.0], [1],
        q_initial=[[0.0, 0.0], [0.25, 0.5]],
        q_initial_b=[[0.0, 0.0], [0.75, 0.0]],
        update_rule="b",
    )
    distinct_summary = {
        "rule_a_bootstraps_from_b": _q_summary(distinct_b),
        "rule_b_bootstraps_from_a": _q_summary(distinct_a),
    }
    checks["double_q_distinct_table_bootstrap"] = bool(
        abs(distinct_b["td_targets"][0] - 0.45) < 1e-12
        and abs(distinct_a["td_targets"][0] - 0.9 * 0.25) < 1e-12
        and abs(distinct_a["deltas"][0] - 0.9 * 0.25) < 1e-12
    )

    # ---- gamma sweep -----------------------------------------------------
    gamma_sweep = {}
    for gamma in (0.0, 0.5, 0.9, 1.0):
        res = _dq(
            [50.0, 60.0], [0, 1], [0, 0], [0.5, 0.7], [1, None],
            duration=120.0, gamma=gamma, learning_rate=0.5,
        )
        gamma_sweep[str(gamma)] = {
            "deltas": [float(v) for v in res["deltas"]],
            "td_targets": [float(v) for v in res["td_targets"]],
            "q_table_a": res["q_table_a"],
            "q_table_b": res["q_table_b"],
        }
    checks["double_q_gamma_zero_ignores_bootstrap"] = bool(
        np.allclose(gamma_sweep["0.0"]["td_targets"], [0.5, 0.7], atol=1e-12)
    )
    checks["double_q_gamma_sweep_bootstrap_values"] = bool(
        abs(gamma_sweep["0.5"]["td_targets"][0] - 0.5) < 1e-12
        and abs(gamma_sweep["0.9"]["td_targets"][0] - 0.5) < 1e-12
        and abs(gamma_sweep["1.0"]["td_targets"][0] - 0.5) < 1e-12
        and np.allclose(gamma_sweep["0.9"]["q_table_a"], [[0.25, 0.0], [0.0, 0.0]], atol=1e-12)
        and np.allclose(gamma_sweep["0.9"]["q_table_b"], [[0.0, 0.0], [0.35, 0.0]], atol=1e-12)
    )

    # ---- learning-rate sweep --------------------------------------------
    lr_sweep = {}
    for lr in (0.0, 0.25, 0.5, 1.0):
        res = _dq(
            [50.0, 60.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
            duration=120.0, gamma=0.9, learning_rate=lr,
        )
        lr_sweep[str(lr)] = {
            "deltas": [float(v) for v in res["deltas"]],
            "td_targets": [float(v) for v in res["td_targets"]],
            "q_table_b": res["q_table_b"],
        }
    checks["double_q_learning_rate_sweep"] = bool(
        all(
            abs(lr_sweep[str(lr)]["deltas"][1] - 1.0) < 1e-12
            and abs(lr_sweep[str(lr)]["q_table_b"][1][0] - lr) < 1e-12
            for lr in (0.0, 0.25, 0.5, 1.0)
        )
    )

    # ---- chain convergence ----------------------------------------------
    chain_episodes = 300
    qa = np.zeros((4, 2), dtype=float)
    qb = np.zeros((4, 2), dtype=float)
    for _ in range(chain_episodes):
        res = _dq(
            [0.0, 30.0, 60.0, 90.0], [0, 1, 2, 3], [0, 0, 0, 0],
            [0.0, 0.0, 0.0, 1.0], [1, 2, 3, None],
            n_states=4, n_actions=2, duration=120.0,
            gamma=0.9, learning_rate=0.2, q_initial=qa, q_initial_b=qb,
        )
        qa = np.asarray(res["q_table_a"])
        qb = np.asarray(res["q_table_b"])
    expected_chain = [0.729, 0.81, 0.9, 1.0]
    chain_summary = {
        "episodes": chain_episodes,
        "gamma": 0.9,
        "learning_rate": 0.2,
        "q_table_a": [[float(v) for v in row] for row in qa],
        "q_table_b": [[float(v) for v in row] for row in qb],
        "q_table": [[float(v) for v in row] for row in res["q_table"]],
        "expected_returns": expected_chain,
    }
    checks["double_q_chain_converges"] = bool(
        abs(qa[0, 0] - 0.729) < 1e-6
        and abs(qb[1, 0] - 0.81) < 1e-6
        and abs(qa[2, 0] - 0.9) < 1e-6
        and abs(qb[3, 0] - 1.0) < 1e-6
    )

    chain_sweep = {}
    for gamma in (0.0, 0.5, 0.9, 1.0):
        cqa = np.zeros((4, 2), dtype=float)
        cqb = np.zeros((4, 2), dtype=float)
        for _ in range(500):
            res = _dq(
                [0.0, 30.0, 60.0, 90.0], [0, 1, 2, 3], [0, 0, 0, 0],
                [0.0, 0.0, 0.0, 1.0], [1, 2, 3, None],
                n_states=4, n_actions=2, duration=120.0,
                gamma=gamma, learning_rate=0.2, q_initial=cqa, q_initial_b=cqb,
            )
            cqa = np.asarray(res["q_table_a"])
            cqb = np.asarray(res["q_table_b"])
        chain_sweep[str(gamma)] = {
            "q_value_state0": float(cqa[0, 0]),
            "q_value_state3": float(cqb[3, 0]),
            "expected_state0": gamma ** 3,
        }
    checks["double_q_chain_gamma_sweep"] = bool(
        all(
            abs(chain_sweep[str(g)]["q_value_state0"] - g ** 3) < 1e-6
            and abs(chain_sweep[str(g)]["q_value_state3"] - 1.0) < 1e-6
            for g in (0.0, 0.5, 0.9, 1.0)
        )
    )

    # ---- dopamine deltas driving spiking STDP ---------------------------
    single_reward_sweep = {}
    for reward in (-0.02, 0.0, 0.01, 0.02, 0.04):
        signal = _dq(
            [50.0], [0], [0], [reward], [None],
            duration=300.0, learning_rate=0.0,
        )
        assert abs(signal["dopamine_deltas"][500] - reward) < 1e-12
        single_reward_sweep[str(reward)] = _run_stdp(
            signal["dopamine_deltas"]
        )
    checks["double_q_single_reward_sweep_runs"] = all(
        bool(m["all_finite"]) and m["weights_in_bounds"]
        for m in single_reward_sweep.values()
    )
    checks["double_q_single_reward_sweep_monotone"] = bool(
        all(
            single_reward_sweep[a]["ee_mean_abs_delta"]
            <= single_reward_sweep[b]["ee_mean_abs_delta"]
            for a, b in zip(
                ["0.0", "0.01", "0.02"], ["0.01", "0.02", "0.04"]
            )
        )
    )

    multi_event_lr_sweep = {}
    for lr in (0.0, 0.25, 0.5, 1.0):
        signal = _dq(
            [50.0, 120.0, 200.0],
            [0, 1, 0], [0, 1, 0],
            [0.02, -0.01, 0.03],
            [1, 2, None],
            n_states=3, n_actions=2, duration=300.0, learning_rate=lr,
        )
        multi_event_lr_sweep[str(lr)] = {
            "deltas": [float(v) for v in signal["deltas"]],
            "metrics": _run_stdp(signal["dopamine_deltas"]),
        }
    checks["double_q_multi_event_lr_sweep_updates"] = bool(
        all(
            m["metrics"]["weight_updates"] > 0
            and m["metrics"]["all_finite"]
            for m in multi_event_lr_sweep.values()
        )
    )

    positive = _dq(
        [50.0], [0], [0], [0.02], [None],
        duration=300.0, learning_rate=0.1,
    )
    positive_metrics = _run_stdp(positive["dopamine_deltas"])
    explicit_result = simulate_lif_network_stdp(
        **CONFIG, dopamine_times=[50.0], dopamine_amount=0.02
    )
    explicit_metrics = _metrics(explicit_result)
    explicit_weights = _to_dense(explicit_result["weights"])
    explicit_dense = simulate_lif_network_stdp(
        **CONFIG, dopamine_deltas=positive["dopamine_deltas"]
    )
    explicit_pair = {
        "delta_signal": positive_metrics,
        "explicit_release": explicit_metrics,
    }
    checks["double_q_positive_matches_explicit_release"] = bool(
        positive_metrics["weight_updates"] == explicit_metrics["weight_updates"]
        and np.allclose(
            _to_dense(explicit_dense["weights"]), explicit_weights,
            rtol=1e-12, atol=1e-12,
        )
    )
    checks["double_q_positive_reward_drives_updates"] = bool(
        positive_metrics["weight_updates"] > 0
        and positive_metrics["ee_signed_sum"] > 0.0
        and positive_metrics["all_finite"]
    )

    negative = _dq(
        [50.0], [0], [0], [-0.02], [None],
        duration=300.0, learning_rate=0.1,
    )
    negative_metrics = _run_stdp(negative["dopamine_deltas"])
    checks["double_q_negative_reward_drives_ltd"] = bool(
        negative_metrics["weight_updates"] > 0
        and negative_metrics["ee_signed_sum"] < 0.0
        and negative_metrics["all_finite"]
    )

    zero_signal = _dq(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None],
        duration=300.0, learning_rate=0.5,
    )
    zero_metrics = _run_stdp(zero_signal["dopamine_deltas"])
    plain_result = simulate_lif_network_stdp(**CONFIG)
    plain_metrics = _metrics(plain_result)
    zero_gate = {"zero_delta": zero_metrics, "plain_stdp": plain_metrics}
    checks["double_q_zero_delta_gates_all_plasticity"] = zero_metrics[
        "weight_updates"
    ] == 0 and zero_metrics["ee_mean_abs_delta"] == 0.0
    checks["double_q_plain_stdp_updates_differ"] = (
        plain_metrics["weight_updates"] > 0
    )

    # ---- dense/CSR, wrapper-vs-core, triplet, sparse, conductance --------
    base = _base_weights()

    def _core_signal():
        return _dq(
            [30.0, 70.0], [0, 0], [0, 1], [0.02, 0.0], [None, None],
            duration=120.0, learning_rate=0.1,
        )

    core_signal = _core_signal()
    core_deltas = core_signal["dopamine_deltas"]
    core_kwargs = dict(_CORE_COMMON, dopamine_deltas=core_deltas)
    dense = _simulate_stdp_dynamics(base.copy(), **core_kwargs)
    csr = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **core_kwargs)
    dense_csr = {"dense": _metrics(dense), "csr": _metrics(csr)}
    checks["double_q_dense_csr_core_equivalent"] = bool(
        dense["weight_updates"] > 0
        and dense["weight_updates"] == csr["weight_updates"]
        and np.allclose(
            _to_dense(dense["weights"]), _to_dense(csr["weights"]),
            rtol=1e-12, atol=1e-12,
        )
        and np.allclose(
            _to_dense(dense["weight_delta"]), _to_dense(csr["weight_delta"]),
            rtol=1e-12, atol=1e-12,
        )
    )

    wrapper = simulate_lif_network_stdp(
        n_exc=20, n_inh=5, p_connect=0.2, duration=120.0, dt=0.1, seed=3,
        dopamine_deltas=core_deltas,
    )
    wrapper_metrics = _metrics(wrapper)
    checks["double_q_wrapper_matches_core"] = bool(
        np.allclose(
            _to_dense(dense["weights"]), _to_dense(wrapper["weights"]),
            rtol=1e-12, atol=1e-12,
        )
    )

    triplet_kwargs = dict(core_kwargs, **TRIPLET)
    triplet_dense = _simulate_stdp_dynamics(base.copy(), **triplet_kwargs)
    triplet_csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **triplet_kwargs
    )
    checks["double_q_triplet_dense_csr_equivalent"] = bool(
        triplet_dense["weight_updates"] > 0
        and np.allclose(
            _to_dense(triplet_dense["weights"]),
            _to_dense(triplet_csr["weights"]),
            rtol=1e-12, atol=1e-12,
        )
    )

    checks["double_q_csr_structure_preserved"] = bool(
        sparse.isspmatrix_csr(csr["weights"])
        and csr["weights"].nnz == csr["initial_weights"].nnz
        and np.array_equal(csr["weights"].indptr, csr["initial_weights"].indptr)
        and np.array_equal(csr["weights"].indices, csr["initial_weights"].indices)
    )

    sparse_result = simulate_lif_network_stdp_sparse(
        n_exc=20, n_inh=5, p_connect=0.2, duration=150.0, dt=0.1, seed=0,
        dopamine_deltas=positive["dopamine_deltas"][:1500],
    )
    sparse_metrics = _metrics(sparse_result)
    checks["double_q_sparse_wrapper_accepts_deltas"] = bool(
        sparse.isspmatrix_csr(sparse_result["weights"])
        and sparse_metrics["weight_updates"] > 0
        and sparse_metrics["all_finite"]
    )

    conductance_result = simulate_lif_network_conductance_stdp(
        n_exc=20, n_inh=5, p_connect=0.2, duration=150.0, dt=0.1, seed=0,
        dopamine_deltas=positive["dopamine_deltas"][:1500],
    )
    conductance_metrics = _metrics(conductance_result)
    gated_conductance = simulate_lif_network_conductance_stdp(
        n_exc=20, n_inh=5, p_connect=0.2, duration=150.0, dt=0.1, seed=0,
        dopamine_deltas=zero_signal["dopamine_deltas"][:1500],
    )
    gated_metrics = _metrics(gated_conductance)
    checks["double_q_conductance_stdp_accepts_deltas"] = bool(
        conductance_metrics["weight_updates"] > 0
        and conductance_metrics["all_finite"]
        and gated_metrics["weight_updates"] == 0
    )

    # ---- continuation from returned tables -------------------------------
    times = [10.0, 20.0, 30.0, 40.0]
    states = [0, 1, 0, 1]
    actions = [0, 1, 0, 1]
    rewards = [0.1, 0.2, -0.1, 0.3]
    next_states = [1, 0, None, 1]
    full = _dq(
        times, states, actions, rewards, next_states,
        duration=120.0, learning_rate=0.2, gamma=0.9,
    )
    first = _dq(
        times[:2], states[:2], actions[:2], rewards[:2], next_states[:2],
        duration=120.0, learning_rate=0.2, gamma=0.9,
    )
    second = _dq(
        times[2:], states[2:], actions[2:], rewards[2:], next_states[2:],
        duration=120.0, learning_rate=0.2, gamma=0.9,
        q_initial=first["q_table_a"], q_initial_b=first["q_table_b"],
    )
    continuation = {"first": _q_summary(first), "second": _q_summary(second)}
    checks["double_q_continuation_even_split"] = bool(
        np.allclose(second["q_table_a"], full["q_table_a"], atol=1e-12)
        and np.allclose(second["q_table_b"], full["q_table_b"], atol=1e-12)
        and np.allclose(second["deltas"], full["deltas"][2:], atol=1e-12)
    )

    # ---- validation/contract checks (cheap, in-memory) -------------------
    empty = _dq([], [], [], [], [], q_initial=[[0.1, 0.2], [0.3, 0.4]])
    checks["double_q_empty_events_initial_tables"] = bool(
        np.allclose(empty["q_table_a"], [[0.1, 0.2], [0.3, 0.4]], atol=1e-12)
        and np.count_nonzero(empty["dopamine_deltas"]) == 0
    )
    checks["double_q_keys_exact"] = set(hand) == {
        "event_times", "event_steps", "states", "actions", "rewards",
        "next_states", "deltas", "td_targets", "q_values_before",
        "q_values_after", "updated_tables", "q_table_a", "q_table_b",
        "q_table", "dopamine_deltas", "n_states", "n_actions", "duration",
        "dt", "gamma", "learning_rate", "q_initial", "q_initial_b",
        "update_rule",
    }

    result = {
        "description": (
            "Reward-modulated (three-factor) STDP driven by a tabular Double "
            "Q-learning critic with two action-value tables (Sutton & Barto "
            "2018, 2nd ed., Section 6.7). Each event updates one table U "
            "using A* = argmax_a U(next_state, a) and bootstraps from the "
            "other table O: delta = reward + gamma * O(next_state, A*) - "
            "U(state, action) (no bootstrap at a terminal next state); U += "
            "learning_rate * delta; delta is added to the step-level "
            "dopamine increment. update_rule picks the updated table "
            "('alternating' starts at table A for event index 0 of every "
            "call, 'a' always updates A, 'b' always updates B)."
        ),
        "reference": (
            "Sutton & Barto (2018) Reinforcement Learning: An Introduction, "
            "2nd ed., MIT Press, Section 6.7 'Maximization Bias and Double "
            "Learning' (boxed Double Q-learning algorithm); Schultz, Dayan "
            "& Montague (1997); Frémaux & Gerstner (2016) three-factor "
            "reward-modulated STDP."
        ),
        "rule": (
            "U in {A, B} chosen by update_rule; A* = argmax_a' U(s', a') "
            "(first action breaks ties); delta_k = reward_k + gamma * "
            "O(s'_k, A*) - U(s_k, a_k) with terminal s'_k giving no "
            "bootstrap; U(s_k, a_k) += learning_rate * delta_k; "
            "dopamine_deltas[step_k] += delta_k."
        ),
        "config": CONFIG,
        "reward_defaults": REWARD_DEFAULTS,
        "triplet": TRIPLET,
        "hand_derivation": hand_summary,
        "single_event": single_event_summary,
        "alternating_pattern": {
            "updated_tables": pattern["updated_tables"],
            "deltas": [float(v) for v in pattern["deltas"]],
        },
        "update_rule_sweep": rule_sweep,
        "distinct_table_bootstrap": distinct_summary,
        "single_table_max_target": single_max_target,
        "gamma_sweep": gamma_sweep,
        "learning_rate_sweep": lr_sweep,
        "chain": chain_summary,
        "chain_gamma_sweep": chain_sweep,
        "single_reward_sweep": single_reward_sweep,
        "multi_event_lr_sweep": multi_event_lr_sweep,
        "explicit_release_pair": explicit_pair,
        "negative_delta": negative_metrics,
        "zero_delta_gate": zero_gate,
        "dense_csr": dense_csr,
        "wrapper_matches_core": wrapper_metrics,
        "triplet_double_q": {
            "dense": _metrics(triplet_dense),
            "csr": _metrics(triplet_csr),
        },
        "sparse_wrapper_deltas": sparse_metrics,
        "conductance_stdp": {
            "positive": conductance_metrics,
            "zero_gate": gated_metrics,
        },
        "continuation": continuation,
        "checks": checks,
    }
    OUT.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for name, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    print(f"checks: {sum(checks.values())}/{len(checks)} true")
    print(f"saved: {OUT}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
