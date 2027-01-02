"""Reward-modulated STDP driven by a tabular TD(lambda) critic (Round 29 demo).

Runs a dense current-based LIF network (80 excitatory, 20 inhibitory neurons)
with three-factor STDP gated by step-wise signed dopamine increments produced
by the tabular TD(lambda) critic :func:`spiking_lab.reward.td_lambda_rpe`
(accumulating state eligibility traces, Sutton & Barto 2018 Section 12.7).
Demonstrates:

* hand-derived trace updates (same-state trace, trace propagation to a
  previously visited state, three-event lamda=1 accumulation);
* lamda = 0 equals td0_rpe exactly; gamma = 0 makes lamda irrelevant;
* lamda sweep on the first chain sweep matches lr * (gamma*lamda)^3 and on
  the 4-state forward chain converges to the discounted returns;
* lamda controls credit assignment when both current and previous states
  are involved (3-event trace sweep over lamda = 0, 0.5, 0.9, 1.0);
* TD(lambda) deltas driving spike-timing plasticity (single-event reward
  sweep, 3-event learning-rate sweep), single positive delta vs explicit
  release times, positive/negative mirror, zero-delta gating;
* dense/CSR equivalence on one shared base matrix (pair and triplet),
  wrapper-vs-core agreement, CSR structure preservation and sparse-wrapper
  acceptance.

Writes: benchmarks/results/td_lambda_rpe_demo.json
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

from spiking_lab.plasticity import (  # noqa: E402
    _simulate_stdp_dynamics,
    simulate_lif_network_stdp,
    simulate_lif_network_stdp_sparse,
)
from spiking_lab.network import _sample_network_weights  # noqa: E402
from spiking_lab.reward import td0_rpe, td_lambda_rpe  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "td_lambda_rpe_demo.json"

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
CHAIN_GAMMA = 0.9
CHAIN_LR = 0.1
CHAIN_EPISODES = 300
TRUE_CHAIN = [0.729, 0.81, 0.9, 1.0]
LAMDA_SWEEP = (0.0, 0.5, 0.9, 1.0)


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


def _td_summary(td):
    return {
        "event_times": [float(v) for v in td["event_times"]],
        "event_steps": [int(v) for v in td["event_steps"]],
        "states": [int(v) for v in td["states"]],
        "next_states": [None if v is None else int(v) for v in td["next_states"]],
        "rewards": [float(v) for v in td["rewards"]],
        "deltas": [float(v) for v in td["deltas"]],
        "td_targets": [float(v) for v in td["td_targets"]],
        "values_before": [float(v) for v in td["values_before"]],
        "values_after": [float(v) for v in td["values_after"]],
        "value_table": [float(v) for v in td["value_table"]],
        "gamma": float(td["gamma"]),
        "lamda": float(td["lamda"]),
        "value_lr": float(td["value_lr"]),
        "value_initial": td["value_initial"],
    }


def _core_common(**overrides):
    common = dict(
        n_exc=N_EXC,
        n_inh=N_INH,
        i_bg=CONFIG["i_bg"],
        duration=CONFIG["duration"],
        dt=CONFIG["dt"],
        tau_m=20.0,
        tau_syn=5.0,
        v_rest=-65.0,
        v_reset=-70.0,
        v_th=-55.0,
        r_m=10.0,
        t_ref=2.0,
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
        0.1,
        0.5,
        CONFIG["seed"],
        sparse_weights=False,
    )


def _run(td, **overrides):
    kwargs = dict(CONFIG)
    kwargs.update(overrides)
    return simulate_lif_network_stdp(
        **kwargs, dopamine_deltas=td["dopamine_deltas"]
    )


def _chain_event_args():
    return (
        [30.0, 50.0, 70.0, 90.0],
        [0, 1, 2, 3],
        [0.0, 0.0, 0.0, 1.0],
        [1, 2, 3, None],
    )


def _one_chain_sweep(lamda, value_lr=CHAIN_LR):
    times, states, rewards, next_states = _chain_event_args()
    return td_lambda_rpe(
        times,
        states,
        rewards,
        next_states,
        4,
        CONFIG["duration"],
        CONFIG["dt"],
        gamma=CHAIN_GAMMA,
        lamda=lamda,
        value_lr=value_lr,
    )


def _run_chain_episodes(episodes, lamda, gamma=CHAIN_GAMMA, value_lr=CHAIN_LR):
    times, states, rewards, next_states = _chain_event_args()
    table = 0.0
    result = None
    for _ in range(episodes):
        result = td_lambda_rpe(
            times,
            states,
            rewards,
            next_states,
            4,
            CONFIG["duration"],
            CONFIG["dt"],
            gamma=gamma,
            lamda=lamda,
            value_lr=value_lr,
            value_initial=table,
        )
        table = result["value_table"]
    return result


def _trace_events():
    return [50.0, 120.0, 200.0], [0, 1, 0], [0.02, 0.02, 0.0], [None, None, None]


def _three_event_td(lamda, value_lr=0.5, gamma=0.9):
    times, states, rewards, next_states = _trace_events()
    return td_lambda_rpe(
        times,
        states,
        rewards,
        next_states,
        2,
        CONFIG["duration"],
        CONFIG["dt"],
        gamma=gamma,
        lamda=lamda,
        value_lr=value_lr,
    )


def main():
    duration = CONFIG["duration"]
    dt = CONFIG["dt"]

    # A. Hand-derived trace updates.
    same_state = td_lambda_rpe(
        [10.0, 20.0], [0, 0], [1.0, 0.0], [None, None], 2, duration, dt,
        gamma=0.9, lamda=0.5, value_lr=0.5,
    )
    hand_same_state = bool(
        np.allclose(same_state["deltas"], [1.0, -0.5], rtol=0, atol=1e-15)
        and np.allclose(same_state["values_after"], [0.5, 0.1375], rtol=0, atol=1e-15)
        and np.allclose(same_state["value_table"], [0.1375, 0.0], rtol=0, atol=1e-15)
    )
    propagated = td_lambda_rpe(
        [10.0, 20.0], [0, 1], [1.0, 1.0], [None, None], 2, duration, dt,
        gamma=0.9, lamda=0.5, value_lr=0.5,
    )
    hand_propagated = bool(
        np.allclose(propagated["deltas"], [1.0, 1.0], rtol=0, atol=1e-15)
        and np.allclose(
            propagated["value_table"], [0.725, 0.5], rtol=0, atol=1e-15
        )
    )
    three_events = td_lambda_rpe(
        [10.0, 20.0, 30.0], [0, 0, 0], [1.0, 0.0, 0.0], [None, None, None],
        2, duration, dt, gamma=0.9, lamda=1.0, value_lr=0.5,
    )
    hand_three_events = bool(
        np.allclose(
            three_events["deltas"], [1.0, -0.5, -0.025], rtol=0, atol=1e-15
        )
        and np.allclose(
            [three_events["value_table"][0]],
            [-0.008875],
            rtol=0,
            atol=1e-15,
        )
    )

    # B. lamda = 0 equals td0_rpe on the forward chain.
    lam0_chain = _one_chain_sweep(0.0, value_lr=0.5)
    td0_chain = td0_rpe(
        *_chain_event_args(), 4, duration, dt, gamma=CHAIN_GAMMA, value_lr=0.5
    )
    lamda_zero_equals_td0 = bool(
        np.allclose(lam0_chain["deltas"], td0_chain["deltas"], rtol=0, atol=1e-15)
        and np.allclose(
            lam0_chain["value_table"], td0_chain["value_table"], rtol=0, atol=1e-15
        )
        and np.array_equal(
            lam0_chain["dopamine_deltas"], td0_chain["dopamine_deltas"]
        )
    )

    # C. gamma = 0 makes lamda irrelevant (gamma*lamda trace decay is 0).
    gamma0_lam1 = _three_event_td(lamda=1.0, gamma=0.0)
    gamma0_lam0 = _three_event_td(lamda=0.0, gamma=0.0)
    gamma_zero_ignores_lamda = bool(
        np.allclose(gamma0_lam1["deltas"], gamma0_lam0["deltas"], rtol=0, atol=1e-15)
        and np.allclose(
            gamma0_lam1["value_table"], gamma0_lam0["value_table"], rtol=0, atol=1e-15
        )
    )

    # D. First chain sweep: V0 = lr * (gamma*lamda)^3.
    first_sweep = {}
    for lamda in LAMDA_SWEEP:
        result = _one_chain_sweep(lamda)
        expected_v0 = CHAIN_LR * (CHAIN_GAMMA * lamda) ** 3
        first_sweep[f"{lamda}"] = {
            "value_table": [float(v) for v in result["value_table"]],
            "v0": float(result["value_table"][0]),
            "expected_v0": float(expected_v0),
        }
    first_sweep_ok = all(
        np.isclose(entry["v0"], entry["expected_v0"], rtol=0, atol=1e-15)
        for entry in first_sweep.values()
    )

    # E. Chain episodes converge to the discounted returns for each lamda.
    convergence = {}
    converged_by_lamda = {}
    for lamda in LAMDA_SWEEP:
        result = _run_chain_episodes(CHAIN_EPISODES, lamda)
        converged_by_lamda[lamda] = result
        convergence[f"{lamda}"] = {
            "episodes": CHAIN_EPISODES,
            "value_table": [float(v) for v in result["value_table"]],
            "v0": float(result["value_table"][0]),
        }
    convergence["true_discounted_returns"] = TRUE_CHAIN
    convergence_ok = all(
        np.allclose(
            converged_by_lamda[lamda]["value_table"], TRUE_CHAIN, rtol=0, atol=2e-2
        )
        for lamda in (0.0, 0.5, 0.9, 1.0)
    )

    # F. Credit assignment across states controlled by lamda.
    trace_sweep = {}
    for lamda in LAMDA_SWEEP:
        td = _three_event_td(lamda)
        trace_sweep[f"{lamda}"] = _td_summary(td)
    expected_delta3 = [-0.01, -0.0145, -0.0181, -0.019]
    expected_v0_after = [0.005, 0.005781875, 0.003112295, 0.001805]
    trace_sweep_ok = bool(
        np.allclose(
            [trace_sweep[f"{l}"]["deltas"][2] for l in LAMDA_SWEEP],
            expected_delta3,
            rtol=0,
            atol=1e-15,
        )
        and np.allclose(
            [trace_sweep[f"{l}"]["value_table"][0] for l in LAMDA_SWEEP],
            expected_v0_after,
            rtol=0,
            atol=1e-15,
        )
    )

    # G. Single-event reward sweep through the TD(lambda) critic into the
    # network: with one event e[s]=1, so delta equals the reward for any lamda.
    sweep_values = [0.0, 0.005, 0.01, 0.02, 0.04]
    single_sweep = {}
    for value in sweep_values:
        td = td_lambda_rpe(
            [50.0], [0], [value], [None], 1, duration, dt,
            gamma=CHAIN_GAMMA, lamda=0.5, value_lr=0.5,
        )
        metrics = _metrics(_run(td))
        metrics["td_delta"] = float(td["deltas"][0])
        metrics["event_step"] = int(td["event_steps"][0])
        single_sweep[f"{value}"] = metrics
    single_spike_counts = {
        value: single_sweep[f"{value}"]["spikes"] for value in sweep_values
    }
    single_feedback = len(set(single_spike_counts.values())) > 1

    # H. 3-event learning-rate sweep with lamda = 1: deltas [0.02, 0.02,
    # -0.038*lr]; network feedback differs across learning rates.
    lr_sweep = {}
    for value_lr in (0.0, 0.25, 0.5, 1.0):
        td = _three_event_td(lamda=1.0, value_lr=value_lr)
        lr_sweep[f"{value_lr}"] = {
            "td": _td_summary(td),
            "metrics": _metrics(_run(td)),
        }
    lr0 = lr_sweep["0.0"]["td"]
    lr025 = lr_sweep["0.25"]["td"]
    lr05 = lr_sweep["0.5"]["td"]
    lr1 = lr_sweep["1.0"]["td"]
    lr0_ok = bool(
        np.allclose(lr0["deltas"], [0.02, 0.02, 0.0], rtol=0, atol=1e-12)
        and np.allclose(lr0["value_table"], [0.0, 0.0], rtol=0, atol=1e-15)
    )
    lr025_ok = bool(
        np.allclose(lr025["deltas"], [0.02, 0.02, -0.0095], rtol=0, atol=1e-12)
        and np.allclose(
            lr025["value_table"], [0.00520125, 0.0028625], rtol=0, atol=1e-12
        )
    )
    lr05_ok = bool(
        np.allclose(lr05["deltas"], [0.02, 0.02, -0.019], rtol=0, atol=1e-12)
        and np.allclose(
            lr05["value_table"], [0.001805, 0.00145], rtol=0, atol=1e-12
        )
    )
    lr1_ok = bool(
        np.allclose(lr1["deltas"], [0.02, 0.02, -0.038], rtol=0, atol=1e-12)
        and np.allclose(
            lr1["value_table"], [-0.03078, -0.0142], rtol=0, atol=1e-12
        )
    )
    lr_feedback = len({entry["metrics"]["spikes"] for entry in lr_sweep.values()}) > 1

    # I. Single positive TD(lambda) delta == explicit dopamine release times.
    explicit_td = td_lambda_rpe(
        [50.0], [0], [0.02], [None], 1, duration, dt,
        gamma=CHAIN_GAMMA, lamda=0.5, value_lr=0.5,
    )
    delta_run = _run(explicit_td)
    times_run = simulate_lif_network_stdp(
        **CONFIG, dopamine_times=[50.0], dopamine_amount=0.02
    )
    delta_vs_times = {
        "delta": float(explicit_td["deltas"][0]),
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

    # J. Positive/negative mirror at the last step (no later feedback).
    positive_td = td_lambda_rpe(
        [299.9], [0], [0.002], [None], 1, duration, dt,
        gamma=CHAIN_GAMMA, lamda=0.5,
    )
    negative_td = td_lambda_rpe(
        [299.9], [0], [-0.002], [None], 1, duration, dt,
        gamma=CHAIN_GAMMA, lamda=0.5,
    )
    positive_run = _run(positive_td)
    negative_run = _run(negative_td)
    negative_mirror = {
        "positive_delta": float(positive_td["deltas"][0]),
        "negative_delta": float(negative_td["deltas"][0]),
        "sum_allclose_zero": bool(
            np.allclose(
                _to_dense(positive_run["weight_delta"])
                + _to_dense(negative_run["weight_delta"]),
                0.0,
                rtol=0.0,
                atol=1e-15,
            )
        ),
        "positive_updates": int(positive_run["weight_updates"]),
        "negative_updates": int(negative_run["weight_updates"]),
    }

    # K. Zero-delta gating: zero reward, zero value -> no plasticity.
    zero_td = td_lambda_rpe(
        [50.0], [0], [0.0], [None], 1, duration, dt,
        gamma=CHAIN_GAMMA, lamda=0.5,
    )
    zero_run = _run(zero_td)
    plain_run = simulate_lif_network_stdp(**CONFIG)
    zero_gate = {
        "td_delta": float(zero_td["deltas"][0]),
        "weight_updates": int(zero_run["weight_updates"]),
        "weights_equal_initial": bool(
            np.array_equal(
                _to_dense(zero_run["initial_weights"]),
                _to_dense(zero_run["weights"]),
            )
        ),
        "plain_st_stdp_weight_updates": int(plain_run["weight_updates"]),
        "plain_max_abs_delta": float(
            np.max(np.abs(_to_dense(plain_run["weight_delta"])))
        ),
    }

    # L. Dense/CSR equivalence on one shared base matrix with a 3-event
    # TD(lambda) delta signal.
    multi_td = _three_event_td(lamda=1.0, value_lr=0.5)
    base = _base()
    core_dense = _simulate_stdp_dynamics(
        base.copy(), **_core_common(dopamine_deltas=multi_td["dopamine_deltas"])
    )
    core_csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()),
        **_core_common(dopamine_deltas=multi_td["dopamine_deltas"]),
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
            np.array_equal(core_dense["spike_neurons"], core_csr["spike_neurons"])
        ),
    }
    wrapper_matches_core = bool(
        np.allclose(
            _to_dense(core_dense["weights"]),
            _to_dense(_run(multi_td)["weights"]),
            rtol=1e-12,
            atol=1e-12,
        )
    )

    triplet_common = _core_common(
        dopamine_deltas=multi_td["dopamine_deltas"], **TRIPLET
    )
    triplet_dense = _simulate_stdp_dynamics(base.copy(), **triplet_common)
    triplet_csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **triplet_common
    )
    triplet_td = {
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

    small = dict(n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0)
    small_td = td_lambda_rpe(
        [50.0, 120.0],
        [0, 1],
        [0.02, 0.02],
        [None, None],
        2,
        small["duration"],
        small["dt"],
        gamma=CHAIN_GAMMA,
        lamda=0.9,
        value_lr=0.5,
    )
    sparse_wrapper = simulate_lif_network_stdp_sparse(
        **small, dopamine_deltas=small_td["dopamine_deltas"]
    )
    sparse_wrapper_result = {
        "is_csr": bool(sparse.isspmatrix_csr(sparse_wrapper["weights"])),
        "weight_updates": int(sparse_wrapper["weight_updates"]),
        "all_finite": bool(np.all(np.isfinite(sparse_wrapper["weights"].data))),
    }

    # M. Checks.
    grows_within_bounds = all(
        single_sweep[f"{value}"]["ee_signed_sum"] > 0.0
        and single_sweep[f"{value}"]["ee_max_abs_delta"] > 0.0
        and single_sweep[f"{value}"]["fraction_at_w_max"] == 0.0
        and single_sweep[f"{value}"]["structural_zeros_preserved"]
        and single_sweep[f"{value}"]["inhibitory_rows_unchanged"]
        and single_sweep[f"{value}"]["weights_in_bounds"]
        for value in sweep_values
        if value > 0.0
    )
    checks = {
        "td_lambda_hand_same_state_trace": hand_same_state,
        "td_lambda_hand_trace_propagates_to_previous_state": hand_propagated,
        "td_lambda_hand_three_events_lamda_one": hand_three_events,
        "td_lambda_lamda_zero_equals_td0": lamda_zero_equals_td0,
        "td_lambda_gamma_zero_ignores_lamda": gamma_zero_ignores_lamda,
        "td_lambda_first_sweep_matches_lr_gamma_lamda_cubed": bool(first_sweep_ok),
        "td_lambda_chain_converges_to_discounted_returns": bool(convergence_ok),
        "td_lambda_credit_assignment_sweep_matches_hand": bool(trace_sweep_ok),
        "td_lambda_single_sweep_reward_feedback_changes_spiking": bool(
            single_feedback
        ),
        "td_lambda_single_sweep_zero_reward_blocks_plasticity": bool(
            single_sweep["0.0"]["weight_updates"] == 0
            and single_sweep["0.0"]["ee_max_abs_delta"] == 0.0
        ),
        "td_lambda_single_sweep_grows_weights_within_bounds": bool(grows_within_bounds),
        "td_lambda_lr_zero_uses_raw_rewards": lr0_ok,
        "td_lambda_lr_quarter_tracks_expected": lr025_ok,
        "td_lambda_lr_half_tracks_expected": lr05_ok,
        "td_lambda_lr_one_tracks_expected": lr1_ok,
        "td_lambda_lr_sweep_reward_feedback_changes_spiking": bool(lr_feedback),
        "td_lambda_single_event_matches_explicit_release_times": bool(
            delta_vs_times["weights_allclose"]
            and delta_vs_times["weight_updates_equal"]
        ),
        "td_lambda_negative_delta_mirrors_positive": bool(
            negative_mirror["sum_allclose_zero"]
            and negative_mirror["positive_updates"]
            == negative_mirror["negative_updates"]
        ),
        "td_lambda_zero_delta_gates_all_plasticity": bool(
            zero_gate["weight_updates"] == 0
            and zero_gate["weights_equal_initial"]
            and zero_gate["plain_st_stdp_weight_updates"] > 0
        ),
        "td_lambda_dense_csr_core_equivalent": bool(
            dense_csr["weight_updates_dense"] > 0
            and dense_csr["weight_updates_dense"] == dense_csr["weight_updates_csr"]
            and dense_csr["weights_allclose"]
            and dense_csr["weight_delta_allclose"]
            and dense_csr["spike_neurons_equal"]
        ),
        "td_lambda_wrapper_matches_core": wrapper_matches_core,
        "td_lambda_triplet_dense_csr_equivalent": bool(
            triplet_td["weight_updates_dense"] > 0
            and triplet_td["weight_updates_dense"]
            == triplet_td["weight_updates_csr"]
            and triplet_td["weights_allclose"]
            and triplet_td["weight_delta_allclose"]
        ),
        "td_lambda_csr_structure_preserved": bool(
            csr_structure["is_csr"]
            and csr_structure["nnz_preserved"]
            and csr_structure["indptr_preserved"]
            and csr_structure["indices_preserved"]
        ),
        "td_lambda_sparse_wrapper_accepts_deltas": bool(
            sparse_wrapper_result["is_csr"]
            and sparse_wrapper_result["weight_updates"] > 0
            and sparse_wrapper_result["all_finite"]
        ),
        "td_lambda_all_metrics_finite": bool(
            all(m["all_finite"] for m in single_sweep.values())
            and all(entry["metrics"]["all_finite"] for entry in lr_sweep.values())
        ),
    }

    payload = {
        "description": (
            "Reward-modulated (three-factor) STDP driven by a tabular "
            "TD(lambda) critic with accumulating state eligibility traces "
            "(Round 29). At each event the trace is decayed by gamma*lamda "
            "and incremented at the current state, delta = reward + "
            "gamma*V(s_next) - V(s) updates the value table by "
            "value_lr*delta*e, and delta gates the eligibility trace through "
            "the standard dopamine kernel (default baseline 0). lamda=0 is "
            "exactly td0_rpe; gamma=0 makes lamda irrelevant."
        ),
        "reference": (
            "Sutton & Barto (2018) Reinforcement Learning: An Introduction, "
            "2nd ed., MIT Press, Section 12.7 (eligibility traces, eq. 12.5) "
            "and Section 6.1 (TD(0)); Rescorla & Wagner (1972); Schultz, "
            "Dayan & Montague (1997); Fremaux & Gerstner (2016) three-factor "
            "reward-modulated STDP."
        ),
        "rule": (
            "e <- gamma*lamda*e + 1{s_k}; target_k = reward_k + "
            "gamma*V(s_next_k) (V(terminal)=0); delta_k = target_k - V(s_k); "
            "V <- V + value_lr*delta_k*e; "
            "dopamine_deltas[step_k] += delta_k."
        ),
        "config": CONFIG,
        "reward_defaults": REWARD_DEFAULTS,
        "triplet": TRIPLET,
        "lamda_sweep": list(LAMDA_SWEEP),
        "hand_derivations": {
            "same_state": _td_summary(same_state),
            "propagated": _td_summary(propagated),
            "three_events_lamda_one": _td_summary(three_events),
        },
        "lamda_zero_vs_td0": {
            "lamda_zero": _td_summary(lam0_chain),
            "td0": {
                "deltas": [float(v) for v in td0_chain["deltas"]],
                "value_table": [float(v) for v in td0_chain["value_table"]],
            },
        },
        "gamma_zero": {
            "lamda_one": _td_summary(gamma0_lam1),
            "lamda_zero": _td_summary(gamma0_lam0),
        },
        "first_sweep": first_sweep,
        "convergence": convergence,
        "trace_sweep": trace_sweep,
        "single_reward_sweep": single_sweep,
        "multi_event_lr_sweep": lr_sweep,
        "single_event_vs_explicit_times": delta_vs_times,
        "negative_delta_mirror": negative_mirror,
        "zero_delta_gate": zero_gate,
        "dense_csr": dense_csr,
        "wrapper_matches_core": wrapper_matches_core,
        "triplet_td_lambda": triplet_td,
        "csr_structure": csr_structure,
        "sparse_wrapper_deltas": sparse_wrapper_result,
        "checks": checks,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("hand same_state deltas:", same_state["deltas"], "table:", same_state["value_table"])
    print("hand propagated table:", propagated["value_table"])
    print("three-event lamda=1 deltas:", three_events["deltas"], "table:", three_events["value_table"])
    print("first sweep v0:", {k: round(v["v0"], 6) for k, v in first_sweep.items()})
    print("convergence:", {k: [round(x, 4) for x in v["value_table"]] for k, v in convergence.items() if k.isdigit() or k == "0.0"})
    print("trace sweep delta3:", {k: round(v["deltas"][2], 6) for k, v in trace_sweep.items()})
    print("trace sweep v0:", {k: round(v["value_table"][0], 6) for k, v in trace_sweep.items()})
    print("single sweep spike counts:", single_spike_counts)
    print("lr sweep deltas:", {k: v["td"]["deltas"] for k, v in lr_sweep.items()})
    print("lr sweep spike counts:", {k: v["metrics"]["spikes"] for k, v in lr_sweep.items()})
    print("negative mirror:", negative_mirror)
    print("zero gate:", zero_gate)
    print("dense/csr:", dense_csr)
    print("triplet td lambda:", triplet_td)
    for key, value in checks.items():
        print(f"  [{'PASS' if value else 'FAIL'}] {key}")
    failed = [key for key, value in checks.items() if not value]
    print(f"checks: {len(checks) - len(failed)}/{len(checks)} true")
    print("saved:", OUT)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
