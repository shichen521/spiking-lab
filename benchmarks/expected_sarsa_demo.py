"""Reward-modulated STDP driven by a tabular expected SARSA critic (Round 34 demo).

Reference: Sutton & Barto (2018) Reinforcement Learning: An Introduction,
2nd ed., Section 6.6 "Expected Sarsa" (eq. 6.9):

    Q(S_t, A_t) <- Q(S_t, A_t) + alpha * [R_{t+1}
        + gamma * sum_a pi(a|S_{t+1}) * Q(S_{t+1}, a) - Q(S_t, A_t)]

Runs a dense current-based LIF network (80 excitatory, 20 inhibitory neurons)
with three-factor STDP gated by step-wise signed dopamine increments produced
by :func:`spiking_lab.reward.expected_sarsa_rpe`. Demonstrates:

* backward-chain hand derivation and forward-chain convergence of the Q table
  to the discounted returns under a greedy behaviour policy;
* the gamma sweep (gamma = 0, 0.5, 0.9, 1.0) on the same chain;
* the role of the behaviour policy in the bootstrap target: uniform policy
  gives the next-row mean, a one-hot policy on the next taken action matches
  ``sarsa_rpe``, and a greedy policy matches ``q_learning_rpe``;
* the policy-weight sweep on the target and on the spiking weights, and the
  bounds of the expected next-state value;
* gamma = 0 reducing the error to ``reward - Q(s, a)``;
* expected-SARSA deltas driving spike-timing plasticity (single-event sweep,
  multi-event learning-rate sweep), matching explicit release times,
  positive/negative mirror, zero-delta gating;
* dense/CSR equivalence on one shared base matrix (pair and triplet),
  wrapper-vs-core agreement, CSR structure preservation, sparse-wrapper
  acceptance and continuation with the returned ``q_table``.

Writes: benchmarks/results/expected_sarsa_demo.json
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
from spiking_lab.reward import (  # noqa: E402
    expected_sarsa_rpe,
    q_learning_rpe,
    sarsa_rpe,
)

OUT = ROOT / "benchmarks" / "results" / "expected_sarsa_demo.json"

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
CHAIN_LR = 0.5
CHAIN_EPISODES = 300
TRUE_CHAIN = [0.729, 0.81, 0.9, 1.0]
CHAIN_ACTIONS = [1, 0, 0, 0]
# greedy behaviour policy: state 0 -> action 1, states 1..3 -> action 0
CHAIN_POLICY = [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]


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
        "expected_next_values": [
            float(v) for v in result["expected_next_values"]
        ],
        "q_values_before": [float(v) for v in result["q_values_before"]],
        "q_values_after": [float(v) for v in result["q_values_after"]],
        "q_table": [
            [float(v) for v in row] for row in result["q_table"]
        ],
        "policy_table": [
            [float(v) for v in row] for row in result["policy_table"]
        ],
        "gamma": float(result["gamma"]),
        "learning_rate": float(result["learning_rate"]),
        "q_initial": result["q_initial"],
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


def _run(signal, **overrides):
    kwargs = dict(CONFIG)
    kwargs.update(overrides)
    result = simulate_lif_network_stdp(
        **kwargs, dopamine_deltas=signal["dopamine_deltas"]
    )
    return result


def _chain_events():
    times = [30.0, 50.0, 70.0, 90.0]
    states = [0, 1, 2, 3]
    rewards = [0.0, 0.0, 0.0, 1.0]
    next_states = [1, 2, 3, None]
    return times, states, rewards, next_states


def _run_chain_episodes(
    episodes, gamma, learning_rate=CHAIN_LR, q_initial=0.0
):
    times, states, rewards, next_states = _chain_events()
    table = q_initial
    result = None
    for _ in range(episodes):
        result = expected_sarsa_rpe(
            times,
            states,
            CHAIN_ACTIONS,
            rewards,
            next_states,
            4,
            2,
            CONFIG["duration"],
            CONFIG["dt"],
            gamma=gamma,
            learning_rate=learning_rate,
            q_initial=table,
            policy=CHAIN_POLICY,
        )
        table = result["q_table"]
    return result


def main():
    duration = CONFIG["duration"]
    dt = CONFIG["dt"]

    # A. Hand derivation: a backward chain bootstraps the next taken action
    # through a one-hot (greedy) policy.
    one_hot_0 = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    backward = expected_sarsa_rpe(
        [90.0, 70.0, 50.0, 30.0],
        [3, 2, 1, 0],
        [0, 0, 0, 0],
        [1.0, 0.0, 0.0, 0.0],
        [None, 3, 2, 1],
        4,
        2,
        duration,
        dt,
        gamma=CHAIN_GAMMA,
        learning_rate=CHAIN_LR,
        policy=one_hot_0,
    )
    expected_deltas = [1.0, 0.45, 0.2025, 0.091125]
    expected_table = [
        [0.0455625, 0.0],
        [0.10125, 0.0],
        [0.225, 0.0],
        [0.5, 0.0],
    ]
    backward_ok = bool(
        np.allclose(backward["deltas"], expected_deltas, rtol=0, atol=1e-15)
        and np.allclose(backward["q_table"], expected_table, rtol=0, atol=1e-15)
    )

    # B. Forward chain episodes converge to the discounted returns under the
    # greedy behaviour policy (actions 1, 0, 0, 0).
    checkpoints = (1, 10, 50, CHAIN_EPISODES)
    convergence = {}
    converged = None
    for episodes in checkpoints:
        result = _run_chain_episodes(episodes, CHAIN_GAMMA)
        convergence[str(episodes)] = {
            "q_table": [
                [float(v) for v in row] for row in result["q_table"]
            ],
            "deltas": [float(v) for v in result["deltas"]],
        }
        if episodes == CHAIN_EPISODES:
            converged = result
    final_table = converged["q_table"]
    q_values = [
        final_table[0][1],
        final_table[1][0],
        final_table[2][0],
        final_table[3][0],
    ]
    convergence["optimal_action_values"] = TRUE_CHAIN
    greedy_policy = [int(np.argmax(row)) for row in final_table]
    converged_ok = bool(
        np.allclose(q_values, TRUE_CHAIN, rtol=0, atol=1e-3)
        and all(
            convergence[str(a)]["q_table"][0][1]
            <= convergence[str(b)]["q_table"][0][1] + 1e-12
            for a, b in zip(checkpoints, checkpoints[1:])
        )
    )
    policy_ok = greedy_policy == CHAIN_ACTIONS

    # C. Discount-factor sweep: Q(0, action 1) -> gamma^3 on the 4-state chain.
    gamma_sweep = {}
    for gamma in (0.0, 0.5, 0.9, 1.0):
        result = _run_chain_episodes(CHAIN_EPISODES, gamma)
        gamma_sweep[f"{gamma}"] = {
            "q_table": [
                [float(v) for v in row] for row in result["q_table"]
            ],
            "q0": float(result["q_table"][0][1]),
            "expected_gamma_pow_3": float(gamma ** 3),
        }
    gamma_sweep_ok = all(
        np.isclose(entry["q0"], entry["expected_gamma_pow_3"], rtol=0, atol=1e-3)
        for entry in gamma_sweep.values()
    )

    # D. The behaviour policy shapes the bootstrap target. State 1 has
    # Q[1, 0] = 4 and Q[1, 1] = 8; reward 1, gamma 0.5, Q[0, 0] = 0.5.
    # uniform -> expected 6, target 4, delta 3.5
    # one-hot action 0 -> expected 4, target 3, delta 2.5 (matches SARSA)
    # greedy action 1 -> expected 8, target 5, delta 4.5 (matches Q-learning)
    # custom [0.25, 0.75] -> expected 7, target 4.5, delta 4.0
    q_init = [[0.5, 0.5], [4.0, 8.0]]
    common_kwargs = dict(
        n_states=2, n_actions=2, duration=duration, dt=dt,
        gamma=0.5, learning_rate=0.5, q_initial=q_init,
    )
    ev = ([20.0], [0], [0], [1.0], [1])
    uniform_res = expected_sarsa_rpe(
        *ev, policy=[[0.5, 0.5], [0.5, 0.5]], **common_kwargs
    )
    one_hot_res = expected_sarsa_rpe(
        *ev, policy=[[0.5, 0.5], [1.0, 0.0]], **common_kwargs
    )
    greedy_res = expected_sarsa_rpe(
        *ev, policy=[[0.5, 0.5], [0.0, 1.0]], **common_kwargs
    )
    custom_res = expected_sarsa_rpe(
        *ev, policy=[[0.5, 0.5], [0.25, 0.75]], **common_kwargs
    )
    sarsa_ref = sarsa_rpe(
        [20.0], [0], [0], [1.0], [1], [0], **common_kwargs
    )
    qlearning_ref = q_learning_rpe(
        ev[0], ev[1], ev[2], ev[3], ev[4], **common_kwargs
    )
    policy_contrast = {
        "q_initial": q_init,
        "uniform": {
            "policy_row_state_1": [0.5, 0.5],
            "expected_next_value": float(uniform_res["expected_next_values"][0]),
            "td_target": float(uniform_res["td_targets"][0]),
            "delta": float(uniform_res["deltas"][0]),
        },
        "one_hot_action_0": {
            "policy_row_state_1": [1.0, 0.0],
            "expected_next_value": float(one_hot_res["expected_next_values"][0]),
            "td_target": float(one_hot_res["td_targets"][0]),
            "delta": float(one_hot_res["deltas"][0]),
        },
        "greedy_action_1": {
            "policy_row_state_1": [0.0, 1.0],
            "expected_next_value": float(greedy_res["expected_next_values"][0]),
            "td_target": float(greedy_res["td_targets"][0]),
            "delta": float(greedy_res["deltas"][0]),
        },
        "custom_025_075": {
            "policy_row_state_1": [0.25, 0.75],
            "expected_next_value": float(custom_res["expected_next_values"][0]),
            "td_target": float(custom_res["td_targets"][0]),
            "delta": float(custom_res["deltas"][0]),
        },
        "sarsa_reference": {
            "next_action": 0,
            "td_target": float(sarsa_ref["td_targets"][0]),
            "delta": float(sarsa_ref["deltas"][0]),
        },
        "q_learning_reference": {
            "td_target": float(qlearning_ref["td_targets"][0]),
            "delta": float(qlearning_ref["deltas"][0]),
        },
    }
    uniform_ok = bool(
        np.isclose(uniform_res["expected_next_values"][0], 6.0, rtol=0, atol=1e-12)
        and np.isclose(uniform_res["td_targets"][0], 4.0, rtol=0, atol=1e-12)
        and np.isclose(uniform_res["deltas"][0], 3.5, rtol=0, atol=1e-12)
    )
    one_hot_ok = bool(
        np.isclose(one_hot_res["expected_next_values"][0], 4.0, rtol=0, atol=1e-12)
        and np.isclose(one_hot_res["td_targets"][0], 3.0, rtol=0, atol=1e-12)
        and np.isclose(one_hot_res["deltas"][0], sarsa_ref["deltas"][0], rtol=0, atol=1e-12)
        and np.allclose(
            one_hot_res["q_table"], sarsa_ref["q_table"], rtol=0, atol=1e-12
        )
    )
    greedy_ok = bool(
        np.isclose(greedy_res["expected_next_values"][0], 8.0, rtol=0, atol=1e-12)
        and np.isclose(greedy_res["td_targets"][0], 5.0, rtol=0, atol=1e-12)
        and np.isclose(greedy_res["deltas"][0], qlearning_ref["deltas"][0], rtol=0, atol=1e-12)
        and np.allclose(
            greedy_res["q_table"], qlearning_ref["q_table"], rtol=0, atol=1e-12
        )
    )
    custom_ok = bool(
        np.isclose(custom_res["expected_next_values"][0], 7.0, rtol=0, atol=1e-12)
        and np.isclose(custom_res["td_targets"][0], 4.5, rtol=0, atol=1e-12)
        and np.isclose(custom_res["deltas"][0], 4.0, rtol=0, atol=1e-12)
    )
    bounds_ok = bool(
        min(4.0, 8.0) <= uniform_res["expected_next_values"][0] <= max(4.0, 8.0)
        and min(4.0, 8.0) <= custom_res["expected_next_values"][0] <= max(4.0, 8.0)
        and min(4.0, 8.0) <= one_hot_res["expected_next_values"][0] <= max(4.0, 8.0)
        and min(4.0, 8.0) <= greedy_res["expected_next_values"][0] <= max(4.0, 8.0)
    )

    # E. gamma = 0 reduces the error to reward minus the visited Q value.
    q_zero = expected_sarsa_rpe(
        [50.0], [0], [1], [0.25], [1],
        n_states=2, n_actions=2, duration=duration, dt=dt,
        gamma=0.0, learning_rate=0.1, q_initial=[[0.0, 0.2], [0.5, 0.5]],
    )
    gamma_zero = {
        "delta": float(q_zero["deltas"][0]),
        "td_target": float(q_zero["td_targets"][0]),
        "values_before": [float(v) for v in q_zero["q_values_before"]],
        "values_after": [float(v) for v in q_zero["q_values_after"]],
        "expected_next_value": float(q_zero["expected_next_values"][0]),
    }
    gamma_zero_ok = bool(
        np.isclose(q_zero["td_targets"][0], 0.25, rtol=0, atol=1e-12)
        and np.isclose(q_zero["deltas"][0], 0.05, rtol=0, atol=1e-12)
        and np.isclose(q_zero["q_values_after"][0], 0.205, rtol=0, atol=1e-12)
        and np.isclose(q_zero["expected_next_values"][0], 0.5, rtol=0, atol=1e-12)
    )

    # F. Single-event reward sweep: one terminal event, delta = reward.
    sweep_values = (0.0, 0.005, 0.01, 0.02, 0.04)
    single_sweep = {}
    single_spike_counts = {}
    for value in sweep_values:
        signal = expected_sarsa_rpe(
            [50.0], [0], [0], [value], [None],
            2, 2, duration, dt, gamma=CHAIN_GAMMA, learning_rate=0.1,
        )
        metrics = _metrics(_run(signal))
        single_sweep[f"{value}"] = {
            "q": _q_summary(signal),
            "delta": float(signal["deltas"][0]),
            "delta_step": int(signal["event_steps"][0]),
            "metrics": metrics,
        }
        single_spike_counts[float(value)] = metrics["spikes"]

    # G. Multi-event learning-rate sweep on the Q table.
    lr_values = (0.0, 0.25, 0.5, 1.0)
    lr_sweep = {}
    lr_spike_counts = {}
    for lr in lr_values:
        signal = expected_sarsa_rpe(
            [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0], [None, None],
            2, 2, duration, dt, gamma=CHAIN_GAMMA, learning_rate=lr,
        )
        metrics = _metrics(_run(signal))
        lr_sweep[f"{lr}"] = {
            "q": _q_summary(signal),
            "metrics": metrics,
        }
        lr_spike_counts[float(lr)] = metrics["spikes"]

    # H. A single expected-SARSA delta equals explicit release times.
    single_delta = expected_sarsa_rpe(
        [50.0], [0], [0], [0.02], [None],
        2, 2, duration, dt, gamma=CHAIN_GAMMA, learning_rate=0.1,
    )
    base = _base()
    via_deltas = _simulate_stdp_dynamics(
        base.copy(),
        **_core_common(dopamine_deltas=single_delta["dopamine_deltas"]),
    )
    explicit = _simulate_stdp_dynamics(
        base.copy(),
        **_core_common(dopamine_times=[50.0], dopamine_amount=0.02),
    )
    delta_vs_times = {
        "weights_allclose": bool(
            np.allclose(
                _to_dense(via_deltas["weights"]),
                _to_dense(explicit["weights"]),
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "weight_updates_equal": int(via_deltas["weight_updates"])
        == int(explicit["weight_updates"]),
        "spike_neurons_equal": bool(
            np.array_equal(
                via_deltas["spike_neurons"], explicit["spike_neurons"]
            )
        ),
    }

    # I. Positive/negative mirror at the last step (no later feedback).
    positive_signal = expected_sarsa_rpe(
        [299.9], [0], [0], [0.002], [None],
        2, 2, duration, dt, gamma=CHAIN_GAMMA, learning_rate=0.1,
    )
    negative_signal = expected_sarsa_rpe(
        [299.9], [0], [0], [-0.002], [None],
        2, 2, duration, dt, gamma=CHAIN_GAMMA, learning_rate=0.1,
    )
    positive_run = _run(positive_signal)
    negative_run = _run(negative_signal)
    positive_delta = _to_dense(positive_run["weight_delta"])
    negative_delta = _to_dense(negative_run["weight_delta"])
    negative_mirror = {
        "positive_delta": float(positive_signal["deltas"][0]),
        "negative_delta": float(negative_signal["deltas"][0]),
        "sum_allclose_zero": bool(
            np.allclose(
                positive_delta + negative_delta,
                0.0,
                rtol=0.0,
                atol=1e-15,
            )
        ),
        "positive_updates": int(positive_run["weight_updates"]),
        "negative_updates": int(negative_run["weight_updates"]),
    }

    # J. Zero-delay gate: a zero-reward expected-SARSA signal blocks plasticity.
    zero_signal = expected_sarsa_rpe(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None],
        2, 2, duration, dt, gamma=CHAIN_GAMMA, learning_rate=0.5,
    )
    zero_run = _run(zero_signal)
    plain_run = simulate_lif_network_stdp(**CONFIG)
    zero_gate = {
        "q_delta": float(zero_signal["deltas"][0]),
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

    # K. Policy-weight sweep on a non-terminal event drives the spiking
    # weights monotonically: delta = 0.02 + 0.5 * (1 - w) * 0.5 - 0.0.
    policy_weight_sweep = {}
    policy_weight_metrics = {}
    for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        policy = [[0.5, 0.5], [1.0 - weight, weight]]
        signal = expected_sarsa_rpe(
            [50.0], [0], [0], [0.02], [1],
            2, 2, duration, dt, gamma=0.5, learning_rate=0.1,
            q_initial=[[0.0, 0.0], [0.5, 0.0]], policy=policy,
        )
        metrics = _metrics(_run(signal))
        policy_weight_sweep[f"{weight}"] = {
            "policy": policy,
            "q": _q_summary(signal),
            "metrics": metrics,
        }
        policy_weight_metrics[weight] = metrics
    policy_weight_ok = bool(
        all(
            np.isclose(
                policy_weight_sweep[f"{w}"]["q"]["deltas"][0],
                0.02 + 0.5 * (1.0 - w) * 0.5,
                rtol=0,
                atol=1e-12,
            )
            for w in (0.0, 0.25, 0.5, 0.75, 1.0)
        )
        and all(
            policy_weight_metrics[a]["ee_signed_sum"]
            > policy_weight_metrics[b]["ee_signed_sum"]
            for a, b in ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))
        )
    )

    # L. Dense/CSR equivalence on one shared base matrix, pair and triplet.
    multi_signal = expected_sarsa_rpe(
        [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0], [None, None],
        2, 2, duration, dt, gamma=CHAIN_GAMMA, learning_rate=0.5,
    )
    core_dense = _simulate_stdp_dynamics(
        base.copy(),
        **_core_common(dopamine_deltas=multi_signal["dopamine_deltas"]),
    )
    core_csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()),
        **_core_common(dopamine_deltas=multi_signal["dopamine_deltas"]),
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
    wrapper_run = _run(multi_signal)
    wrapper_matches_core = bool(
        np.allclose(
            _to_dense(core_dense["weights"]),
            _to_dense(wrapper_run["weights"]),
            rtol=1e-12,
            atol=1e-12,
        )
    )

    triplet_common = _core_common(
        dopamine_deltas=multi_signal["dopamine_deltas"], **TRIPLET
    )
    triplet_dense = _simulate_stdp_dynamics(base.copy(), **triplet_common)
    triplet_csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **triplet_common
    )
    triplet_expected = {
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

    # M. Sparse wrapper accepts an expected-SARSA delta signal.
    small = dict(
        n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0
    )
    small_signal = expected_sarsa_rpe(
        [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0], [None, None],
        1, 1, small["duration"], small["dt"],
        gamma=CHAIN_GAMMA, learning_rate=0.5,
    )
    sparse_wrapper = simulate_lif_network_stdp_sparse(
        **small, dopamine_deltas=small_signal["dopamine_deltas"]
    )
    sparse_wrapper_result = {
        "is_csr": bool(sparse.isspmatrix_csr(sparse_wrapper["weights"])),
        "weight_updates": int(sparse_wrapper["weight_updates"]),
        "all_finite": bool(np.all(np.isfinite(sparse_wrapper["weights"].data))),
    }

    # N. Continuation: feeding q_table back reproduces one longer call.
    full = expected_sarsa_rpe(
        [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0], [None, None],
        2, 2, duration, dt, gamma=CHAIN_GAMMA, learning_rate=0.5,
    )
    first = expected_sarsa_rpe(
        [50.0], [0], [0], [0.02], [None],
        2, 2, duration, dt, gamma=CHAIN_GAMMA, learning_rate=0.5,
    )
    second = expected_sarsa_rpe(
        [120.0], [0], [0], [0.0], [None],
        2, 2, duration, dt, gamma=CHAIN_GAMMA, learning_rate=0.5,
        q_initial=first["q_table"],
    )
    continuation = {
        "single_call_deltas": [float(v) for v in full["deltas"]],
        "two_call_deltas": [float(v) for v in first["deltas"]]
        + [float(v) for v in second["deltas"]],
        "q_table_equal": bool(
            np.allclose(
                full["q_table"], second["q_table"], rtol=0, atol=1e-12
            )
        ),
    }
    continuation_ok = bool(
        np.allclose(full["deltas"], [0.02, -0.01], rtol=0, atol=1e-12)
        and continuation["single_call_deltas"]
        == continuation["two_call_deltas"]
        and continuation["q_table_equal"]
    )

    # O. Checks.
    grows_within_bounds = all(
        single_sweep[f"{value}"]["metrics"]["ee_signed_sum"] > 0.0
        and single_sweep[f"{value}"]["metrics"]["ee_max_abs_delta"] > 0.0
        and single_sweep[f"{value}"]["metrics"]["fraction_at_w_max"] == 0.0
        and single_sweep[f"{value}"]["metrics"]["structural_zeros_preserved"]
        and single_sweep[f"{value}"]["metrics"]["inhibitory_rows_unchanged"]
        and single_sweep[f"{value}"]["metrics"]["weights_in_bounds"]
        for value in sweep_values
        if value > 0.0
    )
    lr0 = lr_sweep["0.0"]["q"]
    lr025 = lr_sweep["0.25"]["q"]
    lr05 = lr_sweep["0.5"]["q"]
    lr1 = lr_sweep["1.0"]["q"]
    lr0_ok = bool(
        np.isclose(lr0["deltas"][0], 0.02, rtol=0, atol=1e-12)
        and np.isclose(lr0["deltas"][1], 0.0, rtol=0, atol=1e-15)
        and np.allclose(lr0["q_values_after"], [0.0, 0.0], atol=1e-15)
    )
    lr025_ok = bool(
        np.allclose(lr025["deltas"], [0.02, -0.005], rtol=0, atol=1e-12)
        and np.allclose(
            lr025["q_values_after"], [0.005, 0.00375], rtol=0, atol=1e-12
        )
    )
    lr05_ok = bool(
        np.allclose(lr05["deltas"], [0.02, -0.01], rtol=0, atol=1e-12)
        and np.allclose(
            lr05["q_values_after"], [0.01, 0.005], rtol=0, atol=1e-12
        )
    )
    lr1_ok = bool(
        np.allclose(lr1["deltas"], [0.02, -0.02], rtol=0, atol=1e-12)
        and np.allclose(
            lr1["q_values_after"], [0.02, 0.0], rtol=0, atol=1e-12
        )
    )
    single_feedback = single_spike_counts[0.04] != single_spike_counts[0.0]
    lr_feedback = lr_spike_counts[1.0] != lr_spike_counts[0.0]

    checks = {
        "expected_sarsa_backward_chain_matches_hand_derivation": backward_ok,
        "expected_sarsa_chain_converges_to_discounted_returns": converged_ok,
        "expected_sarsa_chain_greedy_policy_is_optimal": policy_ok,
        "expected_sarsa_gamma_sweep_discounts_return": bool(gamma_sweep_ok),
        "expected_sarsa_uniform_policy_is_next_row_mean": uniform_ok,
        "expected_sarsa_one_hot_policy_matches_sarsa": one_hot_ok,
        "expected_sarsa_greedy_policy_matches_q_learning": greedy_ok,
        "expected_sarsa_custom_policy_weights_target": custom_ok,
        "expected_sarsa_expected_value_within_bounds": bounds_ok,
        "expected_sarsa_policy_weight_sweep_monotone": policy_weight_ok,
        "expected_sarsa_gamma_zero_uses_immediate_reward": gamma_zero_ok,
        "expected_sarsa_single_sweep_reward_feedback_changes_spiking": bool(
            single_feedback
        ),
        "expected_sarsa_single_sweep_zero_reward_blocks_plasticity": bool(
            single_sweep["0.0"]["metrics"]["weight_updates"] == 0
            and single_sweep["0.0"]["metrics"]["ee_max_abs_delta"] == 0.0
        ),
        "expected_sarsa_single_sweep_grows_weights_within_bounds": bool(
            grows_within_bounds
        ),
        "expected_sarsa_multi_event_lr_zero_uses_raw_rewards": lr0_ok,
        "expected_sarsa_multi_event_lr_quarter_tracks_expected": lr025_ok,
        "expected_sarsa_multi_event_lr_half_tracks_expected": lr05_ok,
        "expected_sarsa_multi_event_lr_one_tracks_rewards": lr1_ok,
        "expected_sarsa_multi_event_reward_feedback_changes_spiking": bool(
            lr_feedback
        ),
        "expected_sarsa_single_event_matches_explicit_release_times": bool(
            delta_vs_times["weights_allclose"]
            and delta_vs_times["weight_updates_equal"]
        ),
        "expected_sarsa_negative_delta_mirrors_positive": bool(
            negative_mirror["sum_allclose_zero"]
            and negative_mirror["positive_updates"]
            == negative_mirror["negative_updates"]
        ),
        "expected_sarsa_zero_delta_gates_all_plasticity": bool(
            zero_gate["weight_updates"] == 0
            and zero_gate["weights_equal_initial"]
            and zero_gate["plain_st_stdp_weight_updates"] > 0
        ),
        "expected_sarsa_dense_csr_core_equivalent": bool(
            dense_csr["weight_updates_dense"] > 0
            and dense_csr["weight_updates_dense"]
            == dense_csr["weight_updates_csr"]
            and dense_csr["weights_allclose"]
            and dense_csr["weight_delta_allclose"]
            and dense_csr["spike_neurons_equal"]
        ),
        "expected_sarsa_wrapper_matches_core": wrapper_matches_core,
        "expected_sarsa_triplet_dense_csr_equivalent": bool(
            triplet_expected["weight_updates_dense"] > 0
            and triplet_expected["weight_updates_dense"]
            == triplet_expected["weight_updates_csr"]
            and triplet_expected["weights_allclose"]
            and triplet_expected["weight_delta_allclose"]
        ),
        "expected_sarsa_csr_structure_preserved": bool(
            csr_structure["is_csr"]
            and csr_structure["nnz_preserved"]
            and csr_structure["indptr_preserved"]
            and csr_structure["indices_preserved"]
        ),
        "expected_sarsa_sparse_wrapper_accepts_deltas": bool(
            sparse_wrapper_result["is_csr"]
            and sparse_wrapper_result["weight_updates"] > 0
            and sparse_wrapper_result["all_finite"]
        ),
        "expected_sarsa_all_metrics_finite": bool(
            all(item["metrics"]["all_finite"] for item in single_sweep.values())
            and all(
                entry["metrics"]["all_finite"] for entry in lr_sweep.values()
            )
            and all(
                entry["metrics"]["all_finite"]
                for entry in policy_weight_sweep.values()
            )
            and np.all(np.isfinite(np.asarray(final_table, dtype=float)))
        ),
        "expected_sarsa_continuation_matches_single_call": continuation_ok,
    }

    payload = {
        "description": (
            "Reward-modulated (three-factor) STDP driven by a tabular "
            "expected SARSA critic (Round 34). Events carry a state, a "
            "taken action, a reward and an optional next state; with a "
            "behaviour policy pi over actions, "
            "delta = reward + gamma*sum_a pi(a|next_state)*Q(next_state, a) "
            "- Q(state, action) updates the visited state-action value and "
            "gates the eligibility trace through the standard dopamine "
            "kernel (default baseline 0). pi is an n_states x n_actions "
            "probability table (uniform by default); one-hot on the next "
            "action reproduces SARSA and greedy pi reproduces Q-learning. "
            "With next_state=None (terminal) the target is the reward "
            "alone, and with gamma=0 the rule reduces to reward - Q(s, a)."
        ),
        "reference": (
            "Sutton & Barto (2018) Reinforcement Learning: An Introduction, "
            "2nd ed., MIT Press, Section 6.6 (Expected Sarsa, eq. 6.9, p. 134); "
            "van Seijen, van Hasselt, Whiteson & Wiering (2009) A theoretical "
            "and empirical analysis of Expected Sarsa; "
            "Schultz, Dayan & Montague (1997); "
            "Fremaux & Gerstner (2016) three-factor reward-modulated STDP."
        ),
        "rule": (
            "expected_k = sum_a pi(a|next_state_k) * Q(next_state_k, a) "
            "over the model-free action distribution; target_k = reward_k + "
            "gamma * expected_k (terminal: 0, gamma*expected=0); delta_k = "
            "target_k - Q(state_k, action_k); Q(state_k, action_k) <- "
            "Q(state_k, action_k) + learning_rate * delta_k; "
            "dopamine_deltas[step_k] += delta_k."
        ),
        "config": CONFIG,
        "reward_defaults": REWARD_DEFAULTS,
        "triplet": TRIPLET,
        "chain": {
            "gamma": CHAIN_GAMMA,
            "learning_rate": CHAIN_LR,
            "episodes": CHAIN_EPISODES,
            "policy": CHAIN_POLICY,
            "backward": _q_summary(backward),
            "convergence": convergence,
            "greedy_policy": greedy_policy,
            "gamma_sweep": gamma_sweep,
        },
        "policy_contrast": policy_contrast,
        "policy_weight_sweep": policy_weight_sweep,
        "gamma_zero_immediate_reward": gamma_zero,
        "single_reward_sweep": single_sweep,
        "multi_event_lr_sweep": lr_sweep,
        "single_event_vs_explicit_times": delta_vs_times,
        "negative_delta_mirror": negative_mirror,
        "zero_delta_gate": zero_gate,
        "dense_csr": dense_csr,
        "wrapper_matches_core": wrapper_matches_core,
        "triplet_expected_sarsa": triplet_expected,
        "csr_structure": csr_structure,
        "sparse_wrapper_deltas": sparse_wrapper_result,
        "continuation": continuation,
        "checks": checks,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("backward deltas:", backward["deltas"])
    print("backward q_table:", backward["q_table"])
    print("convergence optimal action values:",
          [round(float(v), 6) for v in q_values])
    print("greedy policy:", greedy_policy)
    print("gamma sweep q0:", {
        key: round(entry["q0"], 6) for key, entry in gamma_sweep.items()
    })
    print("policy contrast:", {
        key: {
            "expected": value.get("expected_next_value"),
            "target": value.get("td_target"),
            "delta": value.get("delta"),
        }
        for key, value in policy_contrast.items()
        if isinstance(value, dict)
    })
    print("policy weight sweep deltas:", {
        key: entry["q"]["deltas"][0]
        for key, entry in policy_weight_sweep.items()
    })
    print("policy weight sweep ee_signed_sum:", {
        key: entry["metrics"]["ee_signed_sum"]
        for key, entry in policy_weight_sweep.items()
    })
    print("gamma zero:", gamma_zero)
    print("single sweep spike counts:", single_spike_counts)
    print("lr sweep deltas:", {
        key: entry["q"]["deltas"] for key, entry in lr_sweep.items()
    })
    print("negative mirror:", negative_mirror)
    print("zero gate:", zero_gate)
    print("dense/csr:", dense_csr)
    print("triplet expected sarsa:", triplet_expected)
    print("continuation:", continuation)
    for key, value in checks.items():
        print(f"  [{'PASS' if value else 'FAIL'}] {key}")
    failed = [key for key, value in checks.items() if not value]
    print(f"checks: {len(checks) - len(failed)}/{len(checks)} true")
    print("saved:", OUT)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
