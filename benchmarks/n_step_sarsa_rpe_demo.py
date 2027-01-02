"""Reward-modulated STDP driven by a tabular on-policy n-step SARSA critic.

Reference: Sutton & Barto (2018) Reinforcement Learning: An Introduction,
2nd ed., Section 7.1 "n-step Return" and Section 7.3 "n-step Control"
(n-step Sarsa): the target of event ``k`` is the discounted sum of the next
``n`` rewards plus the discounted action value ``Q(S_{k+n}, A_{k+n})`` of the
state reached after the last reward used, where ``A_{k+n}`` is the action
actually taken in the next event (on-policy). The window is truncated by a
terminal next state, and the bootstrapping term uses whatever discount
remains when the event list ends.

Runs a dense current-based LIF network (80 excitatory, 20 inhibitory neurons)
with three-factor STDP gated by step-wise signed dopamine increments produced
by :func:`spiking_lab.reward.n_step_sarsa_rpe`. Demonstrates:

* hand-derived n-step targets, truncation at both terminals and the end of
  the event list, and ``n_step = 1`` reproducing ``sarsa_rpe`` exactly;
* convergence of the 4-state chain under the fixed behaviour policy to the
  discounted returns ``gamma^k`` for ``n_step`` in {1, 2, 3} and a gamma
  sweep;
* ``gamma = 0`` reducing every n-step target to the immediate reward;
* n-step deltas driving spike-timing plasticity (single-event sweep,
  multi-event learning-rate sweep), matching explicit release times,
  positive/negative mirror, zero-delta gating;
* dense/CSR equivalence on one shared base matrix (pair and triplet),
  wrapper-vs-core agreement, CSR structure preservation, sparse-wrapper
  acceptance and continuation with the returned ``q_table``.

Writes: benchmarks/results/n_step_sarsa_rpe_demo.json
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
from spiking_lab.reward import n_step_sarsa_rpe, sarsa_rpe  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "n_step_sarsa_rpe_demo.json"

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
CHAIN_NEXT_ACTIONS = [0, 0, 0, None]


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
        "next_actions": [
            None if v is None else int(v) for v in result["next_actions"]
        ],
        "rewards": [float(v) for v in result["rewards"]],
        "deltas": [float(v) for v in result["deltas"]],
        "td_targets": [float(v) for v in result["td_targets"]],
        "q_values_before": [float(v) for v in result["q_values_before"]],
        "q_values_after": [float(v) for v in result["q_values_after"]],
        "q_table": [
            [float(v) for v in row] for row in result["q_table"]
        ],
        "n_step": int(result["n_step"]),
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
    return simulate_lif_network_stdp(
        **kwargs, dopamine_deltas=signal["dopamine_deltas"]
    )


def _nsarsa(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    next_actions,
    n_states=2,
    n_actions=2,
    duration=CONFIG["duration"],
    dt=CONFIG["dt"],
    **kwargs,
):
    return n_step_sarsa_rpe(
        event_times,
        states,
        actions,
        rewards,
        next_states,
        next_actions,
        n_states,
        n_actions,
        duration,
        dt,
        **kwargs,
    )


def _chain_events():
    return (
        [30.0, 50.0, 70.0, 90.0],
        [0, 1, 2, 3],
        [0.0, 0.0, 0.0, 1.0],
        [1, 2, 3, None],
    )


def _run_chain_episodes(
    episodes, gamma, n_step=2, learning_rate=CHAIN_LR, q_initial=0.0
):
    times, states, rewards, next_states = _chain_events()
    table = q_initial
    result = None
    for _ in range(episodes):
        result = n_step_sarsa_rpe(
            times,
            states,
            CHAIN_ACTIONS,
            rewards,
            next_states,
            CHAIN_NEXT_ACTIONS,
            4,
            2,
            CONFIG["duration"],
            CONFIG["dt"],
            n_step=n_step,
            gamma=gamma,
            learning_rate=learning_rate,
            q_initial=table,
        )
        table = result["q_table"]
    return result


def main():
    duration = CONFIG["duration"]
    dt = CONFIG["dt"]

    # A. Hand derivation on a 3-event terminal chain (no bootstrap).
    hand = _nsarsa(
        [30.0, 50.0, 70.0], [0, 1, 2], [0, 0, 0], [1.0, 2.0, 3.0],
        [1, 2, None], [0, 0, None], n_states=3, n_step=2, gamma=0.9,
        learning_rate=0.5,
    )
    # Event 0: 1 + 0.9*2 = 2.8 -> Q(0,0)=1.4
    # Event 1: 2 + 0.9*3 = 4.7 -> Q(1,0)=2.35
    # Event 2: 3 (terminal) -> Q(2,0)=1.5
    hand_ok = bool(
        np.allclose(hand["td_targets"], [2.8, 4.7, 3.0], rtol=0, atol=1e-12)
        and np.allclose(hand["deltas"], [2.8, 4.7, 3.0], rtol=0, atol=1e-12)
        and np.allclose(
            hand["q_table"], [[1.4, 0.0], [2.35, 0.0], [1.5, 0.0]],
            rtol=0, atol=1e-12,
        )
    )

    # B. n_step = 1 reproduces sarsa_rpe exactly on the 4-state chain.
    chain_times, chain_states, chain_rewards, chain_next = _chain_events()
    one = n_step_sarsa_rpe(
        chain_times, chain_states, CHAIN_ACTIONS, chain_rewards, chain_next,
        CHAIN_NEXT_ACTIONS, 4, 2, duration, dt, n_step=1,
        gamma=CHAIN_GAMMA, learning_rate=CHAIN_LR,
    )
    sarsa = sarsa_rpe(
        chain_times, chain_states, CHAIN_ACTIONS, chain_rewards, chain_next,
        CHAIN_NEXT_ACTIONS, 4, 2, duration, dt,
        gamma=CHAIN_GAMMA, learning_rate=CHAIN_LR,
    )
    n1_match = {
        "deltas_equal": bool(
            np.allclose(one["deltas"], sarsa["deltas"], rtol=0, atol=1e-15)
        ),
        "q_table_equal": bool(
            np.allclose(one["q_table"], sarsa["q_table"], rtol=0, atol=1e-15)
        ),
        "targets_equal": bool(
            np.allclose(
                one["td_targets"], sarsa["td_targets"], rtol=0, atol=1e-15
            )
        ),
        "extra_keys": sorted(set(one) - set(sarsa)),
    }
    n1_ok = bool(
        n1_match["deltas_equal"]
        and n1_match["q_table_equal"]
        and n1_match["targets_equal"]
        and n1_match["extra_keys"] == ["n_step"]
    )

    # C. Forward chain episodes converge to the discounted returns for each
    # window length, under the fixed behaviour policy.
    convergence = {}
    convergence_ok = True
    for n_step in (1, 2, 3):
        checkpoints = (1, 10, 50, CHAIN_EPISODES)
        per_n = {}
        converged = None
        for episodes in checkpoints:
            result = _run_chain_episodes(episodes, CHAIN_GAMMA, n_step=n_step)
            per_n[str(episodes)] = {
                "q_table": [
                    [float(v) for v in row] for row in result["q_table"]
                ],
                "deltas": [float(v) for v in result["deltas"]],
            }
            if episodes == CHAIN_EPISODES:
                converged = result
        table = converged["q_table"]
        q_values = [table[0][1], table[1][0], table[2][0], table[3][0]]
        greedy_policy = [int(np.argmax(row)) for row in table]
        convergence[str(n_step)] = {
            "checkpoints": per_n,
            "optimal_action_values": TRUE_CHAIN,
            "greedy_policy": greedy_policy,
        }
        convergence_ok = convergence_ok and bool(
            np.allclose(q_values, TRUE_CHAIN, rtol=0, atol=1e-3)
            and greedy_policy == CHAIN_ACTIONS
            and all(
                per_n[str(a)]["q_table"][0][1]
                <= per_n[str(b)]["q_table"][0][1] + 1e-12
                for a, b in zip(checkpoints, checkpoints[1:])
            )
        )

    # D. Gamma sweep with n_step = 2: Q(0, action 1) -> gamma^3.
    gamma_sweep = {}
    for gamma in (0.0, 0.5, 0.9, 1.0):
        result = _run_chain_episodes(CHAIN_EPISODES, gamma, n_step=2)
        gamma_sweep[f"{gamma}"] = {
            "q_table": [
                [float(v) for v in row] for row in result["q_table"]
            ],
            "q0": float(result["q_table"][0][1]),
            "expected_gamma_pow_3": float(gamma ** 3),
        }
    gamma_sweep_ok = all(
        np.isclose(
            entry["q0"], entry["expected_gamma_pow_3"], rtol=0, atol=1e-3
        )
        for entry in gamma_sweep.values()
    )

    # E. Truncation at a terminal inside the window.
    early_terminal = _nsarsa(
        [0.0, 50.0, 100.0], [0, 1, 0], [0, 0, 0], [1.0, 2.0, 100.0],
        [1, None, None], [0, None, None], n_step=3, gamma=0.9,
        learning_rate=0.1,
    )
    terminal_ok = bool(
        np.isclose(early_terminal["td_targets"][0], 2.8, rtol=0, atol=1e-12)
        and np.isclose(early_terminal["td_targets"][1], 2.0, rtol=0, atol=1e-12)
        and np.isclose(
            early_terminal["td_targets"][2], 100.0, rtol=0, atol=1e-12
        )
    )

    # F. End-of-list bootstrap with the remaining discount gamma^n.
    list_end = _nsarsa(
        [0.0, 50.0], [0, 1], [0, 1], [1.0, 2.0], [1, 0], [1, 0],
        n_step=5, gamma=0.9, learning_rate=0.1, q_initial=1.0,
    )
    list_end_ok = bool(
        np.allclose(
            list_end["td_targets"], [3.61, 3.1349], rtol=0, atol=1e-12
        )
        and np.allclose(
            list_end["deltas"], [2.61, 2.1349], rtol=0, atol=1e-12
        )
        and np.allclose(
            list_end["q_table"], [[1.261, 1.0], [1.0, 1.21349]],
            rtol=0, atol=1e-12,
        )
    )

    # G. gamma = 0 reduces every n-step target to the immediate reward.
    gamma_zero = _nsarsa(
        [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0], [None, None],
        [None, None], n_step=3, gamma=0.0, learning_rate=0.5,
    )
    gamma_zero_ok = bool(
        np.allclose(gamma_zero["td_targets"], [0.02, 0.0], rtol=0, atol=1e-12)
        and np.allclose(gamma_zero["deltas"], [0.02, -0.01], rtol=0, atol=1e-12)
    )

    # H. Single-event reward sweep at n_step = 2 (one terminal event).
    sweep_values = (0.0, 0.005, 0.01, 0.02, 0.04)
    single_sweep = {}
    single_spike_counts = {}
    for value in sweep_values:
        signal = _nsarsa(
            [50.0], [0], [0], [value], [None], [None], n_step=2,
            gamma=CHAIN_GAMMA, learning_rate=0.1,
        )
        metrics = _metrics(_run(signal))
        single_sweep[f"{value}"] = {
            "q": _q_summary(signal),
            "delta": float(signal["deltas"][0]),
            "delta_step": int(signal["event_steps"][0]),
            "metrics": metrics,
        }
        single_spike_counts[float(value)] = metrics["spikes"]

    # I. Multi-event learning-rate sweep on the n-step table.
    lr_values = (0.0, 0.25, 0.5, 1.0)
    lr_sweep = {}
    lr_spike_counts = {}
    for lr in lr_values:
        signal = _nsarsa(
            [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0], [None, None],
            [None, None], n_step=2, gamma=CHAIN_GAMMA, learning_rate=lr,
        )
        metrics = _metrics(_run(signal))
        lr_sweep[f"{lr}"] = {"q": _q_summary(signal), "metrics": metrics}
        lr_spike_counts[float(lr)] = metrics["spikes"]

    # J. A single n-step delta equals explicit release times.
    single_delta = _nsarsa(
        [50.0], [0], [0], [0.02], [None], [None], n_step=2,
        gamma=CHAIN_GAMMA, learning_rate=0.1,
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
                rtol=1e-12, atol=1e-12,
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

    # K. Positive/negative mirror at the last step.
    positive_signal = _nsarsa(
        [299.9], [0], [0], [0.002], [None], [None], n_step=2,
        gamma=CHAIN_GAMMA, learning_rate=0.1,
    )
    negative_signal = _nsarsa(
        [299.9], [0], [0], [-0.002], [None], [None], n_step=2,
        gamma=CHAIN_GAMMA, learning_rate=0.1,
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
                positive_delta + negative_delta, 0.0, rtol=0.0, atol=1e-15
            )
        ),
        "positive_updates": int(positive_run["weight_updates"]),
        "negative_updates": int(negative_run["weight_updates"]),
    }

    # L. Zero-delta gate blocks plasticity.
    zero_signal = _nsarsa(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None],
        [None, None], n_step=2, gamma=CHAIN_GAMMA, learning_rate=0.5,
    )
    zero_run = _run(zero_signal)
    plain_run = simulate_lif_network_stdp(**CONFIG)
    zero_gate = {
        "delta": float(zero_signal["deltas"][0]),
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

    # M. Dense/CSR equivalence on one shared base matrix, pair and triplet.
    multi_nsarsa = _nsarsa(
        [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0], [None, None],
        [None, None], n_step=2, gamma=CHAIN_GAMMA, learning_rate=0.5,
    )
    core_dense = _simulate_stdp_dynamics(
        base.copy(),
        **_core_common(dopamine_deltas=multi_nsarsa["dopamine_deltas"]),
    )
    core_csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()),
        **_core_common(dopamine_deltas=multi_nsarsa["dopamine_deltas"]),
    )
    dense_csr = {
        "weight_updates_dense": int(core_dense["weight_updates"]),
        "weight_updates_csr": int(core_csr["weight_updates"]),
        "weights_allclose": bool(
            np.allclose(
                _to_dense(core_dense["weights"]),
                _to_dense(core_csr["weights"]),
                rtol=1e-12, atol=1e-12,
            )
        ),
        "weight_delta_allclose": bool(
            np.allclose(
                _to_dense(core_dense["weight_delta"]),
                _to_dense(core_csr["weight_delta"]),
                rtol=1e-12, atol=1e-12,
            )
        ),
        "spike_neurons_equal": bool(
            np.array_equal(
                core_dense["spike_neurons"], core_csr["spike_neurons"]
            )
        ),
    }
    wrapper_run = _run(multi_nsarsa)
    wrapper_matches_core = bool(
        np.allclose(
            _to_dense(core_dense["weights"]),
            _to_dense(wrapper_run["weights"]),
            rtol=1e-12, atol=1e-12,
        )
    )

    triplet_common = _core_common(
        dopamine_deltas=multi_nsarsa["dopamine_deltas"], **TRIPLET
    )
    triplet_dense = _simulate_stdp_dynamics(base.copy(), **triplet_common)
    triplet_csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **triplet_common
    )
    triplet_nsarsa = {
        "config": TRIPLET,
        "weight_updates_dense": int(triplet_dense["weight_updates"]),
        "weight_updates_csr": int(triplet_csr["weight_updates"]),
        "weights_allclose": bool(
            np.allclose(
                _to_dense(triplet_dense["weights"]),
                _to_dense(triplet_csr["weights"]),
                rtol=1e-12, atol=1e-12,
            )
        ),
        "weight_delta_allclose": bool(
            np.allclose(
                _to_dense(triplet_dense["weight_delta"]),
                _to_dense(triplet_csr["weight_delta"]),
                rtol=1e-12, atol=1e-12,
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

    # N. Sparse wrapper accepts an n-step delta signal.
    small = dict(
        n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0
    )
    small_nsarsa = _nsarsa(
        [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0], [None, None],
        [None, None], n_states=1, n_actions=1, duration=small["duration"],
        dt=small["dt"], n_step=2, gamma=CHAIN_GAMMA, learning_rate=0.5,
    )
    sparse_wrapper = simulate_lif_network_stdp_sparse(
        **small, dopamine_deltas=small_nsarsa["dopamine_deltas"]
    )
    sparse_wrapper_result = {
        "is_csr": bool(sparse.isspmatrix_csr(sparse_wrapper["weights"])),
        "weight_updates": int(sparse_wrapper["weight_updates"]),
        "all_finite": bool(np.all(np.isfinite(sparse_wrapper["weights"].data))),
    }

    # O. Continuation with n_step = 1: feeding q_table back reproduces one
    # longer call.
    full = _nsarsa(
        [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0], [None, None],
        [None, None], n_step=1, gamma=CHAIN_GAMMA, learning_rate=0.5,
    )
    first = _nsarsa(
        [50.0], [0], [0], [0.02], [None], [None], n_step=1,
        gamma=CHAIN_GAMMA, learning_rate=0.5,
    )
    second = _nsarsa(
        [120.0], [0], [0], [0.0], [None], [None], n_step=1,
        gamma=CHAIN_GAMMA, learning_rate=0.5, q_initial=first["q_table"],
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

    # P. Checks.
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
    single_feedback = (
        single_spike_counts[0.04] != single_spike_counts[0.0]
    )
    lr_feedback = lr_spike_counts[1.0] != lr_spike_counts[0.0]

    checks = {
        "nsarsa_backward_chain_matches_hand_derivation": hand_ok,
        "nsarsa_n1_matches_sarsa_exactly": n1_ok,
        "nsarsa_chain_converges_to_discounted_returns": bool(
            convergence_ok
        ),
        "nsarsa_gamma_sweep_discounts_return": bool(gamma_sweep_ok),
        "nsarsa_terminal_truncates_window": terminal_ok,
        "nsarsa_list_end_bootstraps_with_remaining_discount": list_end_ok,
        "nsarsa_gamma_zero_uses_immediate_reward": gamma_zero_ok,
        "nsarsa_single_sweep_reward_feedback_changes_spiking": bool(
            single_feedback
        ),
        "nsarsa_single_sweep_zero_reward_blocks_plasticity": bool(
            single_sweep["0.0"]["metrics"]["weight_updates"] == 0
            and single_sweep["0.0"]["metrics"]["ee_max_abs_delta"] == 0.0
        ),
        "nsarsa_single_sweep_grows_weights_within_bounds": bool(
            grows_within_bounds
        ),
        "nsarsa_multi_event_lr_zero_uses_raw_rewards": lr0_ok,
        "nsarsa_multi_event_lr_quarter_tracks_expected": lr025_ok,
        "nsarsa_multi_event_lr_half_tracks_expected": lr05_ok,
        "nsarsa_multi_event_lr_one_tracks_rewards": lr1_ok,
        "nsarsa_multi_event_reward_feedback_changes_spiking": bool(
            lr_feedback
        ),
        "nsarsa_single_event_matches_explicit_release_times": bool(
            delta_vs_times["weights_allclose"]
            and delta_vs_times["weight_updates_equal"]
        ),
        "nsarsa_negative_delta_mirrors_positive": bool(
            negative_mirror["sum_allclose_zero"]
            and negative_mirror["positive_updates"]
            == negative_mirror["negative_updates"]
        ),
        "nsarsa_zero_delta_gates_all_plasticity": bool(
            zero_gate["weight_updates"] == 0
            and zero_gate["weights_equal_initial"]
            and zero_gate["plain_st_stdp_weight_updates"] > 0
        ),
        "nsarsa_dense_csr_core_equivalent": bool(
            dense_csr["weight_updates_dense"] > 0
            and dense_csr["weight_updates_dense"]
            == dense_csr["weight_updates_csr"]
            and dense_csr["weights_allclose"]
            and dense_csr["weight_delta_allclose"]
            and dense_csr["spike_neurons_equal"]
        ),
        "nsarsa_wrapper_matches_core": wrapper_matches_core,
        "nsarsa_triplet_dense_csr_equivalent": bool(
            triplet_nsarsa["weight_updates_dense"] > 0
            and triplet_nsarsa["weight_updates_dense"]
            == triplet_nsarsa["weight_updates_csr"]
            and triplet_nsarsa["weights_allclose"]
            and triplet_nsarsa["weight_delta_allclose"]
        ),
        "nsarsa_csr_structure_preserved": bool(
            csr_structure["is_csr"]
            and csr_structure["nnz_preserved"]
            and csr_structure["indptr_preserved"]
            and csr_structure["indices_preserved"]
        ),
        "nsarsa_sparse_wrapper_accepts_deltas": bool(
            sparse_wrapper_result["is_csr"]
            and sparse_wrapper_result["weight_updates"] > 0
            and sparse_wrapper_result["all_finite"]
        ),
        "nsarsa_all_metrics_finite": bool(
            all(item["metrics"]["all_finite"] for item in single_sweep.values())
            and all(
                entry["metrics"]["all_finite"] for entry in lr_sweep.values()
            )
        ),
        "nsarsa_continuation_matches_single_call": continuation_ok,
    }

    payload = {
        "description": (
            "Reward-modulated (three-factor) STDP driven by a tabular on-policy "
            "n-step SARSA critic. Events carry a state, a taken action, a "
            "reward, an optional next state and the next taken action; "
            "target_k = sum_{i=0..n-1} gamma^i * reward_{k+i} + "
            "gamma^n * Q(next_state_{k+n-1}, next_action_{k+n-1}) when the "
            "window is not truncated, delta_k = target_k - Q(state_k, action_k), "
            "updates the visited state-action value and gates the eligibility "
            "trace through the standard dopamine kernel (default baseline 0). "
            "A terminal next state truncates the window; an event list that "
            "ends first bootstraps with the accumulated discount. With "
            "n_step=1 the rule is exactly sarsa_rpe; with gamma=0 the target "
            "is the immediate reward regardless of the window length."
        ),
        "reference": (
            "Sutton & Barto (2018) Reinforcement Learning: An Introduction, "
            "2nd ed., MIT Press, Section 7.1 (n-step return) and Section 7.3 "
            "(n-step Sarsa); Rummery & Niranjan (1994); "
            "Schultz, Dayan & Montague (1997); "
            "Fremaux & Gerstner (2016) three-factor reward-modulated STDP."
        ),
        "rule": (
            "target_k = sum_{i=0..n-1} gamma^i reward_{k+i} "
            "+ gamma^n Q(next_state_{k+n-1}, next_action_{k+n-1}); "
            "delta_k = target_k - Q(state_k, action_k); "
            "Q(state_k, action_k) <- Q(state_k, action_k) "
            "+ learning_rate * delta_k; dopamine_deltas[step_k] += delta_k."
        ),
        "config": CONFIG,
        "reward_defaults": REWARD_DEFAULTS,
        "triplet": TRIPLET,
        "hand_derivation": {
            "n_step": 2,
            "gamma": 0.9,
            "learning_rate": 0.5,
            "result": _q_summary(hand),
        },
        "n_step_one_vs_sarsa": n1_match,
        "chain": {
            "gamma": CHAIN_GAMMA,
            "learning_rate": CHAIN_LR,
            "episodes": CHAIN_EPISODES,
            "actions": CHAIN_ACTIONS,
            "next_actions": CHAIN_NEXT_ACTIONS,
            "convergence": convergence,
            "gamma_sweep": gamma_sweep,
        },
        "terminal_truncation": _q_summary(early_terminal),
        "list_end_bootstrap": _q_summary(list_end),
        "gamma_zero_immediate_reward": _q_summary(gamma_zero),
        "single_reward_sweep": single_sweep,
        "multi_event_lr_sweep": lr_sweep,
        "single_event_vs_explicit_times": delta_vs_times,
        "negative_delta_mirror": negative_mirror,
        "zero_delta_gate": zero_gate,
        "dense_csr": dense_csr,
        "wrapper_matches_core": wrapper_matches_core,
        "triplet_nsarsa": triplet_nsarsa,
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

    print("hand deltas:", hand["deltas"])
    print("hand q_table:", hand["q_table"])
    print("n_step=1 vs sarsa:", n1_match)
    for n_step in (1, 2, 3):
        entry = convergence[str(n_step)]
        table = entry["checkpoints"][str(CHAIN_EPISODES)]["q_table"]
        print(
            "convergence n_step=%d:" % n_step,
            [round(float(table[i][a]), 6)
             for i, a in enumerate(CHAIN_ACTIONS)],
            "greedy:", entry["greedy_policy"],
        )
    print("gamma sweep q0:", {
        key: round(entry["q0"], 6) for key, entry in gamma_sweep.items()
    })
    print("terminal truncation targets:", early_terminal["td_targets"])
    print("list-end bootstrap:", {
        "targets": list_end["td_targets"],
        "deltas": list_end["deltas"],
    })
    print("gamma zero:", {
        "targets": gamma_zero["td_targets"],
        "deltas": gamma_zero["deltas"],
    })
    print("single sweep spike counts:", single_spike_counts)
    print("lr sweep deltas:", {
        key: entry["q"]["deltas"] for key, entry in lr_sweep.items()
    })
    print("negative mirror:", negative_mirror)
    print("zero gate:", zero_gate)
    print("dense/csr:", dense_csr)
    print("triplet nsarsa:", triplet_nsarsa)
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
