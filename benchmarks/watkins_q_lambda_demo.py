"""Reward-modulated STDP driven by a tabular Watkins's Q(lambda) critic.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 7.6 and the boxed "Tabular Q(lambda)" algorithm (p. 175 in
the 2nd printing):

    delta = R + gamma * max_a' Q(S', a') - Q(S, A)
    E(S, A) <- E(S, A) + 1
    Q <- Q + alpha * delta * E
    if A' is greedy for S' (w.r.t. the updated Q):
        E <- gamma * lambda * E
    else:
        E <- 0

The critic is off-policy: the bootstrap uses the greedy maximum, and the
behaviour policy's next action only decides whether the action-value
eligibility traces survive (the Watkins cutoff). ``lamda = 0`` reproduces
one-step Q-learning, ``gamma = 0`` ignores traces and bootstrapping, and
terminal events reset all traces.

Runs a dense current-based LIF network (80 excitatory, 20 inhibitory neurons)
with three-factor STDP gated by step-wise signed dopamine increments produced
by :func:`spiking_lab.reward.watkins_q_lambda_rpe`. Demonstrates:

* hand-derived backward chain with trace decay ``(gamma * lambda)^k``;
* ``lamda = 0`` matching ``q_learning_rpe`` exactly and ``gamma = 0`` ignoring
  traces for every lambda;
* chain convergence to the discounted returns for several lambda values and a
  gamma sweep, including greedy-policy optimality;
* the Watkins cutoff (non-greedy next action resets traces) and the greedy
  next action keeping them, plus the off-policy greedy bootstrap (contrasted
  with on-policy SARSA);
* delta signals driving spike-timing plasticity (single-event sweep,
  multi-event learning-rate sweep), matching explicit release times,
  positive/negative mirror and zero-delta gating;
* dense/CSR equivalence on one shared base matrix (pair and triplet),
  wrapper-vs-core agreement, CSR structure preservation, sparse-wrapper
  acceptance and continuation with the returned ``q_table``.

Writes: benchmarks/results/watkins_q_lambda_demo.json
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
    q_learning_rpe,
    sarsa_rpe,
    watkins_q_lambda_rpe,
)

OUT = ROOT / "benchmarks" / "results" / "watkins_q_lambda_demo.json"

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
CHAIN_LAMDA = 0.9
CHAIN_LR = 0.5
CHAIN_EPISODES = 300
TRUE_CHAIN = [0.729, 0.81, 0.9, 1.0]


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
            None if v is None else int(v)
            for v in result.get("next_actions", [])
        ],
        "rewards": [float(v) for v in result["rewards"]],
        "deltas": [float(v) for v in result["deltas"]],
        "td_targets": [float(v) for v in result["td_targets"]],
        "q_values_before": [float(v) for v in result["q_values_before"]],
        "q_values_after": [float(v) for v in result["q_values_after"]],
        "q_table": [
            [float(v) for v in row] for row in result["q_table"]
        ],
        "eligibility_table": [
            [float(v) for v in row]
            for row in result.get("eligibility_table", [])
        ],
        "gamma": float(result["gamma"]),
        "lamda": (
            None if result.get("lamda") is None else float(result["lamda"])
        ),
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


def _chain_events():
    times = [30.0, 50.0, 70.0, 90.0]
    states = [0, 1, 2, 3]
    actions = [0, 0, 0, 0]
    rewards = [0.0, 0.0, 0.0, 1.0]
    next_states = [1, 2, 3, None]
    next_actions = [0, 0, 0, None]
    return times, states, actions, rewards, next_states, next_actions


def _run_chain_episodes(
    episodes, gamma, learning_rate=CHAIN_LR, lamda=CHAIN_LAMDA, q_initial=0.0
):
    times, states, actions, rewards, next_states, next_actions = _chain_events()
    table = q_initial
    result = None
    checkpoints = {}
    for episode in range(1, episodes + 1):
        result = watkins_q_lambda_rpe(
            times,
            states,
            actions,
            rewards,
            next_states,
            next_actions,
            4,
            1,
            CONFIG["duration"],
            CONFIG["dt"],
            gamma=gamma,
            lamda=lamda,
            learning_rate=learning_rate,
            q_initial=table,
        )
        table = result["q_table"]
        if episode in (1, 10, 50, episodes):
            checkpoints[str(episode)] = {
                "q_table": [
                    [float(v) for v in row] for row in table
                ],
                "deltas": [float(v) for v in result["deltas"]],
            }
    greedy = [
        int(np.argmax(row)) for row in table
    ] if isinstance(table, list) else None
    q0 = float(table[0][0]) if isinstance(table, list) else float(table)
    return {
        "episodes": episodes,
        "gamma": float(gamma),
        "lamda": float(lamda),
        "learning_rate": float(learning_rate),
        "checkpoints": checkpoints,
        "final_q_table": [[float(v) for v in row] for row in table],
        "q0": q0,
        "greedy_policy": greedy,
        "deltas": [float(v) for v in result["deltas"]],
    }


def main():
    duration = CONFIG["duration"]
    dt = CONFIG["dt"]

    # A. Hand-derived backward chain: state-action traces decay by
    #    gamma*lambda = 0.81 and accumulate toward the terminal reward.
    hand = watkins_q_lambda_rpe(
        [50.0, 100.0, 150.0, 200.0],
        [0, 1, 2, 3],
        [0, 0, 0, 0],
        [0.0, 0.0, 0.0, 1.0],
        [1, 2, 3, None],
        [0, 0, 0, None],
        4,
        2,
        300.0,
        0.1,
        gamma=0.9,
        lamda=0.9,
        learning_rate=0.5,
    )
    expected_hand = [
        [0.2657205, 0.0],
        [0.32805, 0.0],
        [0.405, 0.0],
        [0.5, 0.0],
    ]
    hand_ok = bool(
        np.allclose(hand["q_table"], expected_hand, rtol=0, atol=1e-12)
        and np.allclose(hand["deltas"], [0, 0, 0, 1.0], rtol=0, atol=1e-12)
        and np.allclose(
            hand["eligibility_table"],
            np.zeros((4, 2)),
            rtol=0,
            atol=1e-12,
        )
    )

    # B. lamda = 0 reproduces one-step Q-learning exactly.
    q_events = dict(
        event_times=[50.0, 100.0, 150.0, 200.0],
        states=[0, 1, 0, 1],
        actions=[0, 1, 1, 0],
        rewards=[1.0, 0.0, 0.5, -0.5],
        next_states=[1, 1, 0, None],
        next_actions=[0, 0, 1, None],
    )
    lam0 = watkins_q_lambda_rpe(
        q_events["event_times"],
        q_events["states"],
        q_events["actions"],
        q_events["rewards"],
        q_events["next_states"],
        q_events["next_actions"],
        2,
        2,
        duration,
        dt,
        gamma=0.9,
        lamda=0.0,
        learning_rate=0.25,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    ql_same = q_learning_rpe(
        q_events["event_times"],
        q_events["states"],
        q_events["actions"],
        q_events["rewards"],
        q_events["next_states"],
        2,
        2,
        duration,
        dt,
        gamma=0.9,
        learning_rate=0.25,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    lambda_zero_ok = bool(
        np.allclose(
            lam0["deltas"], ql_same["deltas"], rtol=0, atol=1e-12
        )
        and np.allclose(
            lam0["td_targets"], ql_same["td_targets"], rtol=0, atol=1e-12
        )
        and np.allclose(
            lam0["q_values_before"],
            ql_same["q_values_before"],
            rtol=0,
            atol=1e-12,
        )
        and np.allclose(
            lam0["q_values_after"],
            ql_same["q_values_after"],
            rtol=0,
            atol=1e-12,
        )
        and np.allclose(
            lam0["q_table"], ql_same["q_table"], rtol=0, atol=1e-12
        )
        and np.allclose(
            lam0["dopamine_deltas"],
            ql_same["dopamine_deltas"],
            rtol=0,
            atol=1e-12,
        )
        and np.allclose(
            lam0["eligibility_table"],
            np.zeros((2, 2)),
            rtol=0,
            atol=1e-12,
        )
    )

    # C. gamma = 0 ignores traces and bootstrapping for every lambda.
    gamma_zero = {}
    gamma_zero_ok = True
    for lamda in (0.0, 0.5, 0.9, 1.0):
        res = watkins_q_lambda_rpe(
            q_events["event_times"],
            q_events["states"],
            q_events["actions"],
            q_events["rewards"],
            q_events["next_states"],
            q_events["next_actions"],
            2,
            2,
            duration,
            dt,
            gamma=0.0,
            lamda=lamda,
            learning_rate=0.5,
        )
        ql = q_learning_rpe(
            q_events["event_times"],
            q_events["states"],
            q_events["actions"],
            q_events["rewards"],
            q_events["next_states"],
            2,
            2,
            duration,
            dt,
            gamma=0.0,
            learning_rate=0.5,
        )
        same = bool(
            np.allclose(res["deltas"], ql["deltas"], rtol=0, atol=1e-12)
            and np.allclose(
                res["td_targets"], ql["td_targets"], rtol=0, atol=1e-12
            )
            and np.allclose(
                res["q_table"], ql["q_table"], rtol=0, atol=1e-12
            )
        )
        gamma_zero_ok = gamma_zero_ok and same
        gamma_zero[f"{lamda}"] = {
            "deltas": [float(v) for v in res["deltas"]],
            "q_table": [[float(v) for v in row] for row in res["q_table"]],
            "matches_q_learning": same,
            "eligibility_table": [
                [float(v) for v in row] for row in res["eligibility_table"]
            ],
        }

    # D. Chain convergence to the discounted returns for several lambda.
    convergence = {}
    convergence_ok = True
    for lamda in (0.5, 0.9):
        entry = _run_chain_episodes(
            CHAIN_EPISODES, CHAIN_GAMMA, lamda=lamda
        )
        final_q = [row[0] for row in entry["final_q_table"]]
        ok = bool(
            np.allclose(final_q, TRUE_CHAIN, rtol=0, atol=1e-6)
            and entry["greedy_policy"] == [0, 0, 0, 0]
        )
        convergence_ok = convergence_ok and ok
        entry["converged_to_discounted_returns"] = ok
        entry["true_chain"] = TRUE_CHAIN
        convergence[f"{lamda}"] = entry

    # E. Gamma sweep under lambda = 0.9.
    gamma_sweep = {}
    gamma_sweep_ok = True
    for gamma in (0.0, 0.5, 0.9, 1.0):
        entry = _run_chain_episodes(
            200, gamma, lamda=CHAIN_LAMDA, q_initial=0.0
        )
        expected_q0 = float(gamma) ** 3 if gamma < 1.0 else 1.0
        ok = bool(
            np.isclose(entry["q0"], expected_q0, rtol=0, atol=1e-6)
        )
        gamma_sweep_ok = gamma_sweep_ok and ok
        entry["expected_q0"] = expected_q0
        entry["ok"] = ok
        gamma_sweep[f"{gamma}"] = entry

    # F. Trace decay in the single-event case: eligibility = gamma*lamda.
    lambda_sweep = {}
    lambda_sweep_ok = True
    for lamda in (0.0, 0.5, 0.9, 1.0):
        res = watkins_q_lambda_rpe(
            [50.0], [0], [1], [0.0], [1], [0],
            2, 2, duration, dt,
            gamma=0.9, lamda=lamda, learning_rate=0.0,
        )
        decay = 0.9 * lamda
        ok = bool(
            np.isclose(
                res["eligibility_table"][0][1], decay, rtol=0, atol=1e-12
            )
            and np.isclose(
                res["eligibility_table"][1][0], 0.0, rtol=0, atol=1e-12
            )
            and np.isclose(res["deltas"][0], 0.0, rtol=0, atol=1e-12)
        )
        lambda_sweep_ok = lambda_sweep_ok and ok
        lambda_sweep[f"{lamda}"] = {
            "q": _q_summary(res),
            "expected_eligibility": decay,
            "ok": ok,
        }

    # G. Watkins cutoff: a non-greedy next action resets the traces while a
    #    greedy one keeps them; both share the same greedy-max bootstrap.
    greedy_res = watkins_q_lambda_rpe(
        [50.0], [0], [0], [0.0], [1], [0],
        2, 2, duration, dt,
        gamma=0.9, lamda=0.9, learning_rate=0.1,
        q_initial=[[0.0, 0.0], [0.4, 0.0]],
    )
    nongreedy_res = watkins_q_lambda_rpe(
        [50.0], [0], [0], [0.0], [1], [1],
        2, 2, duration, dt,
        gamma=0.9, lamda=0.9, learning_rate=0.1,
        q_initial=[[0.0, 0.0], [0.4, 0.0]],
    )
    trace_cutoff = {
        "greedy": {
            "q": _q_summary(greedy_res),
            "targets": [float(v) for v in greedy_res["td_targets"]],
        },
        "nongreedy": {
            "q": _q_summary(nongreedy_res),
            "targets": [float(v) for v in nongreedy_res["td_targets"]],
        },
    }
    cutoff_ok = bool(
        np.allclose(
            greedy_res["td_targets"],
            nongreedy_res["td_targets"],
            rtol=0,
            atol=1e-12,
        )
        and np.allclose(
            greedy_res["q_table"],
            nongreedy_res["q_table"],
            rtol=0,
            atol=1e-12,
        )
        and np.isclose(
            greedy_res["eligibility_table"][0][0],
            0.81,
            rtol=0,
            atol=1e-12,
        )
        and np.allclose(
            nongreedy_res["eligibility_table"],
            np.zeros((2, 2)),
            rtol=0,
            atol=1e-12,
        )
        and np.isclose(
            greedy_res["td_targets"][0], 0.36, rtol=0, atol=1e-12
        )
    )
    greedy_kept = bool(
        np.isclose(
            greedy_res["eligibility_table"][0][0],
            0.81,
            rtol=0,
            atol=1e-12,
        )
        and np.isclose(
            greedy_res["eligibility_table"][1][0], 0.0, rtol=0, atol=1e-12
        )
    )

    # H. Multi-event cutoff episode (hand-derived in tests):
    #    deltas [1.9, 0.9, 0.0], final traces zero, Q updated through the
    #    still-alive trace at (0, 0).
    cutoff_episode = watkins_q_lambda_rpe(
        [50.0, 100.0, 150.0],
        [0, 1, 0],
        [0, 1, 1],
        [1.0, 0.0, 0.0],
        [1, 1, None],
        [0, 1, None],
        2, 2, duration, dt,
        gamma=0.9, lamda=0.9, learning_rate=0.1,
        q_initial=[[0.0, 0.0], [1.0, 0.0]],
    )
    cutoff_episode_ok = bool(
        np.allclose(
            cutoff_episode["deltas"], [1.9, 0.9, 0.0], rtol=0, atol=1e-12
        )
        and np.allclose(
            cutoff_episode["q_table"],
            [[0.2629, 0.0], [1.0, 0.09]],
            rtol=0,
            atol=1e-12,
        )
        and np.allclose(
            cutoff_episode["eligibility_table"],
            np.zeros((2, 2)),
            rtol=0,
            atol=1e-12,
        )
    )

    # I. Off-policy bootstrap vs on-policy SARSA: with a non-greedy next
    #    action the targets differ (Q-learning max vs Q(s', a'<star>)).
    sarsa_res = sarsa_rpe(
        [50.0], [0], [0], [0.0], [1], [1],
        2, 2, duration, dt,
        gamma=0.9, learning_rate=0.1,
        q_initial=[[0.0, 0.0], [0.4, 0.0]],
    )
    bootstrap_ok = bool(
        np.allclose(
            nongreedy_res["td_targets"], [0.36], rtol=0, atol=1e-12
        )
        and np.allclose(
            sarsa_res["td_targets"], [0.0], rtol=0, atol=1e-12
        )
        and not np.allclose(
            nongreedy_res["q_table"], sarsa_res["q_table"], rtol=0, atol=1e-12
        )
    )

    # J. Single-event reward sweep: one terminal event, delta = reward.
    sweep_values = (0.0, 0.005, 0.01, 0.02, 0.04)
    single_sweep = {}
    single_spike_counts = {}
    for value in sweep_values:
        signal = watkins_q_lambda_rpe(
            [50.0], [0], [0], [value], [None], [None],
            2, 2, duration, dt,
            gamma=CHAIN_GAMMA, lamda=CHAIN_LAMDA, learning_rate=0.1,
        )
        metrics = _metrics(_run(signal))
        single_sweep[f"{value}"] = {
            "q": _q_summary(signal),
            "delta": float(signal["deltas"][0]),
            "delta_step": int(signal["event_steps"][0]),
            "metrics": metrics,
        }
        single_spike_counts[float(value)] = metrics["spikes"]

    # K. Multi-event learning-rate sweep on the Q table.
    lr_values = (0.0, 0.25, 0.5, 1.0)
    lr_sweep = {}
    lr_spike_counts = {}
    for lr in lr_values:
        signal = watkins_q_lambda_rpe(
            [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0],
            [None, None], [None, None],
            2, 2, duration, dt,
            gamma=CHAIN_GAMMA, lamda=CHAIN_LAMDA, learning_rate=lr,
        )
        metrics = _metrics(_run(signal))
        lr_sweep[f"{lr}"] = {"q": _q_summary(signal), "metrics": metrics}
        lr_spike_counts[float(lr)] = metrics["spikes"]

    # L. A single Watkins delta equals explicit release times.
    single_delta = watkins_q_lambda_rpe(
        [50.0], [0], [0], [0.02], [None], [None],
        2, 2, duration, dt,
        gamma=CHAIN_GAMMA, lamda=CHAIN_LAMDA, learning_rate=0.1,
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

    # M. Positive/negative mirror at the last step (no later feedback).
    positive_signal = watkins_q_lambda_rpe(
        [299.9], [0], [0], [0.002], [None], [None],
        2, 2, duration, dt,
        gamma=CHAIN_GAMMA, lamda=CHAIN_LAMDA, learning_rate=0.1,
    )
    negative_signal = watkins_q_lambda_rpe(
        [299.9], [0], [0], [-0.002], [None], [None],
        2, 2, duration, dt,
        gamma=CHAIN_GAMMA, lamda=CHAIN_LAMDA, learning_rate=0.1,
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

    # N. Zero-delay gate: a zero-reward Watkins signal blocks plasticity.
    zero_signal = watkins_q_lambda_rpe(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0],
        [None, None], [None, None],
        2, 2, duration, dt,
        gamma=CHAIN_GAMMA, lamda=CHAIN_LAMDA, learning_rate=0.5,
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

    # O. Dense/CSR equivalence on one shared base matrix, pair and triplet.
    multi_wql = watkins_q_lambda_rpe(
        [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0],
        [None, None], [None, None],
        2, 2, duration, dt,
        gamma=CHAIN_GAMMA, lamda=CHAIN_LAMDA, learning_rate=0.5,
    )
    core_dense = _simulate_stdp_dynamics(
        base.copy(),
        **_core_common(dopamine_deltas=multi_wql["dopamine_deltas"]),
    )
    core_csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()),
        **_core_common(dopamine_deltas=multi_wql["dopamine_deltas"]),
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
    wrapper_run = _run(multi_wql)
    wrapper_matches_core = bool(
        np.allclose(
            _to_dense(core_dense["weights"]),
            _to_dense(wrapper_run["weights"]),
            rtol=1e-12,
            atol=1e-12,
        )
    )

    triplet_common = _core_common(
        dopamine_deltas=multi_wql["dopamine_deltas"], **TRIPLET
    )
    triplet_dense = _simulate_stdp_dynamics(base.copy(), **triplet_common)
    triplet_csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **triplet_common
    )
    triplet_wql = {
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

    # P. Sparse wrapper accepts a Watkins delta signal.
    small = dict(
        n_exc=40, n_inh=10, p_connect=0.1, duration=150.0, dt=0.1, seed=0
    )
    small_wql = watkins_q_lambda_rpe(
        [50.0, 120.0], [0, 0], [0, 1], [0.02, 0.0],
        [None, None], [None, None],
        2, 2, small["duration"], small["dt"],
        gamma=CHAIN_GAMMA, lamda=CHAIN_LAMDA, learning_rate=0.1,
    )
    sparse_wrapper = simulate_lif_network_stdp_sparse(
        **small, dopamine_deltas=small_wql["dopamine_deltas"]
    )
    sparse_wrapper_result = {
        "is_csr": bool(sparse.isspmatrix_csr(sparse_wrapper["weights"])),
        "weight_updates": int(sparse_wrapper["weight_updates"]),
        "all_finite": bool(np.all(np.isfinite(sparse_wrapper["weights"].data))),
    }

    # Q. Continuation: with lamda = 0 feeding q_table back reproduces one
    #    longer call (action-value traces do not leak across calls anyway).
    full = watkins_q_lambda_rpe(
        [50.0, 120.0], [0, 0], [0, 0], [0.02, 0.0],
        [None, None], [None, None],
        2, 2, duration, dt,
        gamma=CHAIN_GAMMA, lamda=0.0, learning_rate=0.5,
    )
    first = watkins_q_lambda_rpe(
        [50.0], [0], [0], [0.02], [None], [None],
        2, 2, duration, dt,
        gamma=CHAIN_GAMMA, lamda=0.0, learning_rate=0.5,
    )
    second = watkins_q_lambda_rpe(
        [120.0], [0], [0], [0.0], [None], [None],
        2, 2, duration, dt,
        gamma=CHAIN_GAMMA, lamda=0.0, learning_rate=0.5,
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

    # R. Checks.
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
        "wqlambda_hand_chain_matches_hand_derivation": hand_ok,
        "wqlambda_lambda_zero_matches_q_learning": lambda_zero_ok,
        "wqlambda_gamma_zero_ignores_traces": bool(gamma_zero_ok),
        "wqlambda_chain_converges_to_discounted_returns": bool(
            convergence_ok
        ),
        "wqlambda_gamma_sweep_discounts_return": bool(gamma_sweep_ok),
        "wqlambda_lambda_sweep_sets_trace_decay": bool(lambda_sweep_ok),
        "wqlambda_cutoff_resets_traces_for_nongreedy_next_action": bool(
            cutoff_ok
        ),
        "wqlambda_cutoff_episode_hand_derivation": bool(cutoff_episode_ok),
        "wqlambda_greedy_next_action_keeps_traces": greedy_kept,
        "wqlambda_bootstrap_uses_greedy_max": bool(bootstrap_ok),
        "wqlambda_single_sweep_reward_feedback_changes_spiking": bool(
            single_feedback
        ),
        "wqlambda_single_sweep_zero_reward_blocks_plasticity": bool(
            single_sweep["0.0"]["metrics"]["weight_updates"] == 0
            and single_sweep["0.0"]["metrics"]["ee_max_abs_delta"] == 0.0
        ),
        "wqlambda_single_sweep_grows_weights_within_bounds": bool(
            grows_within_bounds
        ),
        "wqlambda_multi_event_lr_zero_uses_raw_rewards": lr0_ok,
        "wqlambda_multi_event_lr_quarter_tracks_expected": lr025_ok,
        "wqlambda_multi_event_lr_half_tracks_expected": lr05_ok,
        "wqlambda_multi_event_lr_one_tracks_rewards": lr1_ok,
        "wqlambda_multi_event_reward_feedback_changes_spiking": bool(
            lr_feedback
        ),
        "wqlambda_single_event_matches_explicit_release_times": bool(
            delta_vs_times["weights_allclose"]
            and delta_vs_times["weight_updates_equal"]
        ),
        "wqlambda_negative_delta_mirrors_positive": bool(
            negative_mirror["sum_allclose_zero"]
            and negative_mirror["positive_updates"]
            == negative_mirror["negative_updates"]
        ),
        "wqlambda_zero_delta_gates_all_plasticity": bool(
            zero_gate["weight_updates"] == 0
            and zero_gate["weights_equal_initial"]
            and zero_gate["plain_st_stdp_weight_updates"] > 0
        ),
        "wqlambda_dense_csr_core_equivalent": bool(
            dense_csr["weight_updates_dense"] > 0
            and dense_csr["weight_updates_dense"]
            == dense_csr["weight_updates_csr"]
            and dense_csr["weights_allclose"]
            and dense_csr["weight_delta_allclose"]
            and dense_csr["spike_neurons_equal"]
        ),
        "wqlambda_wrapper_matches_core": wrapper_matches_core,
        "wqlambda_triplet_dense_csr_equivalent": bool(
            triplet_wql["weight_updates_dense"] > 0
            and triplet_wql["weight_updates_dense"]
            == triplet_wql["weight_updates_csr"]
            and triplet_wql["weights_allclose"]
            and triplet_wql["weight_delta_allclose"]
        ),
        "wqlambda_csr_structure_preserved": bool(
            csr_structure["is_csr"]
            and csr_structure["nnz_preserved"]
            and csr_structure["indptr_preserved"]
            and csr_structure["indices_preserved"]
        ),
        "wqlambda_sparse_wrapper_accepts_deltas": bool(
            sparse_wrapper_result["is_csr"]
            and sparse_wrapper_result["weight_updates"] > 0
            and sparse_wrapper_result["all_finite"]
        ),
        "wqlambda_all_metrics_finite": bool(
            all(item["metrics"]["all_finite"] for item in single_sweep.values())
            and all(
                entry["metrics"]["all_finite"] for entry in lr_sweep.values()
            )
        ),
        "wqlambda_continuation_matches_single_call_for_lambda_zero": bool(
            continuation_ok
        ),
    }

    payload = {
        "description": (
            "Reward-modulated (three-factor) STDP driven by a tabular "
            "Watkins Q(lambda) critic. Events carry a state, an action, a "
            "reward, an optional next state and the next behaviour action; "
            "delta = reward + gamma * max_a' Q(next_state, a') - Q(state, action), "
            "the visited pair's accumulating trace is incremented, "
            "Q <- Q + learning_rate * delta * E, then E <- gamma*lambda*E if "
            "the behaviour next action is greedy in the next state and E <- 0 "
            "otherwise (or after a terminal next state). lambda=0 reproduces "
            "q_learning_rpe and gamma=0 ignores traces and bootstrapping."
        ),
        "reference": (
            "Sutton & Barto (2018) Reinforcement Learning: An Introduction, "
            "2nd ed., MIT Press, Section 7.6 and the boxed Tabular Q(lambda) "
            "algorithm (eq. 7.11-7.14, p. 175); Watkins (1989) Learning from "
            "Delayed Rewards; Schultz, Dayan & Montague (1997); "
            "Fremaux & Gerstner (2016) three-factor reward-modulated STDP."
        ),
        "rule": (
            "delta_k = reward_k + gamma*max_a' Q(next_state_k, a') - "
            "Q(state_k, action_k); E(state,a) <- E(state,a) + 1; "
            "Q <- Q + learning_rate*delta_k*E; if next_state_k is terminal or "
            "next_action_k is not greedy in next_state_k: E <- 0 else "
            "E <- gamma*lambda*E; dopamine_deltas[step_k] += delta_k."
        ),
        "config": CONFIG,
        "reward_defaults": REWARD_DEFAULTS,
        "triplet": TRIPLET,
        "hand_derivation": {
            "gamma": 0.9,
            "lamda": 0.9,
            "learning_rate": 0.5,
            "result": _q_summary(hand),
        },
        "lambda_zero_vs_q_learning": {
            "watkins": _q_summary(lam0),
            "q_learning": _q_summary(ql_same),
        },
        "gamma_zero": gamma_zero,
        "chain": {
            "episodes": CHAIN_EPISODES,
            "gamma": CHAIN_GAMMA,
            "convergence": convergence,
            "gamma_sweep": gamma_sweep,
        },
        "lambda_sweep": lambda_sweep,
        "trace_cutoff": trace_cutoff,
        "cutoff_episode": _q_summary(cutoff_episode),
        "bootstrap_contrast": {
            "watkins": _q_summary(nongreedy_res),
            "sarsa": _q_summary(sarsa_res),
        },
        "single_reward_sweep": single_sweep,
        "multi_event_lr_sweep": lr_sweep,
        "single_event_vs_explicit_times": delta_vs_times,
        "negative_delta_mirror": negative_mirror,
        "zero_delta_gate": zero_gate,
        "dense_csr": dense_csr,
        "wrapper_matches_core": wrapper_matches_core,
        "triplet_watkins": triplet_wql,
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
    print("lambda zero vs q_learning:", lambda_zero_ok)
    for lamda_key, entry in convergence.items():
        print(
            "convergence lamda=%s:" % lamda_key,
            [round(row[0], 6) for row in entry["final_q_table"]],
        )
    print("gamma sweep q0:", {
        key: round(entry["q0"], 6) for key, entry in gamma_sweep.items()
    })
    print("trace cutoff:", {
        "greedy_eligibility": greedy_res["eligibility_table"],
        "nongreedy_eligibility": nongreedy_res["eligibility_table"],
        "targets": greedy_res["td_targets"],
    })
    print("single sweep spike counts:", single_spike_counts)
    print("lr sweep deltas:", {
        key: entry["q"]["deltas"] for key, entry in lr_sweep.items()
    })
    print("negative mirror:", negative_mirror)
    print("zero gate:", zero_gate)
    print("dense/csr:", dense_csr)
    print("triplet watkins:", triplet_wql)
    for key, value in checks.items():
        print(f"  [{'PASS' if value else 'FAIL'}] {key}")
    failed = [key for key, value in checks.items() if not value]
    print(f"checks: {len(checks) - len(failed)}/{len(checks)} true")
    print("saved:", OUT)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
