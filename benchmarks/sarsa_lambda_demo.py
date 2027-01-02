"""Reward-modulated STDP driven by a tabular SARSA(lambda) critic.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 12.7 "Sarsa(lambda)", backward view with accumulating
state-action eligibility traces:

    delta = R + gamma * Q(S', A') - Q(S, A)
    E(S, A) <- E(S, A) + 1
    Q <- Q + alpha * delta * E
    E <- gamma * lambda * E        (all traces reset at a terminal state)

The critic is on-policy: the bootstrap uses the action actually taken next,
``next_actions[i]``, rather than the greedy maximum used by Watkins's
Q(lambda). ``lamda = 0`` reproduces one-step SARSA, ``gamma = 0`` ignores
traces and bootstrapping, and terminal events reset all traces.

Runs a dense current-based LIF network (80 excitatory, 20 inhibitory neurons)
with three-factor STDP gated by step-wise signed dopamine increments produced
by :func:`spiking_lab.reward.sarsa_lambda_rpe`. Demonstrates:

* hand-derived backward chain with trace decay ``(gamma * lambda)^k``;
* ``lamda = 0`` matching ``sarsa_rpe`` exactly and ``gamma = 0`` ignoring
  traces for every lambda;
* chain convergence to the discounted returns for several lambda values and a
  gamma sweep, including greedy-policy optimality;
* the on-policy bootstrap using the next action actually taken, contrasted
  with the off-policy greedy maximum of Watkins's Q(lambda);
* trace accumulation on revisits and its gamma*lambda decay sweep;
* delta signals driving spike-timing plasticity (single-event sweep,
  multi-event learning-rate sweep), matching explicit release times,
  positive/negative mirror and zero-delta gating;
* dense/CSR equivalence on one shared base matrix (pair and triplet),
  wrapper-vs-core agreement, CSR structure preservation, sparse-wrapper
  acceptance, conductance-STDP acceptance and continuation with the returned
  ``q_table``.

Writes: benchmarks/results/sarsa_lambda_demo.json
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
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_stdp,
    simulate_lif_network_stdp_sparse,
)
from spiking_lab.network import _sample_network_weights  # noqa: E402
from spiking_lab.reward import (  # noqa: E402
    sarsa_lambda_rpe,
    sarsa_rpe,
    watkins_q_lambda_rpe,
)

OUT = ROOT / "benchmarks" / "results" / "sarsa_lambda_demo.json"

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
        "q_table": [[float(v) for v in row] for row in result["q_table"]],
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
        result = sarsa_lambda_rpe(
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
                "q_table": [[float(v) for v in row] for row in table],
                "deltas": [float(v) for v in result["deltas"]],
            }
    q0 = float(table[0][0]) if isinstance(table, list) else float(table)
    return {
        "episodes": episodes,
        "gamma": float(gamma),
        "lamda": float(lamda),
        "learning_rate": float(learning_rate),
        "checkpoints": checkpoints,
        "final_q_table": [[float(v) for v in row] for row in table],
        "q0": q0,
        "deltas": [float(v) for v in result["deltas"]],
    }


def main():
    duration = CONFIG["duration"]
    dt = CONFIG["dt"]

    # A. Hand-derived backward chain: traces decay by gamma*lambda = 0.81
    #    and accumulate toward the terminal reward.
    hand = sarsa_lambda_rpe(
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
            hand["eligibility_table"], np.zeros((4, 2)), rtol=0, atol=1e-12
        )
    )

    # B. lamda = 0 reproduces one-step SARSA exactly.
    q_events = dict(
        event_times=[50.0, 100.0, 150.0, 200.0],
        states=[0, 1, 0, 1],
        actions=[0, 1, 1, 0],
        rewards=[1.0, 0.0, 0.5, -0.5],
        next_states=[1, 1, 0, None],
        next_actions=[0, 0, 1, None],
    )
    lam0 = sarsa_lambda_rpe(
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
    sarsa_same = sarsa_rpe(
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
        learning_rate=0.25,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    lambda_zero_ok = bool(
        np.allclose(lam0["deltas"], sarsa_same["deltas"], rtol=0, atol=1e-12)
        and np.allclose(
            lam0["td_targets"], sarsa_same["td_targets"], rtol=0, atol=1e-12
        )
        and np.allclose(
            lam0["q_values_before"],
            sarsa_same["q_values_before"],
            rtol=0,
            atol=1e-12,
        )
        and np.allclose(
            lam0["q_values_after"],
            sarsa_same["q_values_after"],
            rtol=0,
            atol=1e-12,
        )
        and np.allclose(
            lam0["q_table"], sarsa_same["q_table"], rtol=0, atol=1e-12
        )
        and np.allclose(
            lam0["dopamine_deltas"],
            sarsa_same["dopamine_deltas"],
            rtol=0,
            atol=1e-12,
        )
        and np.allclose(
            lam0["eligibility_table"], np.zeros((2, 2)), rtol=0, atol=1e-12
        )
    )

    # C. gamma = 0 ignores traces and bootstrapping for every lambda.
    gamma_zero = {}
    gamma_zero_ok = True
    for lamda in (0.0, 0.5, 0.9, 1.0):
        res = sarsa_lambda_rpe(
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
        sarsa = sarsa_rpe(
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
            learning_rate=0.5,
        )
        same = bool(
            np.allclose(res["deltas"], sarsa["deltas"], rtol=0, atol=1e-12)
            and np.allclose(
                res["td_targets"], sarsa["td_targets"], rtol=0, atol=1e-12
            )
            and np.allclose(
                res["q_table"], sarsa["q_table"], rtol=0, atol=1e-12
            )
        )
        gamma_zero_ok = gamma_zero_ok and same
        gamma_zero[f"{lamda}"] = {
            "deltas": [float(v) for v in res["deltas"]],
            "q_table": [[float(v) for v in row] for row in res["q_table"]],
            "matches_sarsa": same,
            "eligibility_table": [
                [float(v) for v in row] for row in res["eligibility_table"]
            ],
        }

    # D. Chain convergence to the discounted returns for several lambda.
    convergence = {}
    convergence_ok = True
    for lamda in (0.0, 0.5, 0.9, 1.0):
        entry = _run_chain_episodes(CHAIN_EPISODES, CHAIN_GAMMA, lamda=lamda)
        final_q = [row[0] for row in entry["final_q_table"]]
        ok = bool(
            np.allclose(final_q, TRUE_CHAIN, rtol=0, atol=1e-6)
            and all(
                int(np.argmax(row)) == 0 for row in entry["final_q_table"]
            )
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
        ok = bool(np.isclose(entry["q0"], expected_q0, rtol=0, atol=1e-6))
        gamma_sweep_ok = gamma_sweep_ok and ok
        entry["expected_q0"] = expected_q0
        entry["ok"] = ok
        gamma_sweep[f"{gamma}"] = entry

    # F. Trace decay in the single-event case: eligibility = gamma*lambda.
    lambda_sweep = {}
    lambda_sweep_ok = True
    for lamda in (0.0, 0.5, 0.9, 1.0):
        res = sarsa_lambda_rpe(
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

    # G. On-policy bootstrap: the next action actually taken decides the
    #    target. Watkins's Q(lambda) uses the greedy maximum instead.
    on_greedy = sarsa_lambda_rpe(
        [50.0], [0], [0], [0.0], [1], [0],
        2, 2, duration, dt,
        gamma=0.9, lamda=0.9, learning_rate=0.1,
        q_initial=[[0.0, 0.0], [0.4, 0.0]],
    )
    on_low = sarsa_lambda_rpe(
        [50.0], [0], [0], [0.0], [1], [1],
        2, 2, duration, dt,
        gamma=0.9, lamda=0.9, learning_rate=0.1,
        q_initial=[[0.0, 0.0], [0.4, 0.0]],
    )
    watkins_greedy = watkins_q_lambda_rpe(
        [50.0], [0], [0], [0.0], [1], [0],
        2, 2, duration, dt,
        gamma=0.9, lamda=0.9, learning_rate=0.1,
        q_initial=[[0.0, 0.0], [0.4, 0.0]],
    )
    watkins_low = watkins_q_lambda_rpe(
        [50.0], [0], [0], [0.0], [1], [1],
        2, 2, duration, dt,
        gamma=0.9, lamda=0.9, learning_rate=0.1,
        q_initial=[[0.0, 0.0], [0.4, 0.0]],
    )
    on_policy_contrast = {
        "sarsa_lambda_greedy_next": _q_summary(on_greedy),
        "sarsa_lambda_low_next": _q_summary(on_low),
        "watkins_greedy_next": _q_summary(watkins_greedy),
        "watkins_low_next": _q_summary(watkins_low),
    }
    on_policy_ok = bool(
        np.isclose(on_greedy["td_targets"][0], 0.36, rtol=0, atol=1e-12)
        and np.isclose(on_greedy["deltas"][0], 0.36, rtol=0, atol=1e-12)
        and np.isclose(on_low["td_targets"][0], 0.0, rtol=0, atol=1e-12)
        and np.isclose(on_low["deltas"][0], 0.0, rtol=0, atol=1e-12)
        and np.isclose(
            on_greedy["eligibility_table"][0][0], 0.81, rtol=0, atol=1e-12
        )
        and np.isclose(
            on_low["eligibility_table"][0][0], 0.81, rtol=0, atol=1e-12
        )
    )
    watkins_contrast_ok = bool(
        np.isclose(watkins_greedy["td_targets"][0], 0.36, rtol=0, atol=1e-12)
        and np.isclose(watkins_low["td_targets"][0], 0.36, rtol=0, atol=1e-12)
    )

    # H. Trace accumulation on revisits.
    revisit = sarsa_lambda_rpe(
        [50.0, 100.0], [0, 0], [0, 0], [0.0, 1.0], [1, None], [0, None],
        n_states=2, n_actions=1, duration=200.0, dt=0.1,
        gamma=0.9, lamda=0.9, learning_rate=0.1,
    )
    revisit_ok = bool(
        np.allclose(revisit["deltas"], [0.0, 1.0], rtol=0, atol=1e-12)
        and np.isclose(revisit["q_table"][0][0], 0.181, rtol=0, atol=1e-12)
        and np.allclose(
            revisit["eligibility_table"], np.zeros((2, 1)), rtol=0, atol=1e-12
        )
    )
    three_visits = sarsa_lambda_rpe(
        [50.0, 100.0], [0, 0], [0, 0], [0.0, 0.5], [1, None], [0, None],
        n_states=2, n_actions=1, duration=200.0, dt=0.1,
        gamma=1.0, lamda=1.0, learning_rate=0.1,
    )
    three_visits_ok = bool(
        np.allclose(three_visits["deltas"], [0.0, 0.5], rtol=0, atol=1e-12)
        and np.isclose(three_visits["q_table"][0][0], 0.1, rtol=0, atol=1e-12)
    )

    # I. Single-event reward sweep driving the spike-timing plasticity.
    single_sweep = {}
    single_reward_deltas = {}
    for reward in (0.0, 0.005, 0.01, 0.02, 0.04):
        signal = sarsa_lambda_rpe(
            [50.0], [0], [0], [reward], [None], [None],
            2, 2, duration, dt, gamma=0.9, lamda=0.9, learning_rate=0.1,
        )
        result = _run(signal)
        single_reward_deltas[f"{reward}"] = float(signal["deltas"][0])
        single_sweep[f"{reward}"] = {
            "signal": _q_summary(signal),
            "metrics": _metrics(result),
        }
    single_sweep_ok = bool(
        all(
            np.isclose(
                single_reward_deltas[str(reward)], reward, rtol=0, atol=1e-12
            )
            for reward in (0.0, 0.005, 0.01, 0.02, 0.04)
        )
        and single_sweep["0.0"]["metrics"]["weight_updates"] == 0
        and single_sweep["0.02"]["metrics"]["weight_updates"] > 0
    )
    single_zero_ok = bool(
        single_sweep["0.0"]["metrics"]["weight_updates"] == 0
        and single_sweep["0.0"]["metrics"]["ee_max_abs_delta"] == 0.0
    )
    single_feedback_ok = bool(
        single_sweep["0.0"]["metrics"]["spikes"]
        != single_sweep["0.02"]["metrics"]["spikes"]
        or single_sweep["0.0"]["metrics"]["ee_max_abs_delta"]
        != single_sweep["0.02"]["metrics"]["ee_max_abs_delta"]
    )

    # J. Multi-event learning-rate sweep: the second event's target reads the
    #    Q value updated by the first event, so delta_2 = -lr * 0.02.
    lr_sweep = {}
    lr_ok = True
    for lr in (0.0, 0.25, 0.5, 1.0):
        signal = sarsa_lambda_rpe(
            [50.0, 100.0], [0, 0], [0, 0], [0.02, 0.0], [None, None],
            [None, None], 2, 2, duration, dt, gamma=0.9, lamda=0.9,
            learning_rate=lr,
        )
        expected = [0.02, -lr * 0.02]
        ok = bool(
            np.allclose(signal["deltas"], expected, rtol=0, atol=1e-12)
        )
        lr_ok = lr_ok and ok
        result = _run(signal)
        lr_sweep[f"{lr}"] = {
            "q": _q_summary(signal),
            "expected_deltas": expected,
            "deltas_match": ok,
            "metrics": _metrics(result),
        }
    lr_zero_ok = bool(lr_sweep["0.0"]["q"]["deltas"] == [0.02, 0.0])
    lr_quarter_ok = bool(lr_sweep["0.25"]["q"]["deltas"] == [0.02, -0.005])
    lr_half_ok = bool(lr_sweep["0.5"]["q"]["deltas"] == [0.02, -0.01])
    lr_one_ok = bool(lr_sweep["1.0"]["q"]["deltas"] == [0.02, -0.02])
    lr_feedback_ok = bool(
        lr_sweep["0.0"]["metrics"]["spikes"]
        != lr_sweep["0.5"]["metrics"]["spikes"]
        or lr_sweep["0.0"]["metrics"]["weight_updates"]
        != lr_sweep["0.5"]["metrics"]["weight_updates"]
    )

    # K. Single positive delta matches explicit release times.
    delta_signal = sarsa_lambda_rpe(
        [50.0], [0], [0], [0.02], [None], [None],
        2, 2, duration, dt, gamma=0.9, lamda=0.9, learning_rate=0.1,
    )
    delta_result = _run(delta_signal)
    explicit_result = simulate_lif_network_stdp(
        **CONFIG, dopamine_times=[50.0], dopamine_amount=0.02
    )
    delta_vs_times = {
        "delta": _metrics(delta_result),
        "explicit": _metrics(explicit_result),
        "weights_allclose": bool(
            np.allclose(
                _to_dense(delta_result["weights"]),
                _to_dense(explicit_result["weights"]),
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "dopamine_signal_step500": float(delta_signal["dopamine_deltas"][500]),
    }
    delta_vs_times_ok = bool(
        delta_result["weight_updates"] == explicit_result["weight_updates"]
        and delta_vs_times["weights_allclose"]
    )

    # L. Positive/negative mirror at the last step (no later feedback).
    positive_signal = sarsa_lambda_rpe(
        [299.9], [0], [0], [0.002], [None], [None],
        2, 2, duration, dt, gamma=CHAIN_GAMMA, lamda=CHAIN_LAMDA,
        learning_rate=0.1,
    )
    negative_signal = sarsa_lambda_rpe(
        [299.9], [0], [0], [-0.002], [None], [None],
        2, 2, duration, dt, gamma=CHAIN_GAMMA, lamda=CHAIN_LAMDA,
        learning_rate=0.1,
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
        "ltd_negative_entries": int(np.count_nonzero(negative_delta < 0.0)),
    }
    negative_mirror_ok = bool(
        negative_mirror["sum_allclose_zero"]
        and positive_run["weight_updates"] == negative_run["weight_updates"]
        and positive_run["weight_updates"] > 0
        and negative_mirror["ltd_negative_entries"] > 0
    )

    # M. Zero deltas gate all plasticity; plain STDP without dopamine also
    #    performs no updates.
    zero_signal = sarsa_lambda_rpe(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None], [None, None],
        2, 2, duration, dt, gamma=0.9, lamda=0.9, learning_rate=0.5,
    )
    zero_result = _run(zero_signal)
    plain_result = simulate_lif_network_stdp(**CONFIG)
    zero_gate = {
        "nonzero_deltas": int(np.count_nonzero(zero_signal["dopamine_deltas"])),
        "weight_updates": int(zero_result["weight_updates"]),
        "weights_equal_initial": bool(
            np.allclose(
                _to_dense(zero_result["weights"]),
                _to_dense(zero_result["initial_weights"]),
            )
        ),
        "spikes": int(np.sum(zero_result["counts"])),
        "plain_st_stdp_weight_updates": int(plain_result["weight_updates"]),
        "plain_max_abs_delta": float(
            np.max(np.abs(_to_dense(plain_result["weight_delta"])))
        ),
    }
    zero_gate_ok = bool(
        zero_gate["nonzero_deltas"] == 0
        and zero_gate["weight_updates"] == 0
        and zero_gate["weights_equal_initial"]
        and zero_gate["spikes"] > 0
    )

    # N. Dense vs CSR equivalence on one shared base matrix (pair and
    #    triplet) with an identical dopamine delta signal.
    base = _base()
    signal = sarsa_lambda_rpe(
        [30.0, 70.0], [0, 0], [0, 1], [0.02, 0.0], [None, None], [None, None],
        2, 2, duration, dt, gamma=0.9, lamda=0.9, learning_rate=0.1,
    )
    dense = _simulate_stdp_dynamics(
        base.copy(),
        **_core_common(dopamine_deltas=signal["dopamine_deltas"]),
    )
    csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()),
        **_core_common(dopamine_deltas=signal["dopamine_deltas"]),
    )
    dense_csr = {
        "weight_updates_dense": int(dense["weight_updates"]),
        "weight_updates_csr": int(csr["weight_updates"]),
        "weights_allclose": bool(
            np.allclose(
                _to_dense(dense["weights"]),
                _to_dense(csr["weights"]),
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "weight_delta_allclose": bool(
            np.allclose(
                _to_dense(dense["weight_delta"]),
                _to_dense(csr["weight_delta"]),
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "spike_neurons_equal": bool(
            np.array_equal(dense["spike_neurons"], csr["spike_neurons"])
        ),
    }
    dense_csr_ok = bool(
        dense["weight_updates"] > 0
        and dense["weight_updates"] == csr["weight_updates"]
        and dense_csr["weights_allclose"]
        and dense_csr["weight_delta_allclose"]
        and dense_csr["spike_neurons_equal"]
    )

    # O. Wrapper (which samples the same base matrix for seed=3) matches the
    #    core simulation.
    wrapper = simulate_lif_network_stdp(
        n_exc=N_EXC,
        n_inh=N_INH,
        p_connect=CONFIG["p_connect"],
        duration=duration,
        dt=dt,
        seed=3,
        dopamine_deltas=signal["dopamine_deltas"],
    )
    wrapper_core = _simulate_stdp_dynamics(
        _sample_network_weights(
            N_EXC, N_INH, CONFIG["p_connect"], 0.1, 0.5, 3,
            sparse_weights=False,
        ).copy(),
        **_core_common(dopamine_deltas=signal["dopamine_deltas"]),
    )
    wrapper_metrics = _metrics(wrapper)
    wrapper_matches_core = {
        "weights_allclose": bool(
            np.allclose(
                _to_dense(wrapper["weights"]),
                _to_dense(wrapper_core["weights"]),
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "weight_updates": int(wrapper["weight_updates"]),
        "spike_neurons_equal": bool(
            np.array_equal(
                wrapper["spike_neurons"], wrapper_core["spike_neurons"]
            )
        ),
    }
    wrapper_matches_ok = bool(
        wrapper_matches_core["weights_allclose"]
        and wrapper_matches_core["weight_updates"] > 0
    )

    # P. Triplet STDP dense vs CSR equivalence with the same delta signal.
    dense_triplet = _simulate_stdp_dynamics(
        base.copy(),
        **_core_common(
            **TRIPLET, dopamine_deltas=signal["dopamine_deltas"]
        ),
    )
    csr_triplet = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()),
        **_core_common(
            **TRIPLET, dopamine_deltas=signal["dopamine_deltas"]
        ),
    )
    triplet_result = {
        "config": TRIPLET,
        "weight_updates_dense": int(dense_triplet["weight_updates"]),
        "weight_updates_csr": int(csr_triplet["weight_updates"]),
        "weights_allclose": bool(
            np.allclose(
                _to_dense(dense_triplet["weights"]),
                _to_dense(csr_triplet["weights"]),
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "spike_neurons_equal": bool(
            np.array_equal(
                dense_triplet["spike_neurons"], csr_triplet["spike_neurons"]
            )
        ),
        "spikes": int(np.sum(dense_triplet["counts"])),
    }
    triplet_ok = bool(
        triplet_result["weight_updates_dense"] > 0
        and triplet_result["weights_allclose"]
        and triplet_result["weight_updates_dense"]
        == triplet_result["weight_updates_csr"]
    )

    # Q. CSR structure preservation.
    csr_structure = {
        "is_csr": bool(sparse.isspmatrix_csr(csr["weights"])),
        "nnz_preserved": bool(
            csr["weights"].nnz == csr["initial_weights"].nnz
        ),
        "indptr_preserved": bool(
            np.array_equal(
                csr["weights"].indptr, csr["initial_weights"].indptr
            )
        ),
        "indices_preserved": bool(
            np.array_equal(
                csr["weights"].indices, csr["initial_weights"].indices
            )
        ),
    }
    csr_structure_ok = bool(all(csr_structure.values()))

    # R. Sparse wrapper accepts explicit delta signals.
    sparse_wrapper_result = simulate_lif_network_stdp_sparse(
        n_exc=N_EXC,
        n_inh=N_INH,
        p_connect=CONFIG["p_connect"],
        duration=duration,
        dt=dt,
        seed=0,
        dopamine_deltas=delta_signal["dopamine_deltas"],
    )
    sparse_wrapper_summary = {
        "is_csr": bool(sparse.isspmatrix_csr(sparse_wrapper_result["weights"])),
        "weight_updates": int(sparse_wrapper_result["weight_updates"]),
        "spikes": int(np.sum(sparse_wrapper_result["counts"])),
        "all_finite": bool(
            np.all(np.isfinite(_to_dense(sparse_wrapper_result["weights"])))
        ),
    }
    sparse_wrapper_ok = bool(
        sparse_wrapper_summary["is_csr"]
        and sparse_wrapper_summary["weight_updates"] > 0
        and sparse_wrapper_summary["all_finite"]
    )

    # S. Conductance-based STDP accepts the delta signal and gates on zero.
    conductance_result = simulate_lif_network_conductance_stdp(
        n_exc=N_EXC,
        n_inh=N_INH,
        p_connect=CONFIG["p_connect"],
        duration=duration,
        dt=dt,
        seed=0,
        dopamine_deltas=delta_signal["dopamine_deltas"],
    )
    conductance_gated = simulate_lif_network_conductance_stdp(
        n_exc=N_EXC,
        n_inh=N_INH,
        p_connect=CONFIG["p_connect"],
        duration=duration,
        dt=dt,
        seed=0,
        dopamine_deltas=np.zeros_like(delta_signal["dopamine_deltas"]),
    )
    conductance = {
        "positive_weight_updates": int(conductance_result["weight_updates"]),
        "positive_spikes": int(np.sum(conductance_result["counts"])),
        "positive_all_finite": bool(
            np.all(np.isfinite(_to_dense(conductance_result["weights"])))
        ),
        "zero_weight_updates": int(conductance_gated["weight_updates"]),
    }
    conductance_ok = bool(
        conductance["positive_weight_updates"] > 0
        and conductance["positive_all_finite"]
        and conductance["zero_weight_updates"] == 0
    )

    # T. Continuation with the returned q_table reproduces one longer call
    #    exactly when the first episode ends terminal.
    episode_a = dict(
        event_times=[10.0, 20.0], states=[0, 1], actions=[0, 0],
        rewards=[1.0, 0.0], next_states=[1, None], next_actions=[0, None],
    )
    episode_b = dict(
        event_times=[90.0, 100.0], states=[0, 1], actions=[0, 0],
        rewards=[0.0, 1.0], next_states=[1, None], next_actions=[0, None],
    )
    combined_payload = {
        key: episode_a[key] + episode_b[key]
        for key in (
            "event_times", "states", "actions", "rewards",
            "next_states", "next_actions",
        )
    }
    combined_events = dict(
        combined_payload, n_states=2, n_actions=1, duration=200.0, dt=0.1,
        gamma=0.9, lamda=0.9, learning_rate=0.5,
    )
    combined = sarsa_lambda_rpe(**combined_events)
    first = sarsa_lambda_rpe(
        **episode_a, n_states=2, n_actions=1, duration=200.0, dt=0.1,
        gamma=0.9, lamda=0.9, learning_rate=0.5,
    )
    second = sarsa_lambda_rpe(
        **episode_b, n_states=2, n_actions=1, duration=200.0, dt=0.1,
        gamma=0.9, lamda=0.9, learning_rate=0.5,
        q_initial=first["q_table"],
    )
    continuation_ok = bool(
        np.allclose(
            combined["q_table"], second["q_table"], rtol=0, atol=1e-12
        )
        and np.allclose(
            combined["deltas"], first["deltas"] + second["deltas"],
            rtol=0, atol=1e-12,
        )
        and np.allclose(
            combined["dopamine_deltas"],
            first["dopamine_deltas"] + second["dopamine_deltas"],
            rtol=0, atol=1e-12,
        )
    )
    continuation = {
        "combined_q_table": [[float(v) for v in row] for row in combined["q_table"]],
        "continued_q_table": [[float(v) for v in row] for row in second["q_table"]],
        "combined_deltas": [float(v) for v in combined["deltas"]],
        "first_deltas": [float(v) for v in first["deltas"]],
        "second_deltas": [float(v) for v in second["deltas"]],
        "ok": continuation_ok,
    }

    # U. All metrics finite.
    all_finite_ok = bool(
        all(entry["metrics"]["all_finite"] for entry in single_sweep.values())
        and all(entry["metrics"]["all_finite"] for entry in lr_sweep.values())
        and wrapper_metrics["all_finite"]
        and wrapper_matches_core["weight_updates"] > 0
    )

    checks = {
        "sarsa_lambda_hand_derivation": hand_ok,
        "sarsa_lambda_lamda_zero_matches_sarsa": lambda_zero_ok,
        "sarsa_lambda_gamma_zero_matches_sarsa": gamma_zero_ok,
        "sarsa_lambda_chain_converges_for_lambda_sweep": convergence_ok,
        "sarsa_lambda_gamma_sweep": gamma_sweep_ok,
        "sarsa_lambda_trace_decay_equals_gamma_lamda": lambda_sweep_ok,
        "sarsa_lambda_on_policy_target_uses_next_action": on_policy_ok,
        "sarsa_lambda_on_policy_differs_from_watkins_max": watkins_contrast_ok,
        "sarsa_lambda_trace_accumulates_on_revisit": revisit_ok,
        "sarsa_lambda_three_visits_accumulate": three_visits_ok,
        "sarsa_lambda_single_sweep_reward_feedback_changes_spiking": single_feedback_ok,
        "sarsa_lambda_single_sweep_zero_reward_blocks_plasticity": single_zero_ok,
        "sarsa_lambda_single_sweep_deltas_match_rewards": single_sweep_ok,
        "sarsa_lambda_single_event_matches_explicit_release_times": delta_vs_times_ok,
        "sarsa_lambda_negative_delta_mirrors_positive": negative_mirror_ok,
        "sarsa_lambda_zero_delta_gates_all_plasticity": zero_gate_ok,
        "sarsa_lambda_multi_event_lr_zero_uses_raw_rewards": lr_zero_ok,
        "sarsa_lambda_multi_event_lr_quarter_tracks_expected": lr_quarter_ok,
        "sarsa_lambda_multi_event_lr_half_tracks_expected": lr_half_ok,
        "sarsa_lambda_multi_event_lr_one_tracks_rewards": lr_one_ok,
        "sarsa_lambda_multi_event_reward_feedback_changes_spiking": lr_feedback_ok,
        "sarsa_lambda_dense_csr_core_equivalent": dense_csr_ok,
        "sarsa_lambda_wrapper_matches_core": wrapper_matches_ok,
        "sarsa_lambda_triplet_dense_csr_equivalent": triplet_ok,
        "sarsa_lambda_csr_structure_preserved": csr_structure_ok,
        "sarsa_lambda_sparse_wrapper_accepts_deltas": sparse_wrapper_ok,
        "sarsa_lambda_conductance_stdp_accepts_deltas": conductance_ok,
        "sarsa_lambda_continuation_matches_single_call": continuation_ok,
        "sarsa_lambda_all_metrics_finite": all_finite_ok,
    }

    payload = {
        "description": (
            "Reward-modulated (three-factor) STDP driven by a tabular "
            "on-policy SARSA(lambda) critic with accumulating state-action "
            "eligibility traces (Sutton & Barto 2018, 2nd ed., Section 12.7). "
            "Events carry a state, an action, a reward, an optional next state "
            "and the next behaviour action. delta = reward + gamma * "
            "Q(next_state, next_action) - Q(state, action) (no bootstrap at a "
            "terminal next state); E(state, action) <- E + 1; Q <- Q + "
            "learning_rate * delta * E; then E <- gamma*lambda*E, or E <- 0 "
            "after a terminal next state. lambda=0 reproduces sarsa_rpe and "
            "gamma=0 ignores traces and bootstrapping."
        ),
        "reference": (
            "Sutton & Barto (2018) Reinforcement Learning: An Introduction, "
            "2nd ed., MIT Press, Section 12.7 'Sarsa(lambda)' (Sarsa(lambda) "
            "with accumulating eligibility traces); Sutton & Barto (2018) "
            "Section 6.4 (SARSA); Schultz, Dayan & Montague (1997); "
            "Fremaux & Gerstner (2016) three-factor reward-modulated STDP."
        ),
        "rule": (
            "delta_k = reward_k + gamma*Q(next_state_k, next_action_k) - "
            "Q(state_k, action_k), with terminal next_state_k contributing no "
            "bootstrap; E(state,a) <- E(state,a) + 1; Q <- Q + "
            "learning_rate*delta_k*E; if next_state_k is terminal: E <- 0 "
            "else E <- gamma*lambda*E; dopamine_deltas[step_k] += delta_k."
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
        "lambda_zero_vs_sarsa": {
            "sarsa_lambda": _q_summary(lam0),
            "sarsa": _q_summary(sarsa_same),
        },
        "gamma_zero": gamma_zero,
        "chain": {
            "episodes": CHAIN_EPISODES,
            "gamma": CHAIN_GAMMA,
            "convergence": convergence,
            "gamma_sweep": gamma_sweep,
        },
        "lambda_sweep": lambda_sweep,
        "on_policy_contrast": on_policy_contrast,
        "revisit": _q_summary(revisit),
        "three_visits": _q_summary(three_visits),
        "single_reward_sweep": single_sweep,
        "multi_event_lr_sweep": lr_sweep,
        "single_event_vs_explicit_times": delta_vs_times,
        "negative_delta_mirror": negative_mirror,
        "zero_delta_gate": zero_gate,
        "dense_csr": dense_csr,
        "wrapper_matches_core": wrapper_matches_core,
        "triplet_sarsa_lambda": triplet_result,
        "csr_structure": csr_structure,
        "sparse_wrapper_deltas": sparse_wrapper_summary,
        "conductance_stdp": conductance,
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
    print("lambda zero vs sarsa:", lambda_zero_ok)
    for lamda_key, entry in convergence.items():
        print(
            "convergence lamda=%s:"
            % lamda_key,
            [round(row[0], 6) for row in entry["final_q_table"]],
        )
    print("gamma sweep q0:", {
        key: round(entry["q0"], 6) for key, entry in gamma_sweep.items()
    })
    print("on-policy contrast:", {
        "sarsa_greedy_target": on_greedy["td_targets"],
        "sarsa_low_target": on_low["td_targets"],
        "watkins_greedy_target": watkins_greedy["td_targets"],
        "watkins_low_target": watkins_low["td_targets"],
    })
    print("revisit q_table:", revisit["q_table"])
    print("single sweep spike counts:", {
        key: entry["metrics"]["spikes"] for key, entry in single_sweep.items()
    })
    print("lr sweep deltas:", {
        key: entry["q"]["deltas"] for key, entry in lr_sweep.items()
    })
    print("negative mirror:", negative_mirror)
    print("zero gate:", zero_gate)
    print("dense/csr:", dense_csr)
    print("triplet sarsa lambda:", triplet_result)
    for key, value in checks.items():
        print(f"  [{'PASS' if value else 'FAIL'}] {key}")
    failed = [key for key, value in checks.items() if not value]
    print(f"checks: {len(checks) - len(failed)}/{len(checks)} true")
    print("saved:", OUT)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
