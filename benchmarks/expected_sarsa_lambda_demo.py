"""Reward-modulated STDP driven by a tabular Expected SARSA(lambda) critic.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 12.7 "Sarsa(lambda)" backward view with accumulating
state-action eligibility traces combined with the expectation-based target of
Section 6.6 "Expected Sarsa":

    delta = R + gamma * sum_a' pi(a'|S') * Q(S', a') - Q(S, A)
    E(S, A) <- E(S, A) + 1
    Q <- Q + alpha * delta * E
    E <- gamma * lambda * E        (all traces reset at a terminal state)

A one-hot policy on the next taken action reproduces SARSA(lambda); a greedy
policy with lambda = 0 reproduces Q-learning; the default uniform policy is
the unweighted mean of the next-state action values.

Runs a dense current-based LIF network (80 excitatory, 20 inhibitory neurons)
with three-factor STDP gated by step-wise signed dopamine increments produced
by :func:`spiking_lab.reward.expected_sarsa_lambda_rpe`.

Writes: benchmarks/results/expected_sarsa_lambda_demo.json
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
    expected_sarsa_lambda_rpe,
    expected_sarsa_rpe,
    q_learning_rpe,
    sarsa_lambda_rpe,
)

OUT = ROOT / "benchmarks" / "results" / "expected_sarsa_lambda_demo.json"

N_EXC = 80
N_INH = 20
CONFIG = dict(
    n_exc=N_EXC,
    n_inh=N_INH,
    p_connect=0.1,
    i_bg=1.2,
    duration=150.0,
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
ONE_HOT0 = [[1.0, 0.0]] * 4


def _to_dense(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def _metrics(result):
    initial = _to_dense(result["initial_weights"])
    final = _to_dense(result["weights"])
    delta = _to_dense(result["weight_delta"])
    ee = initial[:N_EXC, :N_EXC] > 0
    ee_delta = delta[:N_EXC, :N_EXC][ee]
    return {
        "weight_updates": int(result["weight_updates"]),
        "spikes": int(np.sum(result["counts"])),
        "ee_mean_abs_delta": float(np.mean(np.abs(ee_delta))),
        "ee_max_abs_delta": float(np.max(np.abs(ee_delta))),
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
            float(v) for v in result.get("expected_next_values", [])
        ],
        "q_values_before": [float(v) for v in result["q_values_before"]],
        "q_values_after": [float(v) for v in result["q_values_after"]],
        "q_table": [[float(v) for v in row] for row in result["q_table"]],
        "policy_table": [
            [float(v) for v in row] for row in result.get("policy_table", [])
        ],
        "eligibility_table": [
            [float(v) for v in row]
            for row in result.get("eligibility_table", [])
        ],
        "gamma": float(result["gamma"]),
        "lamda": float(result["lamda"]) if "lamda" in result else None,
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
        N_EXC, N_INH, CONFIG["p_connect"], 0.1, 0.5, CONFIG["seed"],
        sparse_weights=False,
    )


def _esl(
    event_times, states, actions, rewards, next_states,
    n_states=2, n_actions=2, duration=CONFIG["duration"], dt=CONFIG["dt"],
    **kwargs,
):
    return expected_sarsa_lambda_rpe(
        event_times, states, actions, rewards, next_states,
        n_states, n_actions, duration, dt, **kwargs,
    )


def test_set_events():
    return dict(
        event_times=[10.0, 20.0, 30.0, 40.0],
        states=[0, 1, 0, 1],
        actions=[0, 1, 1, 0],
        rewards=[1.0, 0.0, 0.5, -0.5],
        next_states=[1, 1, 0, None],
    )


def _run_chain_episodes(episodes, gamma, learning_rate=CHAIN_LR,
                        lamda=CHAIN_LAMDA, q_initial=0.0):
    times = [30.0, 50.0, 70.0, 90.0]
    states = [0, 1, 2, 3]
    actions = [0, 0, 0, 0]
    rewards = [0.0, 0.0, 0.0, 1.0]
    next_states = [1, 2, 3, None]
    table = q_initial
    result = None
    for _ in range(episodes):
        result = expected_sarsa_lambda_rpe(
            times, states, actions, rewards, next_states,
            4, 2, CONFIG["duration"], CONFIG["dt"],
            gamma=gamma, lamda=lamda, learning_rate=learning_rate,
            q_initial=table, policy=ONE_HOT0,
        )
        table = result["q_table"]
    q0 = float(table[0][0]) if isinstance(table, list) else float(table)
    return {
        "episodes": episodes,
        "gamma": float(gamma),
        "lamda": float(lamda),
        "learning_rate": float(learning_rate),
        "final_q_table": [[float(v) for v in row] for row in table],
        "q0": q0,
        "deltas": [float(v) for v in result["deltas"]],
    }


def main():
    duration = CONFIG["duration"]
    dt = CONFIG["dt"]

    # A. Hand-derived backward chain (one-hot on action 0): same numbers as
    #    SARSA(lambda), traces decay by gamma*lambda = 0.81.
    hand = expected_sarsa_lambda_rpe(
        [50.0, 100.0, 150.0, 200.0], [0, 1, 2, 3], [0, 0, 0, 0],
        [0.0, 0.0, 0.0, 1.0], [1, 2, 3, None], 4, 2, 300.0, 0.1,
        gamma=0.9, lamda=0.9, learning_rate=0.5, policy=ONE_HOT0,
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
            hand["expected_next_values"], [0.0, 0.0, 0.0, 0.0],
            rtol=0, atol=1e-12,
        )
        and np.allclose(
            hand["eligibility_table"], np.zeros((4, 2)), rtol=0, atol=1e-12
        )
    )

    # B. lamda = 0 reproduces one-step expected SARSA exactly.
    events = test_set_events()
    policy = [[0.25, 0.75], [0.6, 0.4]]
    lam0 = _esl(
        **events, gamma=0.9, lamda=0.0, learning_rate=0.25,
        q_initial=[[0.1, 0.2], [0.3, 0.4]], policy=policy,
    )
    expected_same = expected_sarsa_rpe(
        **events, n_states=2, n_actions=2, duration=duration, dt=dt,
        gamma=0.9, learning_rate=0.25,
        q_initial=[[0.1, 0.2], [0.3, 0.4]], policy=policy,
    )
    lambda_zero_ok = bool(
        np.allclose(lam0["deltas"], expected_same["deltas"], atol=1e-12, rtol=0)
        and np.allclose(lam0["td_targets"], expected_same["td_targets"], atol=1e-12, rtol=0)
        and np.allclose(lam0["expected_next_values"], expected_same["expected_next_values"], atol=1e-12, rtol=0)
        and np.allclose(lam0["q_table"], expected_same["q_table"], atol=1e-12, rtol=0)
        and np.allclose(lam0["dopamine_deltas"], expected_same["dopamine_deltas"], atol=1e-12, rtol=0)
    )

    # C. gamma = 0 ignores traces and bootstrapping for every lambda.
    gamma_zero = {}
    gamma_zero_ok = True
    for lamda in (0.0, 0.5, 0.9, 1.0):
        res = _esl(**events, gamma=0.0, lamda=lamda, learning_rate=0.5, policy=policy)
        base = expected_sarsa_rpe(
            **events, n_states=2, n_actions=2, duration=duration, dt=dt,
            gamma=0.0, learning_rate=0.5, policy=policy,
        )
        same = bool(
            np.allclose(res["deltas"], base["deltas"], atol=1e-12, rtol=0)
            and np.allclose(res["q_table"], base["q_table"], atol=1e-12, rtol=0)
        )
        gamma_zero_ok = gamma_zero_ok and same
        gamma_zero[f"{lamda}"] = {
            "deltas": [float(v) for v in res["deltas"]],
            "q_table": [[float(v) for v in row] for row in res["q_table"]],
            "matches_expected_sarsa": same,
        }

    # D. One-hot policy on next taken action reproduces sarsa_lambda_rpe.
    oh_events = dict(
        event_times=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        states=[0, 1, 2, 1, 0, 2],
        actions=[0, 1, 1, 0, 1, 1],
        rewards=[0.0, 0.0, 0.5, 0.0, 0.0, 1.0],
        next_states=[1, 2, 2, 0, 2, None],
        next_actions=[1, 2, 2, 0, 2, None],
    )
    onehot_policy = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    # row 0 must select action 0 in state 0
    onehot_policy[0] = [1.0, 0.0, 0.0]
    # next action for events landing in state 2 is 2, in state 1 is 1, in 0 is 0
    onhot = expected_sarsa_lambda_rpe(
        oh_events["event_times"], oh_events["states"], oh_events["actions"],
        oh_events["rewards"], oh_events["next_states"],
        3, 3, duration, dt, gamma=0.8, lamda=0.7, learning_rate=0.2,
        policy=onehot_policy, q_initial=0.1,
    )
    sarsa_l = sarsa_lambda_rpe(
        oh_events["event_times"], oh_events["states"], oh_events["actions"],
        oh_events["rewards"], oh_events["next_states"], oh_events["next_actions"],
        3, 3, duration, dt, gamma=0.8, lamda=0.7, learning_rate=0.2, q_initial=0.1,
    )
    one_hot_ok = bool(
        np.allclose(onhot["deltas"], sarsa_l["deltas"], atol=1e-12, rtol=0)
        and np.allclose(onhot["td_targets"], sarsa_l["td_targets"], atol=1e-12, rtol=0)
        and np.allclose(onhot["q_table"], sarsa_l["q_table"], atol=1e-12, rtol=0)
        and np.allclose(onhot["eligibility_table"], sarsa_l["eligibility_table"], atol=1e-12, rtol=0)
    )

    # E. Greedy policy with lamda = 0 reproduces q_learning_rpe.
    g_events = dict(
        event_times=[10.0, 20.0, 30.0, 40.0, 50.0],
        states=[0, 1, 2, 0, 2],
        actions=[0, 1, 0, 1, 2],
        rewards=[0.0, 0.0, 0.5, 0.0, 1.0],
        next_states=[1, 2, 1, 2, None],
    )
    greedy = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    greedy_l0 = expected_sarsa_lambda_rpe(
        g_events["event_times"], g_events["states"], g_events["actions"],
        g_events["rewards"], g_events["next_states"],
        3, 3, duration, dt, gamma=0.9, lamda=0.0, learning_rate=0.2,
        policy=greedy, q_initial=0.3,
    )
    ql = q_learning_rpe(
        g_events["event_times"], g_events["states"], g_events["actions"],
        g_events["rewards"], g_events["next_states"],
        3, 3, duration, dt, gamma=0.9, learning_rate=0.2, q_initial=0.3,
    )
    greedy_ok = bool(
        np.allclose(greedy_l0["deltas"], ql["deltas"], atol=1e-12, rtol=0)
        and np.allclose(greedy_l0["q_table"], ql["q_table"], atol=1e-12, rtol=0)
    )

    # F. Uniform default policy: expectation is the mean of next-state values.
    uniform = _esl(
        [10.0], [0], [1], [0.5], [1], n_states=2, n_actions=2,
        q_initial=[[1.0, 2.0], [3.0, 5.0]], gamma=0.9, learning_rate=0.1,
    )
    uniform_ok = bool(
        np.isclose(uniform["expected_next_values"][0], 4.0, atol=1e-12, rtol=0)
        and np.isclose(uniform["td_targets"][0], 0.5 + 0.9 * 4.0, atol=1e-12, rtol=0)
        and np.isclose(uniform["deltas"][0], 0.5 + 3.6 - 2.0, atol=1e-12, rtol=0)
        and np.allclose(uniform["policy_table"], np.full((2, 2), 0.5))
    )

    # G. Chain convergence to discounted returns for several lambda.
    convergence = {}
    convergence_ok = True
    for lamda in (0.0, 0.5, 0.9, 1.0):
        entry = _run_chain_episodes(CHAIN_EPISODES, CHAIN_GAMMA, lamda=lamda)
        final_q = [row[0] for row in entry["final_q_table"]]
        ok = bool(np.allclose(final_q, TRUE_CHAIN, rtol=0, atol=1e-6))
        convergence_ok = convergence_ok and ok
        entry["converged_to_discounted_returns"] = ok
        entry["true_chain"] = TRUE_CHAIN
        convergence[f"{lamda}"] = entry

    # H. Gamma sweep under lambda = 0.9.
    gamma_sweep = {}
    gamma_sweep_ok = True
    for gamma in (0.0, 0.5, 0.9, 1.0):
        entry = _run_chain_episodes(200, gamma, lamda=CHAIN_LAMDA)
        expected_q0 = float(gamma) ** 3 if gamma < 1.0 else 1.0
        ok = bool(np.isclose(entry["q0"], expected_q0, rtol=0, atol=1e-6))
        gamma_sweep_ok = gamma_sweep_ok and ok
        entry["expected_q0"] = expected_q0
        entry["ok"] = ok
        gamma_sweep[f"{gamma}"] = entry

    # I. Trace decay in the single-event case: eligibility = gamma*lambda.
    lambda_sweep = {}
    lambda_sweep_ok = True
    for lamda in (0.0, 0.5, 0.9, 1.0):
        res = _esl(
            [50.0], [0], [1], [0.0], [1], n_states=2, n_actions=2,
            gamma=0.9, lamda=lamda, learning_rate=0.0,
        )
        decay = 0.9 * lamda
        ok = bool(
            np.isclose(res["eligibility_table"][0][1], decay, atol=1e-12, rtol=0)
            and np.isclose(res["eligibility_table"][1][0], 0.0, atol=1e-12, rtol=0)
        )
        lambda_sweep_ok = lambda_sweep_ok and ok
        lambda_sweep[f"{lamda}"] = {
            "q": _q_summary(res), "expected_eligibility": decay, "ok": ok,
        }

    # J. Terminal reset and trace accumulation on revisits.
    reset_res = _esl(
        [10.0, 20.0, 30.0], [0, 1, 0], [0, 1, 1], [0.0, 0.5, 0.0], [1, None, 1],
        n_states=2, n_actions=2, gamma=0.5, lamda=0.5, learning_rate=0.1,
    )
    terminal_reset_ok = bool(
        np.allclose(reset_res["eligibility_table"], [[0.0, 0.25], [0.0, 0.0]], atol=1e-12, rtol=0)
    )
    revisit = _esl(
        [10.0, 20.0, 30.0], [0, 0, 0], [0, 0, 0], [0.0, 0.0, 1.0], [1, 1, None],
        n_states=2, n_actions=1, gamma=0.8, lamda=0.5, learning_rate=0.1,
    )
    # decay = gamma*lamda = 0.4 per visit: event 1 trace 1.0 -> 0.4, event 2
    # 0.4+1=1.4 -> 0.56, event 3 0.56+1=1.56; Q[0,0]=0.1*1.0*1.56=0.156.
    revisit_ok = bool(np.isclose(revisit["q_table"][0][0], 0.156, atol=1e-12, rtol=0))

    # K. Delta signal driving spiking plasticity.
    def signal(reward=0.02, lr=0.1):
        return _esl(
            [50.0], [0], [0], [reward], [None], n_states=1, n_actions=1,
            duration=CONFIG["duration"], dt=dt, gamma=0.9, learning_rate=lr,
        )

    delta_signal = signal(0.02)
    single_sweep = {}
    single_feedback_ok = True
    single_zero_ok = True
    single_sweep_ok = True
    prev_weights = None
    prev_spikes = None
    changed = 0
    for reward in (0.0, 0.005, 0.01, 0.02, 0.04):
        sig = signal(reward)
        res = simulate_lif_network_stdp(**CONFIG, dopamine_deltas=sig["dopamine_deltas"])
        met = _metrics(res)
        single_sweep[f"{reward}"] = {
            "deltas": [float(v) for v in sig["deltas"]],
            "metrics": met,
        }
        if reward == 0.0:
            single_zero_ok = single_zero_ok and met["weight_updates"] == 0 and met["spikes"] > 0
        else:
            single_sweep_ok = single_sweep_ok and bool(
                np.allclose(sig["deltas"], [reward], atol=1e-12, rtol=0)
            )
        if prev_weights is not None and not np.array_equal(prev_weights, _to_dense(res["weights"])):
            changed += 1
        prev_weights = _to_dense(res["weights"])
        prev_spikes = met["spikes"]
    single_feedback_ok = changed > 0

    # L. Explicit release times equivalence.
    explicit = simulate_lif_network_stdp(**CONFIG, dopamine_times=[50.0], dopamine_amount=0.02)
    explicit_res = simulate_lif_network_stdp(**CONFIG, dopamine_deltas=delta_signal["dopamine_deltas"])
    delta_vs_times_ok = bool(
        explicit_res["weight_updates"] == explicit["weight_updates"]
        and np.allclose(_to_dense(explicit_res["weights"]), _to_dense(explicit["weights"]), atol=1e-14, rtol=0)
    )

    # M. Positive/negative mirror and zero gate.
    pos = _esl([149.0], [0], [0], [0.002], [None], n_states=1, n_actions=1, duration=CONFIG["duration"], dt=dt)
    neg = _esl([149.0], [0], [0], [-0.002], [None], n_states=1, n_actions=1, duration=CONFIG["duration"], dt=dt)
    pos_res = simulate_lif_network_stdp(**CONFIG, dopamine_deltas=pos["dopamine_deltas"])
    neg_res = simulate_lif_network_stdp(**CONFIG, dopamine_deltas=neg["dopamine_deltas"])
    pos_delta = _to_dense(pos_res["weight_delta"])
    neg_delta = _to_dense(neg_res["weight_delta"])
    mirror_ok = bool(
        pos_res["weight_updates"] == neg_res["weight_updates"]
        and pos_res["weight_updates"] > 0
        and np.allclose(pos_delta + neg_delta, 0.0, atol=1e-15, rtol=0)
    )

    # N. Multi-event learning-rate sweep.
    lr_sweep = {}
    lr_sweep_ok = True
    expected_lr = {
        0.0: [0.02, -0.01],
        0.25: [0.02, -0.015],
        0.5: [0.02, -0.02],
        1.0: [0.02, -0.03],
    }
    for lr in (0.0, 0.25, 0.5, 1.0):
        sig = _esl(
            [50.0, 100.0], [0, 0], [0, 0], [0.02, -0.01], [0, None],
            n_states=1, n_actions=1, duration=CONFIG["duration"], dt=dt,
            gamma=0.9, lamda=0.9, learning_rate=lr,
        )
        res = simulate_lif_network_stdp(**CONFIG, dopamine_deltas=sig["dopamine_deltas"])
        ok = bool(np.allclose(sig["deltas"], expected_lr[lr], atol=1e-12, rtol=0))
        lr_sweep_ok = lr_sweep_ok and ok
        lr_sweep[f"{lr}"] = {
            "deltas": [float(v) for v in sig["deltas"]],
            "metrics": _metrics(res),
            "matches_expected": ok,
        }

    # O. Dense vs CSR core equivalence on the same base matrix.
    base = _base()
    dense = _simulate_stdp_dynamics(base.copy(), **_core_common(dopamine_deltas=delta_signal["dopamine_deltas"]))
    csr = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **_core_common(dopamine_deltas=delta_signal["dopamine_deltas"]))
    dense_csr = {
        "weight_updates_dense": int(dense["weight_updates"]),
        "weight_updates_csr": int(csr["weight_updates"]),
        "weights_allclose": bool(np.allclose(_to_dense(dense["weights"]), _to_dense(csr["weights"]), atol=1e-12, rtol=1e-12)),
        "spike_neurons_equal": bool(np.array_equal(dense["spike_neurons"], csr["spike_neurons"])),
    }
    dense_csr_ok = bool(
        dense_csr["weight_updates_dense"] > 0
        and dense_csr["weight_updates_dense"] == dense_csr["weight_updates_csr"]
        and dense_csr["weights_allclose"]
    )

    # P. Wrapper matches core.
    wrapper = simulate_lif_network_stdp(
        n_exc=N_EXC, n_inh=N_INH, p_connect=CONFIG["p_connect"],
        duration=duration, dt=dt, seed=3, dopamine_deltas=delta_signal["dopamine_deltas"],
    )
    wrapper_core = _simulate_stdp_dynamics(
        _sample_network_weights(N_EXC, N_INH, CONFIG["p_connect"], 0.1, 0.5, 3, sparse_weights=False).copy(),
        **_core_common(dopamine_deltas=delta_signal["dopamine_deltas"]),
    )
    wrapper_matches_ok = bool(
        np.allclose(_to_dense(wrapper["weights"]), _to_dense(wrapper_core["weights"]), atol=1e-12, rtol=1e-12)
        and wrapper["weight_updates"] == wrapper_core["weight_updates"] > 0
        and np.array_equal(wrapper["spike_neurons"], wrapper_core["spike_neurons"])
    )

    # Q. Triplet STDP dense vs CSR with the same delta signal.
    dense_triplet = _simulate_stdp_dynamics(base.copy(), **_core_common(**TRIPLET, dopamine_deltas=delta_signal["dopamine_deltas"]))
    csr_triplet = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **_core_common(**TRIPLET, dopamine_deltas=delta_signal["dopamine_deltas"]))
    triplet_ok = bool(
        dense_triplet["weight_updates"] > 0
        and dense_triplet["weight_updates"] == csr_triplet["weight_updates"]
        and np.allclose(_to_dense(dense_triplet["weights"]), _to_dense(csr_triplet["weights"]), atol=1e-12, rtol=1e-12)
    )

    # R. CSR structure preservation.
    csr_structure_ok = bool(
        sparse.isspmatrix_csr(csr["weights"])
        and csr["weights"].nnz == csr["initial_weights"].nnz
        and np.array_equal(csr["weights"].indptr, csr["initial_weights"].indptr)
        and np.array_equal(csr["weights"].indices, csr["initial_weights"].indices)
    )

    # S. Sparse wrapper accepts delta signals.
    sparse_wrapper = simulate_lif_network_stdp_sparse(
        n_exc=N_EXC, n_inh=N_INH, p_connect=CONFIG["p_connect"],
        duration=duration, dt=dt, seed=0, dopamine_deltas=delta_signal["dopamine_deltas"],
    )
    sparse_wrapper_ok = bool(
        sparse.isspmatrix_csr(sparse_wrapper["weights"])
        and sparse_wrapper["weight_updates"] > 0
    )

    # T. Conductance-based STDP accepts the delta signal and gates on zero.
    cond_res = simulate_lif_network_conductance_stdp(
        n_exc=N_EXC, n_inh=N_INH, p_connect=CONFIG["p_connect"],
        duration=duration, dt=dt, seed=0, dopamine_deltas=delta_signal["dopamine_deltas"],
    )
    cond_zero = simulate_lif_network_conductance_stdp(
        n_exc=N_EXC, n_inh=N_INH, p_connect=CONFIG["p_connect"],
        duration=duration, dt=dt, seed=0, dopamine_deltas=np.zeros_like(delta_signal["dopamine_deltas"]),
    )
    conductance_ok = bool(
        cond_res["weight_updates"] > 0 and cond_zero["weight_updates"] == 0
        and np.all(np.isfinite(_to_dense(cond_res["weights"])))
    )

    # U. Continuation with returned q_table matches one longer call.
    ep_a = dict(
        event_times=[10.0, 20.0], states=[0, 1], actions=[0, 0],
        rewards=[1.0, 0.0], next_states=[1, None],
    )
    ep_b = dict(
        event_times=[90.0, 100.0], states=[0, 1], actions=[0, 0],
        rewards=[0.0, 1.0], next_states=[1, None],
    )
    combined_payload = {k: ep_a[k] + ep_b[k] for k in ("event_times", "states", "actions", "rewards", "next_states")}
    common = dict(n_states=2, n_actions=1, duration=200.0, dt=0.1, gamma=0.9, lamda=0.9, learning_rate=0.5)
    combined = expected_sarsa_lambda_rpe(**combined_payload, **common)
    first = expected_sarsa_lambda_rpe(**ep_a, **common)
    second = expected_sarsa_lambda_rpe(**ep_b, **common, q_initial=first["q_table"])
    continuation_ok = bool(
        np.allclose(combined["q_table"], second["q_table"], atol=1e-12, rtol=0)
        and np.allclose(combined["deltas"], first["deltas"] + second["deltas"], atol=1e-12, rtol=0)
        and np.allclose(combined["dopamine_deltas"], first["dopamine_deltas"] + second["dopamine_deltas"], atol=1e-12, rtol=0)
    )

    all_finite_ok = bool(
        all(entry["metrics"]["all_finite"] for entry in single_sweep.values())
        and all(entry["metrics"]["all_finite"] for entry in lr_sweep.values())
    )

    checks = {
        "esl_hand_derivation": hand_ok,
        "esl_lamda_zero_matches_expected_sarsa": lambda_zero_ok,
        "esl_gamma_zero_ignores_traces": gamma_zero_ok,
        "esl_one_hot_policy_matches_sarsa_lambda": one_hot_ok,
        "esl_greedy_lamda_zero_matches_q_learning": greedy_ok,
        "esl_uniform_policy_mean_next_value": uniform_ok,
        "esl_chain_converges_for_lamda_sweep": convergence_ok,
        "esl_gamma_sweep_discounts_return": gamma_sweep_ok,
        "esl_trace_decay_equals_gamma_lamda": lambda_sweep_ok,
        "esl_terminal_resets_all_traces": terminal_reset_ok,
        "esl_traces_accumulate_on_revisit": revisit_ok,
        "esl_single_sweep_reward_feedback_changes_spiking": single_feedback_ok,
        "esl_single_sweep_zero_reward_blocks_plasticity": single_zero_ok,
        "esl_single_sweep_deltas_match_rewards": single_sweep_ok,
        "esl_single_event_matches_explicit_release_times": delta_vs_times_ok,
        "esl_negative_delta_mirrors_positive": mirror_ok,
        "esl_zero_delta_gates_all_plasticity": single_zero_ok,
        "esl_multi_event_lr_sweep_tracks_expected": lr_sweep_ok,
        "esl_dense_csr_core_equivalent": dense_csr_ok,
        "esl_wrapper_matches_core": wrapper_matches_ok,
        "esl_triplet_dense_csr_equivalent": triplet_ok,
        "esl_csr_structure_preserved": csr_structure_ok,
        "esl_sparse_wrapper_accepts_deltas": sparse_wrapper_ok,
        "esl_conductance_stdp_accepts_deltas": conductance_ok,
        "esl_continuation_matches_single_call": continuation_ok,
        "esl_all_metrics_finite": all_finite_ok,
    }

    payload = {
        "description": (
            "Reward-modulated (three-factor) STDP driven by a tabular on-policy "
            "Expected SARSA(lambda) critic with accumulating state-action "
            "eligibility traces (Sutton & Barto 2018, 2nd ed., Section 12.7 "
            "backward view with the expectation-based target of Section 6.6). "
            "delta = reward + gamma * sum_a' pi(a'|next_state) * Q(next_state, a') "
            "- Q(state, action) (no bootstrap at a terminal next state); "
            "E(state, action) <- E + 1; Q <- Q + learning_rate * delta * E; "
            "then E <- gamma*lambda*E, or E <- 0 after a terminal next state."
        ),
        "reference": (
            "Sutton & Barto (2018) Reinforcement Learning: An Introduction, "
            "2nd ed., MIT Press, Section 12.7 'Sarsa(lambda)' backward view; "
            "Section 6.6 'Expected Sarsa'; Schultz, Dayan & Montague (1997); "
            "Fremaux & Gerstner (2016) three-factor reward-modulated STDP."
        ),
        "rule": (
            "delta_k = reward_k + gamma * sum_a' pi(a'|next_state_k) * "
            "Q(next_state_k, a') - Q(state_k, action_k) (terminal next state "
            "contributes no bootstrap); E(state,a) <- E(state,a) + 1; "
            "Q <- Q + learning_rate*delta_k*E; if terminal next state: E <- 0 "
            "else E <- gamma*lambda*E; dopamine_deltas[step_k] += delta_k."
        ),
        "config": CONFIG,
        "reward_defaults": REWARD_DEFAULTS,
        "triplet": TRIPLET,
        "hand_derivation": {"gamma": 0.9, "lamda": 0.9, "learning_rate": 0.5,
                            "policy": ONE_HOT0, "result": _q_summary(hand)},
        "lambda_zero_vs_expected_sarsa": {
            "expected_sarsa_lambda": _q_summary(lam0),
            "expected_sarsa": _q_summary(expected_same),
        },
        "gamma_zero": gamma_zero,
        "one_hot_vs_sarsa_lambda": {
            "expected_sarsa_lambda": _q_summary(onhot),
            "sarsa_lambda": _q_summary(sarsa_l),
        },
        "greedy_lambda_zero_vs_q_learning": {
            "expected_sarsa_lambda": _q_summary(greedy_l0),
            "q_learning": _q_summary(ql),
        },
        "uniform_policy": _q_summary(uniform),
        "chain": {"episodes": CHAIN_EPISODES, "gamma": CHAIN_GAMMA,
                  "convergence": convergence, "gamma_sweep": gamma_sweep},
        "lambda_sweep": lambda_sweep,
        "terminal_reset": {"result": _q_summary(reset_res), "ok": terminal_reset_ok},
        "revisit": {"result": _q_summary(revisit), "ok": revisit_ok},
        "single_reward_sweep": single_sweep,
        "multi_event_lr_sweep": lr_sweep,
        "single_event_vs_explicit_times": {
            "weight_updates_deltas": int(explicit_res["weight_updates"]),
            "weight_updates_times": int(explicit["weight_updates"]),
            "ok": delta_vs_times_ok,
        },
        "negative_delta_mirror": {
            "positive_updates": int(pos_res["weight_updates"]),
            "negative_updates": int(neg_res["weight_updates"]),
            "positive_delta": float(pos["deltas"][0]),
            "negative_delta": float(neg["deltas"][0]),
            "sum_allclose_zero": bool(np.allclose(pos_delta + neg_delta, 0.0, atol=1e-15, rtol=0)),
            "ok": mirror_ok,
        },
        "dense_csr": dense_csr,
        "wrapper_matches_core": {
            "weight_updates": int(wrapper["weight_updates"]),
            "matches_core": wrapper_matches_ok,
        },
        "triplet_expected_sarsa_lambda": {
            "weight_updates_dense": int(dense_triplet["weight_updates"]),
            "weight_updates_csr": int(csr_triplet["weight_updates"]),
            "weights_allclose": bool(np.allclose(_to_dense(dense_triplet["weights"]), _to_dense(csr_triplet["weights"]), atol=1e-12, rtol=1e-12)),
            "spikes": int(np.sum(dense_triplet["counts"])),
        },
        "csr_structure_ok": csr_structure_ok,
        "sparse_wrapper_deltas": {
            "is_csr": bool(sparse.isspmatrix_csr(sparse_wrapper["weights"])),
            "weight_updates": int(sparse_wrapper["weight_updates"]),
            "ok": sparse_wrapper_ok,
        },
        "conductance_stdp": {
            "positive_weight_updates": int(cond_res["weight_updates"]),
            "zero_weight_updates": int(cond_zero["weight_updates"]),
            "ok": conductance_ok,
        },
        "continuation": {
            "combined_q_table": [[float(v) for v in row] for row in combined["q_table"]],
            "continued_q_table": [[float(v) for v in row] for row in second["q_table"]],
            "ok": continuation_ok,
        },
        "checks": checks,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("hand q_table:", hand["q_table"])
    print("lambda zero vs expected sarsa:", lambda_zero_ok)
    print("uniform expected next:", uniform["expected_next_values"], "deltas:", uniform["deltas"])
    print("chain convergence:", {k: [round(r[0], 6) for r in v["final_q_table"]] for k, v in convergence.items()})
    print("gamma sweep q0:", {k: round(v["q0"], 6) for k, v in gamma_sweep.items()})
    print("single sweep spikes:", {k: v["metrics"]["spikes"] for k, v in single_sweep.items()})
    print("lr sweep deltas:", {k: v["deltas"] for k, v in lr_sweep.items()})
    print("negative delta mirror:", payload["negative_delta_mirror"])
    print("dense/csr:", dense_csr)
    print("triplet:", payload["triplet_expected_sarsa_lambda"])
    for key, value in checks.items():
        print(f"  [{'PASS' if value else 'FAIL'}] {key}")
    failed = [k for k, v in checks.items() if not v]
    print(f"checks: {len(checks) - len(failed)}/{len(checks)} true")
    print("saved:", OUT)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
