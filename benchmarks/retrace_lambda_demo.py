"""Reward-modulated STDP driven by an off-policy tabular Retrace(lambda) critic.

Reference: Munos, Stepleton, Harutyunyan & Bellemare (2016), "Safe and
Efficient Off-Policy Reinforcement Learning", NeurIPS 29; Sutton & Barto
(2018), Reinforcement Learning: An Introduction, 2nd ed., Section 12.9
"Off-policy Traces with Control Variates".

For each event t with state s, action a, reward r and next state s' (None =
terminal) the target is the coefficient-weighted Retrace return

    G_t = Q(s, a) + delta_t
        + sum_{k>=1} gamma^k (prod_{i=1..k} c_{t+i}) delta_{t+k}

with delta_j = r_j + gamma * sum_a' pi(a'|s_{j+1}) Q(s_{j+1}, a')
              - Q(s_j, a_j)                        (0 at a terminal state)
and c_j = lamda * min(1, pi(a_j|s_j) / mu(a_j|s_j)). Episodes are delimited
by terminal next states. delta = G_t - Q(s, a) feeds the same step-level
dopamine increments as the other tabular critics.

Runs a dense current-based LIF network (80 excitatory, 20 inhibitory neurons)
with three-factor STDP gated by the step-wise signed dopamine increments
produced by :func:`spiking_lab.reward.retrace_lambda_rpe`.

Writes: benchmarks/results/retrace_lambda_demo.json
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
from spiking_lab.reward import (  # noqa: E402
    expected_sarsa_rpe,
    retrace_lambda_rpe,
    sarsa_lambda_rpe,
)

OUT = ROOT / "benchmarks" / "results" / "retrace_lambda_demo.json"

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
CHAIN_LR = 0.5
CHAIN_EPISODES = 300
CHAIN_LAMBDA = 0.9

CORE_COMMON = dict(
    n_exc=N_EXC,
    n_inh=N_INH,
    i_bg=1.2,
    duration=150.0,
    dt=0.1,
    tau_m=20.0,
    tau_syn=5.0,
    v_rest=-65.0,
    v_reset=-70.0,
    v_th=-55.0,
    r_m=10.0,
    t_ref=2.0,
    a_plus=0.01,
    a_minus=0.0105,
    tau_plus=20.0,
    tau_minus=20.0,
    w_min=0.0,
    w_max=1.0,
    dopamine_baseline=0.0,
    dopamine_tau=200.0,
    eligibility_tau=1000.0,
)


def _to_dense(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def _meta(result):
    return {
        "n_update_steps": int(result["weight_updates"]),
        "spikes": int(np.sum(result["counts"])),
        "all_finite": bool(
            np.all(np.isfinite(_to_dense(result["weights"])))
            and np.all(np.isfinite(_to_dense(result["weight_delta"])))
        ),
    }


def _q_summary(result):
    return {
        "event_times": [float(v) for v in result["event_times"]],
        "event_steps": [int(v) for v in result["event_steps"]],
        "states": [int(v) for v in result["states"]],
        "actions": [int(v) for v in result["actions"]],
        "next_states": list(result["next_states"]),
        "rewards": [float(v) for v in result["rewards"]],
        "deltas": [float(v) for v in result["deltas"]],
        "td_targets": [float(v) for v in result["td_targets"]],
        "q_values_before": [float(v) for v in result["q_values_before"]],
        "q_values_after": [float(v) for v in result["q_values_after"]],
        "q_table": [[float(v) for v in row] for row in result["q_table"]],
        "target_policy_table": [
            [float(v) for v in row] for row in result["target_policy_table"]
        ],
        "behavior_policy_table": [
            [float(v) for v in row] for row in result["behavior_policy_table"]
        ],
        "dopamine_nonzero": int(np.count_nonzero(result["dopamine_deltas"])),
        "dopamine_abs_sum": float(np.sum(np.abs(result["dopamine_deltas"]))),
        "n_states": int(result["n_states"]),
        "n_actions": int(result["n_actions"]),
        "lamda": float(result["lamda"]),
        "gamma": float(result["gamma"]),
        "learning_rate": float(result["learning_rate"]),
    }


def _rt(
    event_times,
    states,
    actions,
    rewards,
    next_states,
    n_states=2,
    n_actions=2,
    duration=300.0,
    dt=0.1,
    **kwargs,
):
    return retrace_lambda_rpe(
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


def _close(a, b, atol=1e-12):
    return bool(
        np.allclose(
            np.asarray(a, dtype=float),
            np.asarray(b, dtype=float),
            rtol=0.0,
            atol=atol,
        )
    )


def _run_network(signal, **overrides):
    return simulate_lif_network_stdp(
        **CONFIG, dopamine_deltas=signal["dopamine_deltas"], **overrides
    )


def main():
    checks = {}
    out = {
        "description": (
            "Tabular off-policy Retrace(lambda) critic producing step-wise "
            "dopamine increments; runs in a dense 80 E + 20 I LIF network "
            "with three-factor STDP, plus coefficient/ratio sweeps, "
            "reductions to Expected SARSA / Monte Carlo, and parameter sweeps."
        ),
        "reference": (
            "Munos, Stepleton, Harutyunyan & Bellemare (2016), 'Safe and "
            "Efficient Off-Policy Reinforcement Learning', NeurIPS 29; "
            "Sutton & Barto (2018), Reinforcement Learning: An Introduction, "
            "2nd ed., Section 12.9"
        ),
        "rule": (
            "G_t = Q(s,a) + delta_t + sum_{k>=1} gamma^k (prod c_{t+i}) "
            "delta_{t+k}; delta_j = r_j + gamma*E_pi[Q(s',.)] - Q(s_j,a_j); "
            "c_j = lamda*min(1, pi(a_j|s_j)/mu(a_j|s_j)); "
            "delta = G_t - Q(s,a); Q(s,a) += learning_rate*delta; "
            "dopamine_deltas[step] += delta"
        ),
        "config": dict(CONFIG),
        "reward_defaults": dict(REWARD_DEFAULTS),
        "triplet": dict(TRIPLET),
    }

    # 1. Single event: terminal reward -> delta = reward, Q = lr * delta.
    single = _rt(
        [50.0], [0], [0], [0.02], [None], n_states=1, n_actions=1,
        duration=150.0, dt=0.1, gamma=0.9, learning_rate=0.1,
    )
    out["single_event"] = _q_summary(single)
    checks["retrace_single_event_delta"] = _close(single["deltas"], [0.02])
    checks["retrace_single_event_q_update"] = _close(single["q_table"], [[0.002]])
    checks["retrace_single_event_step_amount"] = _close(
        single["dopamine_deltas"][500], 0.02
    )

    # 2. Hand-derived two-step chain: uniform policies, one action,
    # gamma=0.5, lamda=1, lr=0.1, zero initial Q -> targets [0.5, 1.0].
    two = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        n_states=2, n_actions=1, lamda=1.0, gamma=0.5, learning_rate=0.1,
    )
    out["hand_derived_two_step"] = _q_summary(two)
    checks["retrace_hand_derived_two_step_targets"] = _close(
        two["td_targets"], [0.5, 1.0]
    )
    checks["retrace_hand_derived_two_step_deltas"] = _close(
        two["deltas"], [0.5, 1.0]
    )
    checks["retrace_hand_derived_two_step_q_table"] = _close(
        two["q_table"], [[0.05], [0.1]]
    )

    # 3. Off-policy ratio: behavior 0.8 vs target 0.4 at (s1, a0) -> rho=0.5,
    # c = lamda*rho = 0.25 -> G0 = 0.5*0.25*1.0 = 0.125.
    off = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        n_states=2, n_actions=2,
        target_policy=[[0.5, 0.5], [0.4, 0.6]],
        behavior_policy=[[0.5, 0.5], [0.8, 0.2]],
        lamda=0.5, gamma=0.5, learning_rate=0.1,
    )
    out["behavior_ratio"] = _q_summary(off)
    checks["retrace_behavior_ratio_scales_trace"] = bool(
        _close(off["td_targets"], [0.125, 1.0])
        and _close(off["behavior_policy_table"], [[0.5, 0.5], [0.8, 0.2]])
        and _close(off["target_policy_table"], [[0.5, 0.5], [0.4, 0.6]])
    )

    # 4. Ratio clamped at 1 when target exceeds behavior: target 0.9 vs
    # behavior 0.3 at (s1, a0) -> rho=3 -> c = lamda. With q_init
    # Q(s1)=[0.4, 0.2], V(s1)=0.38, delta0=0.19 and
    # G0 = 0 + 0.19 + 0.5*0.5*(1.0 - 0.4) = 0.34.
    clamp = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        n_states=2, n_actions=2,
        target_policy=[[0.5, 0.5], [0.9, 0.1]],
        behavior_policy=[[0.5, 0.5], [0.3, 0.7]],
        lamda=0.5, gamma=0.5, learning_rate=0.1,
        q_initial=[[0.0, 0.0], [0.4, 0.2]],
    )
    out["ratio_clamp"] = _q_summary(clamp)
    checks["retrace_ratio_clamped_at_one"] = bool(
        _close(clamp["td_targets"], [0.34, 1.0])
    )

    # 5. Zero target probability zeroes the trace: target pi(a0|s1)=0 ->
    # c = 0 -> G0 = Q0 + delta0 = 0.5*V(s1) = 0.5*0.2 = 0.1.
    zero_pi = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        n_states=2, n_actions=2,
        target_policy=[[0.5, 0.5], [0.0, 1.0]],
        behavior_policy=[[0.5, 0.5], [0.5, 0.5]],
        lamda=1.0, gamma=0.5, learning_rate=0.1,
        q_initial=[[0.0, 0.0], [0.4, 0.2]],
    )
    out["zero_target_prob"] = _q_summary(zero_pi)
    checks["retrace_zero_target_prob_zeroes_trace"] = _close(
        zero_pi["td_targets"], [0.1, 1.0]
    )

    # 6. lamda = 0 reduces to Expected SARSA with the same target policy.
    traj = dict(
        event_times=[10.0, 20.0, 30.0, 40.0],
        states=[0, 1, 0, 1], actions=[0, 1, 0, 1],
        rewards=[0.5, -0.2, 1.0, 0.3], next_states=[1, 0, 1, None],
    )
    policy = [[0.3, 0.7], [0.6, 0.4]]
    q_init = [[0.2, 0.4], [0.1, 0.3]]
    l0 = _rt(
        **traj, n_states=2, n_actions=2, lamda=0.0, gamma=0.9,
        learning_rate=0.1, q_initial=q_init, target_policy=policy,
    )
    expected = expected_sarsa_rpe(
        **traj, n_states=2, n_actions=2, duration=300.0, dt=0.1,
        gamma=0.9, learning_rate=0.1, q_initial=q_init, policy=policy,
    )
    out["lamda_zero"] = _q_summary(l0)
    checks["retrace_lamda_zero_matches_expected_sarsa"] = bool(
        _close(l0["deltas"], expected["deltas"])
        and _close(l0["q_table"], expected["q_table"])
        and _close(l0["td_targets"], expected["td_targets"])
        and _close(l0["q_values_before"], expected["q_values_before"])
        and _close(l0["q_values_after"], expected["q_values_after"])
    )

    # 7. gamma = 0 reduces every return to the event's own reward.
    g0 = _rt(
        **traj, n_states=2, n_actions=2, lamda=0.5, gamma=0.0,
        learning_rate=0.1, q_initial=q_init, target_policy=policy,
    )
    out["gamma_zero"] = _q_summary(g0)
    checks["retrace_gamma_zero_immediate_reward"] = _close(
        g0["td_targets"], [0.5, -0.2, 1.0, 0.3]
    )

    # 8. lamda = 1 with on-policy deterministic actions is the Monte Carlo
    # return: G = r + gamma*r_next + gamma^2*r_next2 ...
    mc = _rt(
        [10.0, 20.0, 30.0], [0, 1, 2], [0, 0, 0], [1.0, 2.0, 3.0],
        [1, 2, None], n_states=3, n_actions=1, lamda=1.0, gamma=0.5,
        learning_rate=1.0,
    )
    out["lamda_one"] = _q_summary(mc)
    checks["retrace_lamda_one_matches_discounted_return"] = bool(
        _close(mc["td_targets"], [2.75, 3.5, 3.0])
        and _close(mc["q_table"], [[2.75], [3.5], [3.0]])
    )

    # 9. lamda sweep: event-0 target interpolates from V_pi(s') toward the
    # sampled continuation. Events [0, 1], Q(s1)=0.5, gamma=0.5, lr=0:
    # G0 = 0.25 + 0.25*lamda -> [0.25, 0.375, 0.475, 0.5].
    lamda_out = {}
    for lam in (0.0, 0.5, 0.9, 1.0):
        r = _rt(
            [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
            n_states=2, n_actions=1, lamda=lam, gamma=0.5,
            learning_rate=0.0, q_initial=[[0.0], [0.5]],
        )
        lamda_out[str(lam)] = float(r["td_targets"][0])
    out["lamda_sweep"] = lamda_out
    checks["retrace_lamda_sweep_interpolates"] = bool(
        _close(lamda_out["0.0"], 0.25)
        and _close(lamda_out["0.5"], 0.375)
        and _close(lamda_out["0.9"], 0.475)
        and _close(lamda_out["1.0"], 0.5)
    )

    # 10. Terminal next state separates episodes.
    sep = _rt(
        [30.0, 90.0, 150.0], [0, 1, 2], [0, 0, 0], [0.0, 1.0, 5.0],
        [1, None, None], n_states=3, n_actions=1, lamda=0.5, gamma=0.5,
        learning_rate=0.0,
    )
    out["terminal_sep"] = _q_summary(sep)
    checks["retrace_terminal_separates_episodes"] = _close(
        sep["td_targets"], [0.25, 1.0, 5.0]
    )

    # 11. End of list bootstraps the last event's value (no terminal).
    tail = _rt(
        [30.0, 90.0], [0, 1], [0, 0], [0.0, 1.0], [1, 0],
        n_states=2, n_actions=1, lamda=0.5, gamma=0.25, learning_rate=0.0,
    )
    out["list_tail"] = _q_summary(tail)
    checks["retrace_list_tail_bootstraps"] = _close(
        tail["td_targets"], [0.125, 1.0]
    )

    # 12. Step-level dopamine: two events in the same step are summed.
    step_sig = _rt(
        [50.0, 50.0, 100.0], [0, 0, 0], [0, 0, 0],
        [0.02, -0.01, 0.03], [None, None, None],
        n_states=1, n_actions=1, duration=150.0, dt=0.1,
        lamda=0.9, gamma=0.9, learning_rate=0.1,
    )
    out["step_sum"] = _q_summary(step_sig)
    checks["retrace_step_deltas_summed"] = bool(
        _close(
            step_sig["dopamine_deltas"][500],
            step_sig["deltas"][0] + step_sig["deltas"][1],
        )
        and _close(step_sig["dopamine_deltas"][1000], step_sig["deltas"][2])
        and np.count_nonzero(step_sig["dopamine_deltas"]) == 2
    )

    # 13. Off-policy convergence: greedy target on a 4-state chain, uniform
    # behavior sampling every action; Q(s0)=0.729, Q(s1)=0.81, Q(s2)=0.9,
    # Q(s3)=1.0.
    chain_events = dict(
        event_times=[10.0, 20.0, 30.0, 40.0], states=[0, 1, 2, 3],
        actions=[1, 1, 1, 0], rewards=[0.0, 0.0, 0.0, 1.0],
        next_states=[1, 2, 3, None],
    )
    greedy = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]
    uniform_mu = [[0.5, 0.5]] * 4
    q_table = 0.0
    for _ in range(CHAIN_EPISODES):
        res = _rt(
            **chain_events, n_states=4, n_actions=2, duration=300.0, dt=0.1,
            lamda=CHAIN_LAMBDA, gamma=CHAIN_GAMMA, learning_rate=CHAIN_LR,
            q_initial=q_table, target_policy=greedy, behavior_policy=uniform_mu,
        )
        q_table = res["q_table"]
    out["convergence"] = {
        "final_table": q_table,
        "episodes": CHAIN_EPISODES,
        "lamda": CHAIN_LAMBDA,
        "gamma": CHAIN_GAMMA,
        "learning_rate": CHAIN_LR,
        "behavior": "uniform",
    }
    checks["retrace_off_policy_chain_converges"] = bool(
        _close(q_table[0][1], 0.729, atol=1e-6)
        and _close(q_table[1][1], 0.81, atol=1e-6)
        and _close(q_table[2][1], 0.9, atol=1e-6)
        and _close(q_table[3][0], 1.0, atol=1e-6)
    )

    # 14. Integration: zero reward gates all plasticity.
    zero_sig = _rt(
        [50.0], [0], [0], [0.0], [None], n_states=1, n_actions=1,
        duration=150.0, dt=0.1, gamma=0.9, learning_rate=0.1,
    )
    zero_result = _run_network(zero_sig)
    out["zero_gate"] = dict(
        dopamine_deltas_nonzero=int(np.count_nonzero(zero_sig["dopamine_deltas"])),
        weight_updates=int(zero_result["weight_updates"]),
        weights_equal_initial=bool(
            _close(zero_result["weights"], zero_result["initial_weights"])
        ),
    )
    checks["retrace_zero_delta_gates_plasticity"] = bool(
        np.count_nonzero(zero_sig["dopamine_deltas"]) == 0
        and zero_result["weight_updates"] == 0
        and _close(zero_result["weights"], zero_result["initial_weights"])
    )

    # 15. Positive vs negative delta on the dense network.
    pos_sig = _rt(
        [50.0], [0], [0], [0.02], [None], n_states=1, n_actions=1,
        duration=150.0, dt=0.1, gamma=0.9, learning_rate=0.1,
    )
    neg_sig = _rt(
        [50.0], [0], [0], [-0.02], [None], n_states=1, n_actions=1,
        duration=150.0, dt=0.1, gamma=0.9, learning_rate=0.1,
    )
    pos = _run_network(pos_sig)
    neg = _run_network(neg_sig)
    out["positive"] = _meta(pos)
    out["negative"] = _meta(neg)
    out["positive"]["weight_delta_sum"] = float(np.sum(_to_dense(pos["weight_delta"])))
    out["negative"]["weight_delta_sum"] = float(np.sum(_to_dense(neg["weight_delta"])))
    checks["retrace_positive_reward_drives_updates"] = bool(
        pos["weight_updates"] > 0
        and np.any(_to_dense(pos["weight_delta"]) > 0.0)
    )
    checks["retrace_negative_reward_drives_ltd"] = bool(
        neg["weight_updates"] > 0
        and np.any(_to_dense(neg["weight_delta"]) < 0.0)
    )
    checks["retrace_positive_negative_updates_equal_count"] = bool(
        pos["weight_updates"] == neg["weight_updates"]
    )

    # 16. Mirror +-delta on a small core network with symmetric bounds sums
    # to 0 (spike trains stay identical over this 120 ms window).
    base = _sample_network_weights(
        N_EXC, N_INH, CONFIG["p_connect"], 0.1, 0.5, CONFIG["seed"],
        sparse_weights=False,
    )
    mirror_base = _sample_network_weights(
        20, 5, 0.2, 0.1, 0.5, 3, sparse_weights=False
    )

    def _mirror_signal(reward):
        return _rt(
            [30.0], [0], [0], [reward], [None],
            n_states=1, n_actions=1, duration=120.0, dt=0.1,
            gamma=0.9, learning_rate=0.0,
        )

    mirror_kwargs = dict(CORE_COMMON)
    mirror_kwargs.update(n_exc=20, n_inh=5, duration=120.0)
    mirror_kwargs["w_min"] = -5.0
    mirror_kwargs["w_max"] = 5.0
    pos_core = _simulate_stdp_dynamics(
        mirror_base.copy(),
        **dict(mirror_kwargs,
               dopamine_deltas=_mirror_signal(0.02)["dopamine_deltas"])
    )
    neg_core = _simulate_stdp_dynamics(
        mirror_base.copy(),
        **dict(mirror_kwargs,
               dopamine_deltas=_mirror_signal(-0.02)["dopamine_deltas"])
    )
    mirror_sum = float(
        np.sum(_to_dense(pos_core["weight_delta"]))
        + np.sum(_to_dense(neg_core["weight_delta"]))
    )
    out["mirror"] = dict(
        positive_delta=0.02,
        negative_delta=-0.02,
        sum_allclose_zero=bool(abs(mirror_sum) < 1e-12),
        positive_updates=int(pos_core["weight_updates"]),
        negative_updates=int(neg_core["weight_updates"]),
    )
    checks["retrace_negative_delta_mirrors_positive"] = bool(
        pos_core["weight_updates"] == neg_core["weight_updates"]
        and abs(mirror_sum) < 1e-12
        and np.array_equal(pos_core["spike_neurons"], neg_core["spike_neurons"])
    )

    # 17. Dense vs CSR core equivalence and triplet mode.
    dense_csr_sig = _rt(
        [30.0, 70.0], [0, 0], [0, 1], [0.02, 0.0], [None, None],
        n_states=1, n_actions=2, duration=150.0, dt=0.1,
        lamda=0.9, gamma=0.9, learning_rate=0.1,
    )
    kwargs = dict(CORE_COMMON, dopamine_deltas=dense_csr_sig["dopamine_deltas"])
    dense = _simulate_stdp_dynamics(base.copy(), **kwargs)
    csr = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **kwargs)
    out["dense_csr"] = dict(
        weight_updates_dense=int(dense["weight_updates"]),
        weight_updates_csr=int(csr["weight_updates"]),
        weights_allclose=_close(_to_dense(dense["weights"]), _to_dense(csr["weights"])),
        weight_delta_allclose=_close(
            _to_dense(dense["weight_delta"]), _to_dense(csr["weight_delta"])
        ),
        spike_neurons_equal=bool(np.array_equal(dense["spike_neurons"], csr["spike_neurons"])),
    )
    checks["retrace_dense_csr_core_equivalent"] = bool(
        dense["weight_updates"] > 0
        and dense["weight_updates"] == csr["weight_updates"]
        and out["dense_csr"]["weights_allclose"]
        and out["dense_csr"]["weight_delta_allclose"]
        and out["dense_csr"]["spike_neurons_equal"]
    )
    triplet_kwargs = dict(
        CORE_COMMON, dopamine_deltas=dense_csr_sig["dopamine_deltas"], **TRIPLET
    )
    triplet_dense = _simulate_stdp_dynamics(base.copy(), **triplet_kwargs)
    triplet_csr = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **triplet_kwargs)
    out["triplet_mode"] = dict(
        weight_updates_dense=int(triplet_dense["weight_updates"]),
        weight_updates_csr=int(triplet_csr["weight_updates"]),
        weights_allclose=_close(
            _to_dense(triplet_dense["weights"]), _to_dense(triplet_csr["weights"])
        ),
        spikes=int(np.sum(triplet_dense["counts"])),
    )
    checks["retrace_triplet_dense_csr_equivalent"] = bool(
        triplet_dense["weight_updates"] > 0
        and out["triplet_mode"]["weights_allclose"]
    )

    # 18. Wrappers: dense wrapper matches core; sparse and conductance
    # wrappers accept the signal.
    wrapper = simulate_lif_network_stdp(
        **CONFIG, dopamine_deltas=dense_csr_sig["dopamine_deltas"]
    )
    out["wrapper"] = dict(
        weight_updates=int(wrapper["weight_updates"]),
        matches_core=_close(_to_dense(wrapper["weights"]), _to_dense(dense["weights"])),
    )
    checks["retrace_wrapper_matches_core"] = bool(
        wrapper["weight_updates"] > 0 and out["wrapper"]["matches_core"]
    )
    sparse_result = simulate_lif_network_stdp_sparse(
        **CONFIG, dopamine_deltas=pos_sig["dopamine_deltas"]
    )
    out["sparse_wrapper"] = dict(
        weight_updates=int(sparse_result["weight_updates"]),
        is_csr=bool(sparse.isspmatrix_csr(sparse_result["weights"])),
        nnz_preserved=bool(
            sparse_result["weights"].nnz == sparse_result["initial_weights"].nnz
        ),
    )
    checks["retrace_sparse_wrapper_accepts_deltas"] = bool(
        out["sparse_wrapper"]["weight_updates"] > 0
        and out["sparse_wrapper"]["is_csr"]
        and out["sparse_wrapper"]["nnz_preserved"]
    )
    cond_result = simulate_lif_network_conductance_stdp(
        **CONFIG, dopamine_deltas=pos_sig["dopamine_deltas"]
    )
    cond_after = _to_dense(cond_result["weights"])[:N_EXC, :N_EXC]
    cond_initial = _to_dense(cond_result["initial_weights"])[:N_EXC, :N_EXC]
    out["conductance_wrapper"] = dict(
        weight_updates=int(cond_result["weight_updates"]),
        conductance_edges=int(np.count_nonzero(cond_initial > 0)),
        conductance_mean_before_uS=float(cond_initial[cond_initial > 0].mean()),
        conductance_mean_after_uS=float(cond_after[cond_initial > 0].mean()),
    )
    checks["retrace_conductance_wrapper_accepts_deltas"] = bool(
        out["conductance_wrapper"]["weight_updates"] > 0
        and out["conductance_wrapper"]["conductance_mean_after_uS"]
        != out["conductance_wrapper"]["conductance_mean_before_uS"]
    )

    # 19. Consistency with on-policy SARSA(lambda=0) reduction: a one-hot
    # behavior/target pair on the sampled actions makes Retrace(lambda=0)
    # equal to SARSA(lambda=0) (one-step SARSA) on the same trajectory.
    one_hot_events = dict(
        event_times=[10.0, 20.0, 30.0], states=[0, 1, 2],
        actions=[1, 0, 1], rewards=[1.0, 0.0, 0.2], next_states=[1, 2, None],
        next_actions=[0, 1, None],
    )
    oh = np.zeros((3, 2))
    oh[0, 1] = 1.0
    oh[1, 0] = 1.0
    oh[2, 1] = 1.0
    rt0 = _rt(
        [10.0, 20.0, 30.0], [0, 1, 2], [1, 0, 1], [1.0, 0.0, 0.2],
        [1, 2, None], n_states=3, n_actions=2, lamda=0.0, gamma=0.9,
        learning_rate=0.1, target_policy=oh, behavior_policy=oh,
    )
    sl0 = sarsa_lambda_rpe(
        **one_hot_events, n_states=3, n_actions=2, duration=300.0, dt=0.1,
        lamda=0.0, gamma=0.9, learning_rate=0.1,
    )
    out["on_policy_one_step"] = _q_summary(rt0)
    checks["retrace_lamda_zero_one_hot_matches_sarsa_lambda"] = bool(
        _close(rt0["deltas"], sl0["deltas"])
        and _close(rt0["q_table"], sl0["q_table"])
        and _close(rt0["td_targets"], sl0["td_targets"])
    )

    out["checks"] = checks
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for key, value in out.items():
        if key != "checks":
            print(f"{key}: {json.dumps(value, ensure_ascii=False)}")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    passed = sum(bool(v) for v in checks.values())
    print(f"checks: {passed}/{len(checks)} true")
    print(f"saved: {OUT}")
    if passed != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
