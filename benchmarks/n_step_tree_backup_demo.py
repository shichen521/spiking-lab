"""Reward-modulated STDP driven by a tabular n-step Tree Backup critic.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 7.5 "n-step Tree Backup". An off-policy n-step action-value
critic that backs up through the tree of non-taken actions with the target
policy probabilities and without importance-sampling ratios::

    G <- r_j + gamma * (sum_a' pi(a'|x) * Q(x, a')
                        + pi(a_next|x) * (G - Q(x, a_next)))

The leaf of an n-step window is the policy expectation of the leaf state's
action values (zero at a terminal state). ``n_step = 1`` reproduces Expected
SARSA, ``gamma = 0`` reduces every return to the event's own reward, and a
one-hot policy on the trajectory actions reproduces n-step SARSA.

Runs a dense current-based LIF network (80 excitatory, 20 inhibitory neurons)
with three-factor STDP gated by step-wise signed dopamine increments produced
by :func:`spiking_lab.reward.n_step_tree_backup_rpe`.

Writes: benchmarks/results/n_step_tree_backup_demo.json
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
    expected_sarsa_lambda_rpe,
    expected_sarsa_rpe,
    n_step_sarsa_rpe,
    n_step_tree_backup_rpe,
)

OUT = ROOT / "benchmarks" / "results" / "n_step_tree_backup_demo.json"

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
CHAIN_N_STEP = 3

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
        "expected_next_values": [float(v) for v in result["expected_next_values"]],
        "q_values_before": [float(v) for v in result["q_values_before"]],
        "q_values_after": [float(v) for v in result["q_values_after"]],
        "q_table": [[float(v) for v in row] for row in result["q_table"]],
        "policy_table": [[float(v) for v in row] for row in result["policy_table"]],
        "dopamine_nonzero": int(np.count_nonzero(result["dopamine_deltas"])),
        "dopamine_abs_sum": float(np.sum(np.abs(result["dopamine_deltas"]))),
        "n_states": int(result["n_states"]),
        "n_actions": int(result["n_actions"]),
        "n_step": int(result["n_step"]),
        "gamma": float(result["gamma"]),
        "learning_rate": float(result["learning_rate"]),
    }


def _tree(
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
    return n_step_tree_backup_rpe(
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
            "Tabular off-policy n-step Tree Backup critic producing step-wise "
            "dopamine increments; runs in a dense 80 E + 20 I LIF network "
            "with three-factor STDP, plus parameter sweeps and reductions to "
            "Expected SARSA(0) / n-step SARSA."
        ),
        "reference": (
            "Sutton & Barto (2018), Reinforcement Learning: An Introduction, "
            "2nd ed., Section 7.5 'n-step Tree Backup'"
        ),
        "rule": (
            "G <- r_j + gamma * (sum_a' pi(a'|x) Q(x,a') + "
            "pi(a_next|x) (G - Q(x,a_next))); delta = G - Q(s,a); "
            "Q(s,a) += learning_rate * delta; dopamine_deltas[step] += delta"
        ),
        "config": dict(CONFIG),
        "reward_defaults": dict(REWARD_DEFAULTS),
        "triplet": dict(TRIPLET),
    }

    # 1. Single event: terminal reward -> delta = reward, Q = lr * delta.
    single = _tree(
        [50.0], [0], [0], [0.02], [None],
        n_states=1, n_actions=1, duration=150.0, dt=0.1,
        gamma=0.9, learning_rate=0.1,
    )
    out["single_event"] = _q_summary(single)
    checks["tree_single_event_delta"] = _close(single["deltas"], [0.02])
    checks["tree_single_event_q_update"] = _close(single["q_table"], [[0.002]])
    checks["tree_single_event_step_amount"] = _close(
        single["dopamine_deltas"][500], 0.02
    )

    # 2. Hand-derived three-event tree with uniform policy and Q == 1.
    tree3 = _tree(
        [10.0, 20.0, 30.0], [0, 1, 2], [0, 1, 0],
        [1.0, 0.0, 0.0], [1, 2, None],
        n_states=3, n_actions=2, n_step=2, gamma=0.9, learning_rate=0.0,
        q_initial=1.0,
    )
    out["tree_weights"] = _q_summary(tree3)
    expected0 = 1.0 + 0.9 * (0.5 * (0.0 + 0.9 * 1.0) + 0.5 * 1.0)
    expected1 = 0.0 + 0.9 * (1.0 + 0.5 * (0.0 - 1.0))
    checks["tree_hand_derived_targets"] = bool(
        _close(tree3["td_targets"][0], expected0)
        and _close(tree3["td_targets"][1], expected1)
    )
    checks["tree_hand_derived_deltas"] = bool(
        _close(tree3["deltas"][0], expected0 - 1.0)
        and _close(tree3["deltas"][1], expected1 - 1.0)
    )

    # 3. n_step = 1 reduces to Expected SARSA with the same policy.
    traj = dict(
        event_times=[10.0, 20.0, 30.0, 40.0],
        states=[0, 1, 0, 1], actions=[0, 1, 0, 1],
        rewards=[0.5, -0.2, 1.0, 0.3], next_states=[1, 0, 1, None],
    )
    policy = [[0.3, 0.7], [0.6, 0.4]]
    q_init = [[0.2, 0.4], [0.1, 0.3]]
    tree1 = _tree(**traj, n_states=2, n_actions=2, n_step=1, gamma=0.9,
                  learning_rate=0.1, q_initial=q_init, policy=policy)
    expected = expected_sarsa_rpe(
        **traj, n_states=2, n_actions=2, duration=300.0, dt=0.1,
        gamma=0.9, learning_rate=0.1, q_initial=q_init, policy=policy,
    )
    out["n_step_one"] = _q_summary(tree1)
    checks["tree_n_step_one_matches_expected_sarsa"] = bool(
        _close(tree1["deltas"], expected["deltas"])
        and _close(tree1["q_table"], expected["q_table"])
    )

    # 4. gamma = 0 reduces every return to the event's own reward.
    tree_g0 = _tree(**traj, n_states=2, n_actions=2, n_step=3, gamma=0.0,
                    learning_rate=0.1, q_initial=q_init, policy=policy)
    out["gamma_zero"] = _q_summary(tree_g0)
    checks["tree_gamma_zero_immediate_reward"] = _close(
        tree_g0["td_targets"], [0.5, -0.2, 1.0, 0.3]
    )

    # 5. One-hot target policy on trajectory actions reduces to n-step SARSA.
    oh_events = dict(
        event_times=[10.0, 20.0, 30.0, 40.0, 50.0],
        states=[0, 1, 2, 3, 4], actions=[0, 1, 0, 1, 0],
        rewards=[1.0, 0.0, 0.5, 0.0, 0.2], next_states=[1, 2, 3, 4, None],
    )
    oh_policy = np.zeros((5, 2))
    for s, a in zip(oh_events["states"], oh_events["actions"]):
        oh_policy[s, a] = 1.0
    tree_oh = _tree(**oh_events, n_states=5, n_actions=2, n_step=3,
                    gamma=0.9, learning_rate=0.1, q_initial=1.0,
                    policy=oh_policy)
    sarsa_oh = n_step_sarsa_rpe(
        **oh_events, next_actions=[1, 0, 1, 0, None], n_states=5, n_actions=2,
        duration=300.0, dt=0.1, n_step=3, gamma=0.9, learning_rate=0.1,
        q_initial=1.0,
    )
    out["one_hot"] = _q_summary(tree_oh)
    checks["tree_one_hot_matches_n_step_sarsa"] = bool(
        _close(tree_oh["deltas"], sarsa_oh["deltas"])
        and _close(tree_oh["q_table"], sarsa_oh["q_table"])
    )

    # 6. Greedy target policy on a 4-state chain: tree backup converges to
    # the discounted returns.
    chain_events = dict(
        event_times=[10.0, 20.0, 30.0, 40.0], states=[0, 1, 2, 3],
        actions=[1, 1, 1, 0], rewards=[0.0, 0.0, 0.0, 1.0],
        next_states=[1, 2, 3, None],
    )
    greedy_policy = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]
    q_table = 0.0
    for _ in range(CHAIN_EPISODES):
        res = _tree(
            **chain_events, n_states=4, n_actions=2, duration=300.0, dt=0.1,
            n_step=CHAIN_N_STEP, gamma=CHAIN_GAMMA, learning_rate=CHAIN_LR,
            q_initial=q_table, policy=greedy_policy,
        )
        q_table = res["q_table"]
    out["convergence"] = {
        "final_table": q_table,
        "episodes": CHAIN_EPISODES,
        "n_step": CHAIN_N_STEP,
        "gamma": CHAIN_GAMMA,
        "learning_rate": CHAIN_LR,
    }
    checks["tree_greedy_chain_converges"] = bool(
        _close(q_table[0][1], 0.729, atol=1e-6)
        and _close(q_table[1][1], 0.81, atol=1e-6)
        and _close(q_table[2][1], 0.9, atol=1e-6)
        and _close(q_table[3][0], 1.0, atol=1e-6)
    )

    # 7. gamma sweep: event-0 targets move monotonically with gamma.
    gamma_out = {}
    for g in (0.0, 0.5, 0.9, 1.0):
        r = _tree(
            **traj, n_states=2, n_actions=2, n_step=3, gamma=g,
            learning_rate=0.0, q_initial=q_init, policy=policy,
        )
        gamma_out[str(g)] = float(r["td_targets"][0])
    out["gamma_sweep"] = gamma_out
    checks["tree_gamma_sweep_zero_and_monotone"] = bool(
        _close(gamma_out["0.0"], 0.5)
        and gamma_out["0.5"] < gamma_out["0.9"] < gamma_out["1.0"]
    )

    # 8. n_step sweep: targets change with the backup horizon.
    nstep_out = {}
    for n in (1, 2, 3, 5):
        r = _tree(
            **traj, n_states=2, n_actions=2, n_step=n, gamma=0.9,
            learning_rate=0.0, q_initial=q_init, policy=policy,
        )
        nstep_out[str(n)] = float(r["td_targets"][0])
    out["n_step_sweep"] = nstep_out
    # Horizon changes the target until the window reaches the terminal event
    # inside this trajectory; beyond that the target saturates.
    checks["tree_n_step_sweep_differs"] = bool(
        not _close(nstep_out["1"], nstep_out["2"])
        and not _close(nstep_out["2"], nstep_out["3"])
        and _close(nstep_out["3"], nstep_out["5"])
    )

    # 9. Terminal truncation inside a window and leaf expected value at a
    # non-terminal list end.
    terminal = _tree(
        [10.0, 20.0, 30.0], [0, 1, 0], [0, 0, 0], [1.0, 2.0, 5.0],
        [1, None, None], n_states=2, n_actions=2, n_step=3, gamma=0.5,
        learning_rate=0.0, q_initial=0.0,
    )
    out["terminal_truncation"] = _q_summary(terminal)
    checks["tree_terminal_truncates_window"] = bool(
        _close(terminal["td_targets"], [1.5, 2.0, 5.0])
    )
    tail = _tree(
        [10.0, 20.0], [0, 1], [0, 1], [1.0, 0.5], [1, 1],
        n_states=2, n_actions=2, n_step=5, gamma=0.5, learning_rate=0.0,
        q_initial=[[0.1, 0.2], [2.0, 4.0]],
        policy=[[0.5, 0.5], [0.25, 0.75]],
    )
    out["list_tail"] = _q_summary(tail)
    leaf = 0.25 * 2.0 + 0.75 * 4.0
    g1 = 0.5 + 0.5 * leaf
    checks["tree_list_tail_leaf_expectation"] = bool(
        _close(tail["expected_next_values"][1], leaf)
        and _close(tail["td_targets"][0], 1.0 + 0.5 * (leaf + 0.75 * (g1 - 4.0)))
    )

    # 10. Step-level dopamine: two events in the same step are summed.
    step_sig = _tree(
        [50.0, 50.0, 100.0], [0, 0, 0], [0, 0, 0],
        [0.02, -0.01, 0.03], [None, None, None],
        n_states=1, n_actions=1, duration=150.0, dt=0.1,
        gamma=0.9, learning_rate=0.1,
    )
    out["step_sum"] = _q_summary(step_sig)
    checks["tree_step_deltas_summed"] = bool(
        _close(
            step_sig["dopamine_deltas"][500],
            step_sig["deltas"][0] + step_sig["deltas"][1],
        )
        and _close(step_sig["dopamine_deltas"][1000], step_sig["deltas"][2])
        and np.count_nonzero(step_sig["dopamine_deltas"]) == 2
    )

    # 11. Integration: zero reward gates all plasticity.
    zero_sig = _tree(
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
    checks["tree_zero_delta_gates_plasticity"] = bool(
        np.count_nonzero(zero_sig["dopamine_deltas"]) == 0
        and zero_result["weight_updates"] == 0
        and _close(zero_result["weights"], zero_result["initial_weights"])
    )

    # 12. Positive vs negative delta on the dense network.
    pos_sig = _tree(
        [50.0], [0], [0], [0.02], [None], n_states=1, n_actions=1,
        duration=150.0, dt=0.1, gamma=0.9, learning_rate=0.1,
    )
    neg_sig = _tree(
        [50.0], [0], [0], [-0.02], [None], n_states=1, n_actions=1,
        duration=150.0, dt=0.1, gamma=0.9, learning_rate=0.1,
    )
    pos = _run_network(pos_sig)
    neg = _run_network(neg_sig)
    out["positive"] = _meta(pos)
    out["negative"] = _meta(neg)
    out["positive"]["weight_delta_sum"] = float(np.sum(_to_dense(pos["weight_delta"])))
    out["negative"]["weight_delta_sum"] = float(np.sum(_to_dense(neg["weight_delta"])))
    checks["tree_positive_reward_drives_updates"] = bool(
        pos["weight_updates"] > 0
        and np.any(_to_dense(pos["weight_delta"]) > 0.0)
    )
    checks["tree_negative_reward_drives_ltd"] = bool(
        neg["weight_updates"] > 0
        and np.any(_to_dense(neg["weight_delta"]) < 0.0)
    )
    checks["tree_positive_negative_updates_equal_count"] = bool(
        pos["weight_updates"] == neg["weight_updates"]
    )

    # 13. Mirror ±delta on a small core network with symmetric bounds sums
    # to 0 (spike trains stay identical over this 120 ms window).
    base = _sample_network_weights(
        N_EXC, N_INH, CONFIG["p_connect"], 0.1, 0.5, CONFIG["seed"],
        sparse_weights=False,
    )
    mirror_base = _sample_network_weights(
        20, 5, 0.2, 0.1, 0.5, 3, sparse_weights=False
    )

    def _mirror_signal(reward):
        return _tree(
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
    checks["tree_negative_delta_mirrors_positive"] = bool(
        pos_core["weight_updates"] == neg_core["weight_updates"]
        and abs(mirror_sum) < 1e-12
        and np.array_equal(pos_core["spike_neurons"], neg_core["spike_neurons"])
    )

    # 14. Dense vs CSR core equivalence and triplet mode.
    dense_csr_sig = _tree(
        [30.0, 70.0], [0, 0], [0, 1], [0.02, 0.0], [None, None],
        n_states=1, n_actions=2, duration=150.0, dt=0.1,
        n_step=2, gamma=0.9, learning_rate=0.1,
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
    checks["tree_dense_csr_core_equivalent"] = bool(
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
    checks["tree_triplet_dense_csr_equivalent"] = bool(
        triplet_dense["weight_updates"] > 0
        and out["triplet_mode"]["weights_allclose"]
    )

    # 15. Wrappers: dense wrapper matches core; sparse and conductance
    # wrappers accept the signal.
    wrapper = simulate_lif_network_stdp(
        **CONFIG, dopamine_deltas=dense_csr_sig["dopamine_deltas"]
    )
    out["wrapper"] = dict(
        weight_updates=int(wrapper["weight_updates"]),
        matches_core=_close(_to_dense(wrapper["weights"]), _to_dense(dense["weights"])),
    )
    checks["tree_wrapper_matches_core"] = bool(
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
    checks["tree_sparse_wrapper_accepts_deltas"] = bool(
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
    checks["tree_conductance_wrapper_accepts_deltas"] = bool(
        out["conductance_wrapper"]["weight_updates"] > 0
        and out["conductance_wrapper"]["conductance_mean_after_uS"]
        != out["conductance_wrapper"]["conductance_mean_before_uS"]
    )

    # 16. Consistency with Expected SARSA(lambda=0) signal.
    esl = expected_sarsa_lambda_rpe(
        **traj, n_states=2, n_actions=2, duration=300.0, dt=0.1, lamda=0.0,
        gamma=0.9, learning_rate=0.1, q_initial=q_init, policy=policy,
    )
    out["esl_consistency"] = dict(
        deltas_match=_close(tree1["deltas"], esl["deltas"]),
        q_table_match=_close(tree1["q_table"], esl["q_table"]),
    )
    checks["tree_n_step_one_matches_expected_sarsa_lambda_zero"] = bool(
        out["esl_consistency"]["deltas_match"]
        and out["esl_consistency"]["q_table_match"]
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
