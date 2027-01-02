"""Reward-modulated STDP driven by a tabular one-step actor-critic (Round 31 demo).

Runs dense current-based LIF networks (80 excitatory, 20 inhibitory neurons)
with three-factor STDP gated by step-wise signed dopamine increments produced
by the tabular softmax actor-critic :func:`spiking_lab.reward.actor_critic_rpe`
(Sutton & Barto 2018, Section 13.5). Demonstrates:

* hand-derived preference/policy and critic updates;
* actor_lr = 0 reproducing the tabular TD(0) critic exactly, critic_lr = 0
  keeping values fixed while the policy moves, and both rates zero reducing
  deltas to immediate errors;
* terminal vs non-terminal bootstrapping and pre-update value semantics;
* contextual bandit learning (good action probability rises from 0.5 to
  ~1.0) with actor/critic learning-rate sweeps;
* positive/negative reward moving the chosen action probability up/down;
* zero-delta gating, positive-reward-driven STDP updates, actor_lr not
  affecting the applied dopamine, and positive/negative delta mirroring;
* shared-core dense/CSR equivalence, wrapper-vs-core agreement and CSR
  structure preservation.

Writes: benchmarks/results/actor_critic_rpe_demo.json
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
from spiking_lab.plasticity import _simulate_stdp_dynamics, simulate_lif_network_stdp  # noqa: E402
from spiking_lab.reward import actor_critic_rpe, td0_rpe  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "actor_critic_rpe_demo.json"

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
SMALL = dict(n_exc=20, n_inh=5, p_connect=0.2, duration=120.0, dt=0.1, seed=3)
CORE_COMMON = dict(
    n_exc=20, n_inh=5, i_bg=1.2, duration=120.0, dt=0.1,
    tau_m=20.0, tau_syn=5.0, v_rest=-65.0, v_reset=-70.0, v_th=-55.0,
    r_m=10.0, t_ref=2.0, a_plus=0.01, a_minus=0.0105,
    tau_plus=20.0, tau_minus=20.0, w_min=0.0, w_max=1.0,
    dopamine_baseline=0.0, dopamine_tau=200.0, eligibility_tau=1000.0,
)

BANDIT_REWARD = [[0.0, 1.0], [1.0, 0.0]]
BANDIT_EPISODES = [1, 2, 5, 10, 20, 50, 100, 200, 300]


def _to_dense(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def _softmax(values):
    values = np.asarray(values, dtype=float)
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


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
        "ee_signed_sum": float(np.sum(ee_delta)),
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


def _ac(
    event_times, states, actions, rewards, next_states,
    n_states=2, n_actions=2, duration=300.0, dt=0.1, **kwargs,
):
    return actor_critic_rpe(
        event_times, states, actions, rewards, next_states,
        n_states, n_actions, duration, dt, **kwargs,
    )


def _run_bandit(episodes, actor_lr=0.3, critic_lr=0.3, gamma=0.9):
    preferences = 0.0
    values = 0.0
    result = None
    for _ in range(episodes):
        times = [50.0, 100.0, 150.0, 200.0]
        states = [0, 0, 1, 1]
        actions = [0, 1, 0, 1]
        rewards = [BANDIT_REWARD[s][a] for s, a in zip(states, actions)]
        result = actor_critic_rpe(
            times, states, actions, rewards, [None] * 4, 2, 2, 300.0, 0.1,
            gamma=gamma, actor_lr=actor_lr, critic_lr=critic_lr,
            value_initial=values, preference_initial=preferences,
        )
        preferences = result["preference_table"]
        values = result["value_table"]
    return result


def main():
    # A. Hand-derived preference / policy and critic updates.
    single = _ac([50.0], [0], [1], [1.0], [None])
    single_ok = bool(
        np.allclose(single["deltas"], [1.0], rtol=0, atol=1e-15)
        and np.allclose(single["value_table"], [0.1, 0.0], rtol=0, atol=1e-15)
        and np.allclose(single["policy_before"][0], [0.5, 0.5], rtol=0, atol=1e-15)
        and np.allclose(single["policy_after"][0], _softmax([-0.05, 0.05]), rtol=0, atol=1e-15)
        and np.allclose(
            single["preference_table"], [[-0.05, 0.05], [0.0, 0.0]], rtol=0, atol=1e-15
        )
        and single["event_steps"] == [500]
        and single["dopamine_deltas"][500] == 1.0
    )
    three = _ac([50.0], [0], [2], [1.0], [None], n_actions=3, actor_lr=0.3)
    three_ok = bool(
        np.allclose(three["action_probs"], [1.0 / 3.0], rtol=0, atol=1e-15)
        and np.allclose(three["preference_table"][0], [-0.1, -0.1, 0.2], rtol=0, atol=1e-15)
    )
    pi0 = _softmax([0.0, 1.0])
    nonzero = _ac(
        [50.0], [0], [0], [1.0], [None], actor_lr=0.5, critic_lr=0.0,
        preference_initial=[[0.0, 1.0], [0.0, 0.0]],
    )
    updated_prefs = [0.5 * (1 - pi0[0]), 1.0 + 0.5 * (0 - pi0[1])]
    nonzero_ok = bool(
        np.allclose(nonzero["policy_before"][0], pi0, rtol=0, atol=1e-15)
        and np.allclose(
            nonzero["policy_after"][0], _softmax(updated_prefs), rtol=0, atol=1e-15
        )
        and np.allclose(nonzero["policy_table"][1], [0.5, 0.5], rtol=0, atol=1e-15)
    )

    # B. Learning-rate limits and TD(0) equivalence.
    events = (
        [50.0, 120.0, 200.0], [0, 1, 0], [1, 0, 1],
        [0.02, 0.02, 0.0], [1, 0, None],
    )
    ac_actor0 = _ac(*events, actor_lr=0.0, critic_lr=0.5, gamma=0.9)
    td0_ref = td0_rpe(events[0], events[1], events[3], events[4], 2, 300.0, 0.1,
                      gamma=0.9, value_lr=0.5)
    actor0_matches_td0 = bool(
        np.allclose(ac_actor0["deltas"], td0_ref["deltas"], rtol=0, atol=1e-15)
        and np.allclose(ac_actor0["td_targets"], td0_ref["td_targets"], rtol=0, atol=1e-15)
        and np.allclose(ac_actor0["value_table"], td0_ref["value_table"], rtol=0, atol=1e-15)
        and np.array_equal(ac_actor0["dopamine_deltas"], td0_ref["dopamine_deltas"])
    )
    actor0_policy = bool(
        np.allclose(ac_actor0["preference_table"], [[0.0, 0.0], [0.0, 0.0]],
                    rtol=0, atol=1e-15)
    )
    critic0 = _ac(
        [50.0, 120.0], [0, 1], [1, 0], [1.0, 0.25], [None, None],
        actor_lr=0.5, critic_lr=0.0, value_initial=[0.2, 0.4],
        preference_initial=[[0.0, 1.0], [0.3, -0.2]],
    )
    critic0_ok = bool(
        np.allclose(critic0["value_table"], [0.2, 0.4], rtol=0, atol=1e-15)
        and np.allclose(critic0["deltas"], [0.8, -0.15], rtol=0, atol=1e-15)
        and not np.allclose(
            critic0["policy_table"][0], _softmax([0.0, 1.0]), rtol=0, atol=1e-6
        )
    )
    zero_both = _ac(
        [50.0, 120.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
        actor_lr=0.0, critic_lr=0.0, gamma=0.9, value_initial=[0.5, 0.2],
    )
    zero_both_ok = bool(
        np.allclose(zero_both["deltas"], [-0.32, 0.8], rtol=0, atol=1e-15)
        and np.allclose(zero_both["td_targets"], [0.18, 1.0], rtol=0, atol=1e-15)
        and np.allclose(zero_both["value_table"], [0.5, 0.2], rtol=0, atol=1e-15)
    )
    terminal = _ac([50.0], [0], [0], [1.0], [None],
                   actor_lr=0.0, critic_lr=0.1, value_initial=[0.5, 0.2])
    bootstrap = _ac([50.0], [0], [0], [1.0], [1],
                    actor_lr=0.0, critic_lr=0.1, value_initial=[0.5, 0.2])
    terminal_ok = bool(
        np.allclose(terminal["td_targets"], [1.0], rtol=0, atol=1e-15)
        and np.allclose(terminal["deltas"], [0.5], rtol=0, atol=1e-15)
    )
    bootstrap_ok = bool(
        np.allclose(bootstrap["td_targets"], [1.18], rtol=0, atol=1e-15)
        and np.allclose(bootstrap["deltas"], [0.68], rtol=0, atol=1e-15)
        and np.allclose(bootstrap["value_table"], [0.568, 0.2], rtol=0, atol=1e-15)
    )
    pre_update = _ac(
        [50.0, 100.0], [0, 0], [0, 0], [1.0, 0.0], [0, 1],
        actor_lr=0.0, critic_lr=0.1,
    )
    pre_update_ok = bool(
        np.allclose(pre_update["deltas"], [1.0, -0.1], rtol=0, atol=1e-12)
        and np.allclose(pre_update["values_before"], [0.0, 0.1], rtol=0, atol=1e-12)
        and np.allclose(pre_update["value_table"], [0.09, 0.0], rtol=0, atol=1e-12)
    )
    forward = _ac([50.0, 150.0], [0, 1], [0, 1], [0.0, 1.0], [1, None],
                  actor_lr=0.0, critic_lr=0.5)
    reverse = _ac([50.0, 150.0], [1, 0], [1, 0], [1.0, 0.0], [None, 1],
                  actor_lr=0.0, critic_lr=0.5)
    order_ok = bool(
        np.allclose(forward["deltas"], [0.0, 1.0], rtol=0, atol=1e-15)
        and np.allclose(reverse["deltas"], [1.0, 0.45], rtol=0, atol=1e-15)
        and np.allclose(forward["value_table"], [0.0, 0.5], rtol=0, atol=1e-15)
        and np.allclose(reverse["value_table"], [0.225, 0.5], rtol=0, atol=1e-15)
    )
    lr_table = {
        "actor_lr_0_matches_td0": actor0_matches_td0,
        "actor_lr_0_keeps_policy": actor0_policy,
        "critic_lr_0_keeps_values": critic0_ok,
        "both_rates_zero_uses_immediate_errors": zero_both_ok,
        "terminal_ignores_bootstrap": terminal_ok,
        "nonterminal_bootstraps_value_initial": bootstrap_ok,
        "delta_uses_pre_update_values": pre_update_ok,
        "event_order_matters": order_ok,
    }

    # C. Contextual bandit learning, sweeps.
    curve = {}
    for episodes in BANDIT_EPISODES:
        result = _run_bandit(episodes)
        curve[str(episodes)] = {
            "policy_table": result["policy_table"],
            "value_table": result["value_table"],
            "p_s0_action1": result["policy_table"][0][1],
            "p_s1_action0": result["policy_table"][1][0],
        }
    final = curve["300"]
    bandit_converged = bool(
        final["p_s0_action1"] > 0.95 and final["p_s1_action0"] > 0.95
    )
    bandit_rises = bool(
        curve["10"]["p_s0_action1"] > 0.9
        and final["p_s0_action1"] > curve["1"]["p_s0_action1"]
        and final["p_s1_action0"] > curve["1"]["p_s1_action0"]
    )
    actor_sweep = {}
    for actor_lr in (0.05, 0.1, 0.3, 0.5):
        result = _run_bandit(300, actor_lr=actor_lr)
        actor_sweep[str(actor_lr)] = {
            "p_s0_action1": result["policy_table"][0][1],
            "p_s1_action0": result["policy_table"][1][0],
        }
    critic_sweep = {}
    for critic_lr in (0.05, 0.1, 0.3, 0.5):
        result = _run_bandit(300, critic_lr=critic_lr)
        critic_sweep[str(critic_lr)] = {
            "p_s0_action1": result["policy_table"][0][1],
            "p_s1_action0": result["policy_table"][1][0],
        }
    actor_sweep_ok = all(
        entry["p_s0_action1"] > 0.9 and entry["p_s1_action0"] > 0.9
        for entry in actor_sweep.values()
    )
    critic_sweep_ok = all(
        entry["p_s0_action1"] > 0.9 and entry["p_s1_action0"] > 0.9
        for entry in critic_sweep.values()
    )
    pos_move = _ac([50.0], [0], [1], [1.0], [None], actor_lr=0.5, critic_lr=0.0)
    neg_move = _ac([50.0], [0], [1], [-1.0], [None], actor_lr=0.5, critic_lr=0.0)
    move_ok = bool(
        pos_move["policy_after"][0][1] > pos_move["policy_before"][0][1]
        and neg_move["policy_after"][0][1] < neg_move["policy_before"][0][1]
    )

    # D. Dopamine deltas driving the spiking STDP simulator.
    zero_signal = _ac(
        [50.0, 120.0], [0, 0], [0, 1], [0.0, 0.0], [None, None],
        actor_lr=0.5, critic_lr=0.5,
    )
    zero_run = simulate_lif_network_stdp(
        **CONFIG, dopamine_deltas=zero_signal["dopamine_deltas"]
    )
    plain_run = simulate_lif_network_stdp(**CONFIG)
    zero_gate = {
        "deltas": [float(v) for v in zero_signal["deltas"]],
        "dopamine_nonzero": int(np.count_nonzero(zero_signal["dopamine_deltas"])),
        "weight_updates": int(zero_run["weight_updates"]),
        "weights_equal_initial": bool(
            np.array_equal(
                _to_dense(zero_run["initial_weights"]), _to_dense(zero_run["weights"])
            )
        ),
        "plain_st_stdp_weight_updates": int(plain_run["weight_updates"]),
        "plain_max_abs_delta": float(np.max(np.abs(_to_dense(plain_run["weight_delta"])))),
    }
    zero_gate_ok = bool(
        zero_gate["weight_updates"] == 0
        and zero_gate["weights_equal_initial"]
        and zero_gate["plain_st_stdp_weight_updates"] > 0
    )

    positive_signal = _ac(
        [50.0], [0], [0], [0.02], [None], actor_lr=0.1, critic_lr=0.0,
    )
    positive_run = simulate_lif_network_stdp(
        **CONFIG, dopamine_deltas=positive_signal["dopamine_deltas"]
    )
    positive_metrics = _metrics(positive_run)
    positive_ok = bool(
        positive_signal["dopamine_deltas"][500] == 0.02
        and positive_run["weight_updates"] > 0
        and np.any(_to_dense(positive_run["weight_delta"]) != 0.0)
        and positive_metrics["all_finite"]
    )

    trained = _ac([50.0], [0], [0], [0.02], [None], actor_lr=0.9, critic_lr=0.0)
    untrained = _ac([50.0], [0], [0], [0.02], [None], actor_lr=0.0, critic_lr=0.0)
    trained_run = simulate_lif_network_stdp(
        **CONFIG, dopamine_deltas=trained["dopamine_deltas"]
    )
    untrained_run = simulate_lif_network_stdp(
        **CONFIG, dopamine_deltas=untrained["dopamine_deltas"]
    )
    actor_independent = bool(
        np.array_equal(trained["dopamine_deltas"], untrained["dopamine_deltas"])
        and trained_run["weight_updates"] == untrained_run["weight_updates"]
        and np.allclose(
            _to_dense(trained_run["weights"]), _to_dense(untrained_run["weights"]),
            rtol=1e-12, atol=1e-12,
        )
    )

    # Positive / negative delta mirroring on a shared symmetric-bounded core.
    base = _sample_network_weights(20, 5, 0.2, 0.1, 0.5, 3, sparse_weights=False)
    def _mirror_signal(reward):
        return _ac(
            [30.0], [0], [0], [reward], [None],
            actor_lr=0.0, critic_lr=0.0, duration=120.0, dt=0.1,
        )["dopamine_deltas"]

    mirror_kwargs = dict(CORE_COMMON, w_min=-5.0, w_max=5.0)
    pos_mirror = _simulate_stdp_dynamics(
        base.copy(), **dict(mirror_kwargs, dopamine_deltas=_mirror_signal(0.02))
    )
    neg_mirror = _simulate_stdp_dynamics(
        base.copy(), **dict(mirror_kwargs, dopamine_deltas=_mirror_signal(-0.02))
    )
    mirror = {
        "weight_updates_pos": int(pos_mirror["weight_updates"]),
        "weight_updates_neg": int(neg_mirror["weight_updates"]),
        "pos_sum": float(np.sum(_to_dense(pos_mirror["weight_delta"]))),
        "neg_sum": float(np.sum(_to_dense(neg_mirror["weight_delta"]))),
        "sum_allclose_zero": bool(
            abs(float(np.sum(_to_dense(pos_mirror["weight_delta"])))
                + float(np.sum(_to_dense(neg_mirror["weight_delta"])))) <= 1e-12
        ),
        "spike_neurons_equal": bool(
            np.array_equal(pos_mirror["spike_neurons"], neg_mirror["spike_neurons"])
        ),
    }
    mirror_ok = bool(
        mirror["weight_updates_pos"] == mirror["weight_updates_neg"] > 0
        and mirror["sum_allclose_zero"]
        and mirror["spike_neurons_equal"]
    )

    # E. Shared-core dense / CSR equivalence with actor-critic deltas.
    signal = _ac(
        [30.0, 70.0], [0, 0], [0, 1], [0.02, 0.0], [None, None],
        actor_lr=0.1, critic_lr=0.0, duration=120.0, dt=0.1,
    )
    core_kwargs = dict(CORE_COMMON, dopamine_deltas=signal["dopamine_deltas"])
    core_dense = _simulate_stdp_dynamics(base.copy(), **core_kwargs)
    core_csr = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **core_kwargs)
    dense_csr = {
        "weight_updates_dense": int(core_dense["weight_updates"]),
        "weight_updates_csr": int(core_csr["weight_updates"]),
        "weights_allclose": bool(
            np.allclose(
                _to_dense(core_dense["weights"]), _to_dense(core_csr["weights"]),
                rtol=1e-12, atol=1e-12,
            )
        ),
        "weight_delta_allclose": bool(
            np.allclose(
                _to_dense(core_dense["weight_delta"]), _to_dense(core_csr["weight_delta"]),
                rtol=1e-12, atol=1e-12,
            )
        ),
        "spike_neurons_equal": bool(
            np.array_equal(core_dense["spike_neurons"], core_csr["spike_neurons"])
        ),
    }
    dense_csr_ok = bool(
        dense_csr["weight_updates_dense"] > 0
        and dense_csr["weight_updates_dense"] == dense_csr["weight_updates_csr"]
        and dense_csr["weights_allclose"]
        and dense_csr["weight_delta_allclose"]
        and dense_csr["spike_neurons_equal"]
    )
    wrapper_run = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    wrapper_matches_core = bool(
        np.allclose(
            _to_dense(core_dense["weights"]), _to_dense(wrapper_run["weights"]),
            rtol=1e-12, atol=1e-12,
        )
    )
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
    csr_ok = bool(
        csr_structure["is_csr"]
        and csr_structure["nnz_preserved"]
        and csr_structure["indptr_preserved"]
        and csr_structure["indices_preserved"]
    )
    finite_ok = bool(positive_metrics["all_finite"] and _metrics(trained_run)["all_finite"])

    checks = {
        "actor_critic_hand_derived_single_event": single_ok,
        "actor_critic_hand_derived_three_actions": three_ok,
        "actor_critic_hand_derived_nonzero_preferences": nonzero_ok,
        "actor_critic_actor_lr_zero_matches_td0": actor0_matches_td0,
        "actor_critic_actor_lr_zero_keeps_policy": actor0_policy,
        "actor_critic_critic_lr_zero_keeps_values": critic0_ok,
        "actor_critic_both_rates_zero_uses_immediate_errors": zero_both_ok,
        "actor_critic_terminal_ignores_bootstrap": terminal_ok,
        "actor_critic_nonterminal_bootstraps_value_initial": bootstrap_ok,
        "actor_critic_delta_uses_pre_update_values": pre_update_ok,
        "actor_critic_event_order_matters": order_ok,
        "actor_critic_contextual_bandit_converges": bandit_converged,
        "actor_critic_contextual_bandit_good_action_rises": bandit_rises,
        "actor_critic_bandit_actor_lr_sweep_learns": actor_sweep_ok,
        "actor_critic_bandit_critic_lr_sweep_learns": critic_sweep_ok,
        "actor_critic_reward_moves_chosen_action_probability": move_ok,
        "actor_critic_zero_delta_gates_all_plasticity": zero_gate_ok,
        "actor_critic_network_positive_reward_drives_updates": positive_ok,
        "actor_critic_actor_lr_does_not_change_network_deltas": actor_independent,
        "actor_critic_negative_delta_mirrors_positive": mirror_ok,
        "actor_critic_dense_csr_core_equivalent": dense_csr_ok,
        "actor_critic_wrapper_matches_core": wrapper_matches_core,
        "actor_critic_csr_structure_preserved": csr_ok,
        "actor_critic_all_metrics_finite": finite_ok,
    }

    payload = {
        "description": (
            "Reward-modulated (three-factor) STDP driven by a tabular one-step "
            "actor-critic (Round 31). Each event carries a state, a chosen "
            "action and an optional next state. delta = r + gamma*V(s') - V(s) "
            "updates the critic value V(s) <- V(s) + critic_lr*delta, updates "
            "the softmax action preferences theta(s, a) <- theta(s, a) + "
            "actor_lr*delta*(1_a - pi(.|s)) and gates the eligibility trace "
            "through the standard dopamine kernel. With actor_lr = 0 the "
            "deltas reproduce the tabular TD(0) critic; with critic_lr = 0 the "
            "values stay fixed while the policy learns."
        ),
        "reference": (
            "Sutton & Barto (2018) Reinforcement Learning: An Introduction, "
            "2nd ed., MIT Press, Section 13.5 (one-step actor-critic) and "
            "Section 13.2 (policy gradient with softmax preferences); "
            "Section 6.1 (TD(0)); Schultz, Dayan & Montague (1997); "
            "Fremaux & Gerstner (2016) three-factor reward-modulated STDP."
        ),
        "rule": (
            "pi(a|s) = softmax(theta[s]); delta_k = r_k + gamma*V(s'_k) - V(s_k) "
            "(V(terminal)=0, pre-update values); theta[s_k] <- theta[s_k] + "
            "actor_lr*delta_k*(e_{a_k} - pi(.|s_k)); V(s_k) <- V(s_k) + "
            "critic_lr*delta_k; dopamine_deltas[step_k] += delta_k."
        ),
        "config": CONFIG,
        "reward_defaults": REWARD_DEFAULTS,
        "hand": {
            "single_event": {
                "delta": float(single["deltas"][0]),
                "value_table": [float(v) for v in single["value_table"]],
                "policy_before": single["policy_before"][0],
                "policy_after": single["policy_after"][0],
                "preference_table": single["preference_table"],
                "action_probs": [float(v) for v in single["action_probs"]],
            },
            "three_actions": three["preference_table"],
            "nonzero_preferences": nonzero["policy_table"],
        },
        "learning_rate_limits": {
            "actor_lr_0_deltas": [float(v) for v in ac_actor0["deltas"]],
            "td0_deltas": [float(v) for v in td0_ref["deltas"]],
            "actor_lr_0_value_table": [float(v) for v in ac_actor0["value_table"]],
            "td0_value_table": [float(v) for v in td0_ref["value_table"]],
            "actor_lr_0_preference_table": ac_actor0["preference_table"],
            "critic_lr_0_value_table": critic0["value_table"],
            "critic_lr_0_policy_table": critic0["policy_table"],
            "both_rates_zero_deltas": [float(v) for v in zero_both["deltas"]],
            "both_rates_zero_td_targets": [float(v) for v in zero_both["td_targets"]],
            "terminal_targets": [float(v) for v in terminal["td_targets"]],
            "nonterminal_targets": [float(v) for v in bootstrap["td_targets"]],
            "pre_update_values_before": [float(v) for v in pre_update["values_before"]],
            "pre_update_value_table": [float(v) for v in pre_update["value_table"]],
            "forward_deltas": [float(v) for v in forward["deltas"]],
            "reverse_deltas": [float(v) for v in reverse["deltas"]],
            "forward_value_table": [float(v) for v in forward["value_table"]],
            "reverse_value_table": [float(v) for v in reverse["value_table"]],
        },
        "bandit": {
            "reward_table": BANDIT_REWARD,
            "episodes": BANDIT_EPISODES,
            "actor_lr": 0.3,
            "critic_lr": 0.3,
            "gamma": 0.9,
            "training_curve": curve,
            "actor_lr_sweep": actor_sweep,
            "critic_lr_sweep": critic_sweep,
            "positive_move": {
                "before": pos_move["policy_before"][0],
                "after": pos_move["policy_after"][0],
            },
            "negative_move": {
                "before": neg_move["policy_before"][0],
                "after": neg_move["policy_after"][0],
            },
        },
        "network": {
            "zero_gate": zero_gate,
            "positive_reward_metrics": positive_metrics,
            "positive_dopamine_step": float(positive_signal["dopamine_deltas"][500]),
            "actor_lr_independent": actor_independent,
            "negative_mirror": mirror,
        },
        "dense_csr": dense_csr,
        "wrapper_matches_core": wrapper_matches_core,
        "csr_structure": csr_structure,
        "checks": checks,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("single delta:", single["deltas"], "V:", single["value_table"])
    print("single policy before/after:", single["policy_before"][0], single["policy_after"][0])
    print("three-action prefs:", three["preference_table"])
    print("actor_lr=0 matches td0:", actor0_matches_td0)
    print("bandit good-action probs:", {
        key: (round(entry["p_s0_action1"], 6), round(entry["p_s1_action0"], 6))
        for key, entry in curve.items()
    })
    print("actor sweep:", actor_sweep)
    print("critic sweep:", critic_sweep)
    print("zero gate:", zero_gate)
    print("positive metrics:", positive_metrics)
    print("mirror:", mirror)
    print("dense/csr:", dense_csr)
    print("csr structure:", csr_structure)
    for key, value in checks.items():
        print(f"  [{'PASS' if value else 'FAIL'}] {key}")
    failed = [key for key, value in checks.items() if not value]
    print(f"checks: {len(checks) - len(failed)}/{len(checks)} true")
    print("saved:", OUT)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
