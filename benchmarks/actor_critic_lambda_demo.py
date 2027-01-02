"""Reward-modulated STDP driven by a tabular episodic actor-critic with eligibility traces (Round 44 demo).

The reward signal comes from :func:`spiking_lab.reward.actor_critic_lambda_rpe`,
the eligibility-trace extension of the one-step actor-critic (Sutton & Barto
2018, Section 13.5, boxed "Actor-Critic with Eligibility Traces (episodic)";
the one-step limit ``lamda = 0`` is the boxed "Actor-Critic (episodic)").
Demonstrates:

* hand-derived preference/policy, critic and trace updates;
* ``lamda = 0`` matching the one-step actor-critic, ``actor_lr = 0`` matching
  the tabular TD(lambda) critic, ``gamma = 0`` reducing targets to immediate
  rewards, and ``critic_lr = 0`` leaving values fixed while the policy moves;
* gamma*lamda trace decay, lambda-one trace accumulation, terminal reset and
  episode isolation;
* traces accelerating credit assignment on a two-step chain (lamda > 0
  propagates value to the first state faster than lamda = 0);
* contextual bandit learning where every transition is terminal, so lamda
  leaves the learning curve unchanged;
* trace-modulated dopamine signal and network updates, zero-delta gating,
  positive-reward-driven STDP, dense/CSR equivalence and wrapper agreement.

Writes: benchmarks/results/actor_critic_lambda_demo.json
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
from spiking_lab.reward import actor_critic_lambda_rpe, actor_critic_rpe, td_lambda_rpe  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "actor_critic_lambda_demo.json"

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


def _acl(
    event_times, states, actions, rewards, next_states,
    n_states=2, n_actions=2, duration=300.0, dt=0.1, **kwargs,
):
    return actor_critic_lambda_rpe(
        event_times, states, actions, rewards, next_states,
        n_states, n_actions, duration, dt, **kwargs,
    )


def _run_bandit(episodes, actor_lr=0.3, critic_lr=0.3, gamma=0.9, lamda=0.9):
    preferences = 0.0
    values = 0.0
    result = None
    for _ in range(episodes):
        times = [50.0, 100.0, 150.0, 200.0]
        states = [0, 0, 1, 1]
        actions = [0, 1, 0, 1]
        rewards = [BANDIT_REWARD[s][a] for s, a in zip(states, actions)]
        result = actor_critic_lambda_rpe(
            times, states, actions, rewards, [None] * 4, 2, 2, 300.0, 0.1,
            gamma=gamma, lamda=lamda, actor_lr=actor_lr, critic_lr=critic_lr,
            value_initial=values, preference_initial=preferences,
        )
        preferences = result["preference_table"]
        values = result["value_table"]
    return result


def _run_chain(episodes, lamda, critic_lr=0.3, gamma=0.9):
    preferences = 0.0
    values = 0.0
    result = None
    for _ in range(episodes):
        result = actor_critic_lambda_rpe(
            [50.0, 100.0], [0, 1], [0, 0], [0.0, 1.0], [1, None],
            2, 2, 300.0, 0.1, gamma=gamma, lamda=lamda, actor_lr=0.0,
            critic_lr=critic_lr, value_initial=values,
            preference_initial=preferences,
        )
        values = result["value_table"]
        preferences = result["preference_table"]
    return result


def main():
    # A. Hand-derived preference/policy, critic and trace updates.
    single = _acl([50.0], [0], [1], [1.0], [None])
    single_ok = bool(
        np.allclose(single["deltas"], [1.0], rtol=0, atol=1e-15)
        and np.allclose(single["value_table"], [0.1, 0.0], rtol=0, atol=1e-15)
        and np.allclose(single["preference_table"], [[-0.05, 0.05], [0.0, 0.0]], rtol=0, atol=1e-15)
        and np.allclose(single["policy_after"][0], _softmax([-0.05, 0.05]), rtol=0, atol=1e-15)
        and np.allclose(single["value_trace_table"], [0.0, 0.0], rtol=0, atol=1e-15)
        and np.allclose(single["actor_trace_table"], [[0.0, 0.0], [0.0, 0.0]], rtol=0, atol=1e-15)
        and single["event_steps"] == [500]
        and single["dopamine_deltas"][500] == 1.0
    )
    three = _acl([50.0], [0], [2], [1.0], [None], n_actions=3, actor_lr=0.3)
    three_ok = bool(
        np.allclose(three["action_probs"], [1.0 / 3.0], rtol=0, atol=1e-15)
        and np.allclose(three["preference_table"][0], [-0.1, -0.1, 0.2], rtol=0, atol=1e-15)
    )
    chain_hand = _acl(
        [50.0, 120.0], [0, 0], [0, 0], [1.0, 0.0], [1, None],
        gamma=0.5, lamda=0.5, actor_lr=0.0, critic_lr=0.2,
    )
    # event 1: delta = 1, V0 = 0.2, trace decays 1 -> 0.25; event 2 terminal:
    # target 0, delta = -0.2, trace 0.25+1 = 1.25, V0 = 0.2 - 0.2*0.2*1.25
    chain_hand_ok = bool(
        np.allclose(chain_hand["deltas"], [1.0, -0.2], rtol=0, atol=1e-15)
        and np.allclose(chain_hand["value_table"], [0.15, 0.0], rtol=0, atol=1e-15)
        and np.allclose(chain_hand["value_trace_table"], [0.0, 0.0], rtol=0, atol=1e-15)
    )

    # B. Limits: lamda = 0 -> one-step actor-critic; actor_lr = 0 -> TD(lambda).
    events = (
        [50.0, 120.0, 200.0], [0, 1, 0], [1, 0, 1],
        [0.02, 0.02, 0.0], [1, 0, None],
    )
    initial = dict(
        gamma=0.9, actor_lr=0.3, critic_lr=0.3,
        value_initial=[0.1, -0.2], preference_initial=[[0.1, 0.0], [0.0, -0.1]],
    )
    one_step = actor_critic_rpe(*events, 2, 2, 300.0, 0.1, **initial)
    zero_lamda = _acl(*events, **dict(initial, lamda=0.0))
    lamda_zero_matches = bool(
        np.allclose(zero_lamda["deltas"], one_step["deltas"], rtol=0, atol=1e-15)
        and np.allclose(zero_lamda["td_targets"], one_step["td_targets"], rtol=0, atol=1e-15)
        and np.allclose(zero_lamda["value_table"], one_step["value_table"], rtol=0, atol=1e-15)
        and np.allclose(zero_lamda["preference_table"], one_step["preference_table"], rtol=0, atol=1e-15)
        and np.allclose(zero_lamda["policy_table"], one_step["policy_table"], rtol=0, atol=1e-15)
        and np.array_equal(zero_lamda["dopamine_deltas"], one_step["dopamine_deltas"])
        and np.allclose(zero_lamda["value_trace_table"], [0.0, 0.0], rtol=0, atol=1e-15)
        and np.allclose(zero_lamda["actor_trace_table"], [[0.0, 0.0], [0.0, 0.0]], rtol=0, atol=1e-15)
    )
    actor0 = _acl(*events, gamma=0.9, lamda=0.8, actor_lr=0.0, critic_lr=0.4,
                   value_initial=[0.1, -0.2])
    td_ref = td_lambda_rpe(
        events[0], events[1], events[3], events[4], 2, 300.0, 0.1,
        gamma=0.9, lamda=0.8, value_lr=0.4, value_initial=[0.1, -0.2],
    )
    actor0_matches_td = bool(
        np.allclose(actor0["deltas"], td_ref["deltas"], rtol=0, atol=1e-15)
        and np.allclose(actor0["td_targets"], td_ref["td_targets"], rtol=0, atol=1e-15)
        and np.allclose(actor0["value_table"], td_ref["value_table"], rtol=0, atol=1e-15)
        and np.array_equal(actor0["dopamine_deltas"], td_ref["dopamine_deltas"])
        and np.allclose(actor0["preference_table"], [[0.0, 0.0], [0.0, 0.0]], rtol=0, atol=1e-15)
    )
    critic0 = _acl(
        [50.0, 120.0], [0, 1], [1, 0], [1.0, 0.25], [None, None],
        actor_lr=0.5, critic_lr=0.0, lamda=0.5,
        value_initial=[0.2, 0.4], preference_initial=[[0.0, 1.0], [0.3, -0.2]],
    )
    critic0_ok = bool(
        np.allclose(critic0["value_table"], [0.2, 0.4], rtol=0, atol=1e-15)
        and np.allclose(critic0["deltas"], [0.8, -0.15], rtol=0, atol=1e-15)
        and np.allclose(
            critic0["preference_table"][0],
            [-0.4 * _softmax([0.0, 1.0])[0], 1.0 + 0.4 * (1.0 - _softmax([0.0, 1.0])[1])],
            rtol=0, atol=1e-15,
        )
    )
    gamma_zero = _acl(
        [50.0, 120.0], [0, 0], [0, 1], [1.0, -0.5], [1, None],
        gamma=0.0, lamda=0.9, actor_lr=0.2, critic_lr=0.2,
    )
    gamma_zero_ok = bool(
        np.allclose(gamma_zero["td_targets"], [1.0, -0.5], rtol=0, atol=1e-15)
        and np.allclose(gamma_zero["deltas"], [1.0, -0.7], rtol=0, atol=1e-15)
    )

    # C. Trace mechanics.
    nonterminal = _acl(
        [50.0], [0], [0], [1.0], [1],
        gamma=0.8, lamda=0.5, actor_lr=0.3, critic_lr=0.4,
    )
    nonterminal_ok = bool(
        np.allclose(nonterminal["value_trace_table"], [0.4, 0.0], rtol=0, atol=1e-15)
        and np.allclose(nonterminal["actor_trace_table"], [[0.2, -0.2], [0.0, 0.0]], rtol=0, atol=1e-15)
        and np.allclose(nonterminal["value_table"], [0.4, 0.0], rtol=0, atol=1e-15)
    )
    accumulate = _acl(
        [10.0, 20.0, 30.0], [0, 0, 0], [0, 0, 0], [0.0, 0.0, 1.0], [0, 0, None],
        gamma=0.5, lamda=1.0, actor_lr=0.0, critic_lr=1.0,
    )
    # traces 1, then 0.5+1=1.5, then 0.75+1=1.75 at the terminal event;
    # V0 = 1.0*1.0*1.75 = 1.75, then the trace resets to zero.
    accumulate_ok = bool(
        np.allclose(accumulate["deltas"], [0.0, 0.0, 1.0], rtol=0, atol=1e-15)
        and np.allclose(accumulate["value_table"], [1.75, 0.0], rtol=0, atol=1e-15)
        and np.allclose(accumulate["value_trace_table"], [0.0, 0.0], rtol=0, atol=1e-15)
    )
    forward = _acl(
        [10.0, 20.0, 30.0], [0, 1, 0], [0, 0, 0], [1.0, 0.0, 2.0], [1, 0, None],
        gamma=0.5, lamda=1.0, actor_lr=0.0, critic_lr=0.0,
    )
    # with a frozen zero critic every delta reduces to the event reward
    forward_ok = bool(
        np.allclose(forward["deltas"], [1.0, 0.0, 2.0], rtol=0, atol=1e-15)
        and np.allclose(forward["value_table"], [0.0, 0.0], rtol=0, atol=1e-15)
    )
    terminal_reset = _acl(
        [10.0, 20.0], [1, 1], [0, 0], [2.0, 0.5], [None, None],
        lamda=0.9, actor_lr=0.2, critic_lr=0.2,
    )
    terminal_reset_ok = bool(
        np.allclose(terminal_reset["deltas"], [2.0, 0.1], rtol=0, atol=1e-15)
        and np.allclose(terminal_reset["values_after"], [0.4, 0.42], rtol=0, atol=1e-15)
        and np.allclose(terminal_reset["value_trace_table"], [0.0, 0.0], rtol=0, atol=1e-15)
        and np.allclose(terminal_reset["actor_trace_table"], [[0.0, 0.0], [0.0, 0.0]], rtol=0, atol=1e-15)
    )

    # D. Contextual bandit: every transition is terminal, so lamda has no effect.
    curve = {}
    for episodes in BANDIT_EPISODES:
        res = _run_bandit(episodes)
        curve[episodes] = {
            "p_s0_action1": float(res["policy_table"][0][1]),
            "p_s1_action0": float(res["policy_table"][1][0]),
            "value_table": [float(v) for v in res["value_table"]],
            "policy_table": res["policy_table"],
            "preference_table": res["preference_table"],
        }
    bandit_converged = bool(
        curve[50]["p_s0_action1"] > 0.75 and curve[50]["p_s1_action0"] > 0.75
        and curve[300]["p_s0_action1"] > 0.95 and curve[300]["p_s1_action0"] > 0.95
    )
    bandit_variants = {}
    identical = True
    for lamda in (0.0, 0.5, 0.9):
        res = _run_bandit(200, lamda=lamda)
        variants = {
            "p_s0_action1": float(res["policy_table"][0][1]),
            "p_s1_action0": float(res["policy_table"][1][0]),
            "deltas": [float(v) for v in res["deltas"]],
            "preference_table": res["preference_table"],
            "policy_table": res["policy_table"],
        }
        bandit_variants[lamda] = variants
        if lamda > 0.0:
            identical = identical and bool(
                np.allclose(variants["preference_table"], bandit_variants[0.0]["preference_table"], rtol=0, atol=1e-15)
                and np.allclose(variants["deltas"], bandit_variants[0.0]["deltas"], rtol=0, atol=1e-15)
            )
    bandit_lamda_invariant = bool(
        identical and curve[200]["p_s0_action1"] > curve[1]["p_s0_action1"]
    )

    # E. Two-step chain: traces accelerate credit assignment to the first state.
    chain_sweep = {}
    for lamda in (0.0, 0.5, 0.9, 1.0):
        res = _run_chain(10, lamda=lamda)
        chain_sweep[lamda] = {
            "value_state0": float(res["value_table"][0]),
            "value_state1": float(res["value_table"][1]),
            "last_deltas": [float(v) for v in res["deltas"]],
        }
    chain_trace_credit = bool(
        chain_sweep[0.9]["value_state0"] > chain_sweep[0.0]["value_state0"] + 1e-3
        and chain_sweep[1.0]["value_state0"] > chain_sweep[0.0]["value_state0"] + 1e-3
        and chain_sweep[0.5]["value_state0"] >= chain_sweep[0.0]["value_state0"]
    )

    # F. Trace-modulated dopamine signal and network updates.
    def _signal(lamda):
        return _acl(
            [30.0, 60.0, 90.0], [0, 0, 0], [0, 0, 0],
            [0.02, 0.02, 0.0], [0, 0, None],
            gamma=0.9, lamda=lamda, actor_lr=0.0, critic_lr=0.1, duration=120.0, dt=0.1,
        )

    sig0 = _signal(0.0)
    sig9 = _signal(0.9)
    signal_trace_effect = bool(
        not np.allclose(sig0["dopamine_deltas"], sig9["dopamine_deltas"])
        and abs(float(sig9["dopamine_deltas"][900])) > abs(float(sig0["dopamine_deltas"][900]))
    )
    base = _sample_network_weights(20, 5, 0.2, 0.1, 0.5, 3, sparse_weights=False)
    net0 = _simulate_stdp_dynamics(base.copy(), **dict(CORE_COMMON, dopamine_deltas=sig0["dopamine_deltas"]))
    net9 = _simulate_stdp_dynamics(base.copy(), **dict(CORE_COMMON, dopamine_deltas=sig9["dopamine_deltas"]))
    network_trace_effect = bool(
        net0["weight_updates"] > 0 and net9["weight_updates"] > 0
        and not np.allclose(
            _to_dense(net0["weights"]), _to_dense(net9["weights"]), rtol=1e-12, atol=1e-12
        )
    )

    # G. Gating, positive reward, and actor_lr independence.
    zero_signal = _acl(
        [50.0], [0], [0], [0.0], [None],
        actor_lr=0.9, critic_lr=0.9, lamda=0.9, duration=120.0, dt=0.1,
    )
    zero_gate = _simulate_stdp_dynamics(
        base.copy(), **dict(CORE_COMMON, dopamine_deltas=zero_signal["dopamine_deltas"])
    )
    plain = _simulate_stdp_dynamics(base.copy(), **CORE_COMMON)
    zero_gate = {
        "td_delta": float(zero_signal["deltas"][0]),
        "weight_updates": int(zero_gate["weight_updates"]),
        "weights_equal_initial": bool(
            np.allclose(_to_dense(zero_gate["weights"]), _to_dense(base), rtol=1e-12, atol=1e-12)
        ),
        "plain_st_stdp_weight_updates": int(plain["weight_updates"]),
        "plain_max_abs_delta": float(np.max(np.abs(_to_dense(plain["weight_delta"])))),
    }
    zero_gate_ok = bool(
        zero_gate["td_delta"] == 0.0 and zero_gate["weight_updates"] == 0
        and zero_gate["weights_equal_initial"]
        and zero_gate["plain_st_stdp_weight_updates"] > 0
    )
    positive_signal = _acl(
        [50.0], [0], [0], [0.02], [None], actor_lr=0.0, critic_lr=0.0, lamda=0.9,
    )
    positive_run = simulate_lif_network_stdp(**CONFIG, dopamine_deltas=positive_signal["dopamine_deltas"])
    positive_metrics = _metrics(positive_run)
    positive_ok = bool(
        positive_signal["dopamine_deltas"][500] == 0.02
        and positive_run["weight_updates"] > 0
        and np.any(_to_dense(positive_run["weight_delta"]) != 0.0)
        and positive_metrics["all_finite"]
    )
    trained = _acl([50.0], [0], [0], [0.02], [None], actor_lr=0.9, critic_lr=0.0, lamda=0.9)
    untrained = _acl([50.0], [0], [0], [0.02], [None], actor_lr=0.0, critic_lr=0.0, lamda=0.9)
    trained_run = simulate_lif_network_stdp(**CONFIG, dopamine_deltas=trained["dopamine_deltas"])
    untrained_run = simulate_lif_network_stdp(**CONFIG, dopamine_deltas=untrained["dopamine_deltas"])
    actor_independent = bool(
        np.array_equal(trained["dopamine_deltas"], untrained["dopamine_deltas"])
        and trained_run["weight_updates"] == untrained_run["weight_updates"]
        and np.allclose(_to_dense(trained_run["weights"]), _to_dense(untrained_run["weights"]), rtol=1e-12, atol=1e-12)
    )

    # H. Shared-core dense / CSR equivalence with a trace-modulated signal.
    signal = _acl(
        [30.0, 70.0, 100.0], [0, 1, 0], [0, 1, 1], [0.02, 0.0, 0.0], [1, 0, None],
        gamma=0.9, lamda=0.9, actor_lr=0.1, critic_lr=0.1, duration=120.0, dt=0.1,
    )
    core_kwargs = dict(CORE_COMMON, dopamine_deltas=signal["dopamine_deltas"])
    core_dense = _simulate_stdp_dynamics(base.copy(), **core_kwargs)
    core_csr = _simulate_stdp_dynamics(sparse.csr_matrix(base.copy()), **core_kwargs)
    dense_csr = {
        "weight_updates_dense": int(core_dense["weight_updates"]),
        "weight_updates_csr": int(core_csr["weight_updates"]),
        "weights_allclose": bool(
            np.allclose(_to_dense(core_dense["weights"]), _to_dense(core_csr["weights"]), rtol=1e-12, atol=1e-12)
        ),
        "weight_delta_allclose": bool(
            np.allclose(_to_dense(core_dense["weight_delta"]), _to_dense(core_csr["weight_delta"]), rtol=1e-12, atol=1e-12)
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
    wrapper_run = simulate_lif_network_stdp(**SMALL, dopamine_deltas=signal["dopamine_deltas"])
    wrapper_matches_core = bool(
        np.allclose(_to_dense(core_dense["weights"]), _to_dense(wrapper_run["weights"]), rtol=1e-12, atol=1e-12)
    )
    initial_sparse = core_csr["initial_weights"]
    final_sparse = core_csr["weights"]
    csr_structure = {
        "is_csr": bool(sparse.isspmatrix_csr(final_sparse)),
        "nnz": int(final_sparse.nnz),
        "nnz_preserved": int(final_sparse.nnz) == int(initial_sparse.nnz),
        "indptr_preserved": bool(np.array_equal(initial_sparse.indptr, final_sparse.indptr)),
        "indices_preserved": bool(np.array_equal(initial_sparse.indices, final_sparse.indices)),
    }
    csr_ok = bool(
        csr_structure["is_csr"] and csr_structure["nnz_preserved"]
        and csr_structure["indptr_preserved"] and csr_structure["indices_preserved"]
    )
    finite_ok = bool(positive_metrics["all_finite"] and _metrics(trained_run)["all_finite"])

    checks = {
        "actor_critic_lambda_hand_derived_single_event": single_ok,
        "actor_critic_lambda_hand_derived_three_actions": three_ok,
        "actor_critic_lambda_hand_derived_two_event_chain": chain_hand_ok,
        "actor_critic_lambda_zero_matches_one_step": lamda_zero_matches,
        "actor_critic_lambda_actor_lr_zero_matches_td_lambda": actor0_matches_td,
        "actor_critic_lambda_critic_lr_zero_keeps_values": critic0_ok,
        "actor_critic_lambda_gamma_zero_uses_immediate_reward": gamma_zero_ok,
        "actor_critic_lambda_nonterminal_decays_traces": nonterminal_ok,
        "actor_critic_lambda_one_accumulates_traces": accumulate_ok,
        "actor_critic_lambda_frozen_zero_critic_uses_raw_rewards": forward_ok,
        "actor_critic_lambda_terminal_resets_traces": terminal_reset_ok,
        "actor_critic_lambda_bandit_converges": bandit_converged,
        "actor_critic_lambda_bandit_lamda_invariant": bandit_lamda_invariant,
        "actor_critic_lambda_traces_accelerate_credit": chain_trace_credit,
        "actor_critic_lambda_trace_changes_dopamine_signal": signal_trace_effect,
        "actor_critic_lambda_trace_changes_network_updates": network_trace_effect,
        "actor_critic_lambda_zero_delta_gates_all_plasticity": zero_gate_ok,
        "actor_critic_lambda_positive_reward_drives_updates": positive_ok,
        "actor_critic_lambda_actor_lr_does_not_change_network_deltas": actor_independent,
        "actor_critic_lambda_dense_csr_core_equivalent": dense_csr_ok,
        "actor_critic_lambda_wrapper_matches_core": wrapper_matches_core,
        "actor_critic_lambda_csr_structure_preserved": csr_ok,
        "actor_critic_lambda_all_metrics_finite": finite_ok,
    }

    payload = {
        "description": (
            "Reward-modulated (three-factor) STDP driven by a tabular episodic "
            "actor-critic with eligibility traces (Round 44). Events carry a "
            "state, a chosen action, a reward and an optional next state. Each "
            "event gates the scalar dopamine signal by the trace-corrected TD "
            "error; the softmax policy and the critic move according to their "
            "eligibility traces, and traces are reset at terminal events."
        ),
        "reference": (
            "Sutton & Barto (2018) Reinforcement Learning: An Introduction, "
            "2nd ed., MIT Press, Section 13.5 (Actor-Critic with Eligibility "
            "Traces (episodic), boxed; one-step limit Section 13.5); Section "
            "13.2 (policy gradient with softmax preferences); Section 12.1 "
            "(TD(lambda) and the forward view); Schultz, Dayan & Montague "
            "(1997); Fremaux & Gerstner (2016) three-factor reward-modulated "
            "STDP."
        ),
        "rule": (
            "pi(a|s) = softmax(theta[s]); e_v[s_k] += 1, e_h[s_k] += "
            "1_{a_k} - pi(.|s_k); delta_k = r_k + gamma*V(s'_k) - V(s_k) "
            "(V(terminal)=0, pre-update values); V(s_k) += critic_lr*delta_k*"
            "e_v[s_k]; theta[s_k] += actor_lr*delta_k*e_h[s_k]; dopamine_deltas"
            "[step_k] += delta_k; terminal: zero traces, else e *= gamma*lamda."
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
                "value_trace_table": [float(v) for v in single["value_trace_table"]],
                "actor_trace_table": single["actor_trace_table"],
            },
            "three_actions": three["preference_table"],
            "two_event_chain": {
                "deltas": [float(v) for v in chain_hand["deltas"]],
                "value_table": [float(v) for v in chain_hand["value_table"]],
                "value_trace_table": [float(v) for v in chain_hand["value_trace_table"]],
            },
        },
        "limits": {
            "lamda_zero_matches_one_step": lamda_zero_matches,
            "actor_lr_zero_deltas": [float(v) for v in actor0["deltas"]],
            "td_lambda_deltas": [float(v) for v in td_ref["deltas"]],
            "actor_lr_zero_value_table": [float(v) for v in actor0["value_table"]],
            "td_lambda_value_table": [float(v) for v in td_ref["value_table"]],
            "critic_lr_zero_value_table": [float(v) for v in critic0["value_table"]],
            "critic_lr_zero_preference_table": critic0["preference_table"],
            "gamma_zero_targets": [float(v) for v in gamma_zero["td_targets"]],
            "gamma_zero_deltas": [float(v) for v in gamma_zero["deltas"]],
        },
        "traces": {
            "nonterminal_value_trace": [float(v) for v in nonterminal["value_trace_table"]],
            "nonterminal_actor_trace": nonterminal["actor_trace_table"],
            "accumulate_deltas": [float(v) for v in accumulate["deltas"]],
            "accumulate_value_table": [float(v) for v in accumulate["value_table"]],
            "frozen_zero_critic_deltas": [float(v) for v in forward["deltas"]],
            "terminal_reset_deltas": [float(v) for v in terminal_reset["deltas"]],
            "terminal_reset_values_after": [float(v) for v in terminal_reset["values_after"]],
        },
        "bandit": {
            "reward_table": BANDIT_REWARD,
            "episodes": BANDIT_EPISODES,
            "actor_lr": 0.3,
            "critic_lr": 0.3,
            "gamma": 0.9,
            "lamda": 0.9,
            "training_curve": curve,
            "lamda_variants": bandit_variants,
            "lamda_invariant": bandit_lamda_invariant,
        },
        "chain": {
            "reward_sequence": [0.0, 1.0],
            "episodes": 10,
            "critic_lr": 0.3,
            "gamma": 0.9,
            "lamda_sweep": chain_sweep,
            "trace_credit": chain_trace_credit,
        },
        "network": {
            "trace_signal_lamda0": [float(v) for v in sig0["dopamine_deltas"] if v != 0.0],
            "trace_signal_lamda09": [float(v) for v in sig9["dopamine_deltas"] if v != 0.0],
            "trace_signal_effect": signal_trace_effect,
            "network_updates_lamda0": int(net0["weight_updates"]),
            "network_updates_lamda09": int(net9["weight_updates"]),
            "network_trace_effect": network_trace_effect,
            "zero_gate": zero_gate,
            "positive_reward_metrics": positive_metrics,
            "positive_dopamine_step": float(positive_signal["dopamine_deltas"][500]),
            "actor_lr_independent": actor_independent,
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
    print("two-event chain deltas/V:", chain_hand["deltas"], chain_hand["value_table"])
    print("lamda=0 matches one-step:", lamda_zero_matches)
    print("actor_lr=0 matches td_lambda:", actor0_matches_td)
    print("nonterminal traces V/H:", nonterminal["value_trace_table"], nonterminal["actor_trace_table"])
    print("accumulate V:", accumulate["value_table"])
    print("bandit good-action probs:", {
        key: (round(entry["p_s0_action1"], 6), round(entry["p_s1_action0"], 6))
        for key, entry in curve.items()
    })
    print("bandit lamda invariant:", bandit_lamda_invariant)
    print("chain value_state0 sweep:", {k: round(v["value_state0"], 6) for k, v in chain_sweep.items()})
    print("trace signal effect:", signal_trace_effect)
    print("network updates lamda0/09:", int(net0["weight_updates"]), int(net9["weight_updates"]))
    print("zero gate:", zero_gate)
    print("positive metrics:", positive_metrics)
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
