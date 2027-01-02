"""Reward-modulated STDP driven by a tabular n-step TD critic (Round 30 demo).

Runs dense current-based LIF networks (80 excitatory, 20 inhibitory neurons)
with three-factor STDP gated by step-wise signed dopamine increments produced
by the tabular on-policy n-step critic :func:`spiking_lab.reward.n_step_rpe`.
Demonstrates:

* hand-derived n-step returns on two- and three-event windows, early-terminal
  truncation and list-end bootstrapping;
* n_step = 1 reproducing TD(0) exactly and gamma = 0 reproducing TD(0) for
  every n_step (Rescorla-Wagner limit on shared states);
* convergence of the 4-state chain to the discounted returns for
  n_step = 1, 2, 3, 4, 10 and the first-sweep credit assignment by n;
* n-step deltas driving spike-timing plasticity (single-reward sweep,
  zero-delta gating, n-dependence of network weights);
* dense/CSR equivalence on one shared base matrix (pair and triplet, and the
  conductance-based core), wrapper-vs-core agreement, CSR structure
  preservation and sparse wrappers accepting the deltas.

Writes: benchmarks/results/n_step_rpe_demo.json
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
    _simulate_conductance_stdp_dynamics,
    _simulate_stdp_dynamics,
    simulate_lif_network_conductance_stdp,
    simulate_lif_network_conductance_stdp_sparse,
    simulate_lif_network_stdp,
    simulate_lif_network_stdp_sparse,
)
from spiking_lab.reward import (  # noqa: E402
    n_step_rpe,
    rescorla_wagner_rpe,
    td0_rpe,
)

OUT = ROOT / "benchmarks" / "results" / "n_step_rpe_demo.json"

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
SMALL = dict(n_exc=20, n_inh=5, p_connect=0.2, duration=120.0, dt=0.1, seed=3)

CORE_COMMON = dict(
    n_exc=20, n_inh=5, i_bg=1.2, duration=120.0, dt=0.1,
    tau_m=20.0, tau_syn=5.0, v_rest=-65.0, v_reset=-70.0, v_th=-55.0,
    r_m=10.0, t_ref=2.0, a_plus=0.01, a_minus=0.0105,
    tau_plus=20.0, tau_minus=20.0, w_min=0.0, w_max=1.0,
    dopamine_baseline=0.0, dopamine_tau=200.0, eligibility_tau=1000.0,
)
CONDUCTANCE_COMMON = dict(
    n_exc=20, n_inh=5, i_bg=1.2, duration=120.0, dt=0.1,
    tau_m=20.0, tau_exc=5.0, tau_inh=10.0, v_rest=-65.0, v_reset=-70.0,
    v_th=-55.0, r_m=10.0, t_ref=2.0, e_exc=0.0, e_inh=-80.0,
    a_plus=0.001, a_minus=0.00105, tau_plus=20.0, tau_minus=20.0,
    w_min=0.0, w_max=0.1,
    dopamine_baseline=0.0, dopamine_tau=200.0, eligibility_tau=1000.0,
)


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
        "n_step": int(td["n_step"]),
        "gamma": float(td["gamma"]),
        "value_lr": float(td["value_lr"]),
        "value_initial": td["value_initial"],
    }


def _chain_events():
    return [30.0, 50.0, 70.0, 90.0], [0, 1, 2, 3], [0.0, 0.0, 0.0, 1.0], [1, 2, 3, None]


def _run_chain(episodes, n_step, gamma=CHAIN_GAMMA, value_lr=CHAIN_LR):
    times, states, rewards, next_states = _chain_events()
    table = 0.0
    result = None
    for _ in range(episodes):
        result = n_step_rpe(
            times, states, rewards, next_states, 4, CONFIG["duration"],
            CONFIG["dt"], n_step=n_step, gamma=gamma, value_lr=value_lr,
            value_initial=table,
        )
        table = result["value_table"]
    return result


def main():
    duration = CONFIG["duration"]
    dt = CONFIG["dt"]

    # A. Hand-derived windows.
    hand_two = n_step_rpe(
        [10.0, 20.0], [0, 1], [0.0, 1.0], [1, None], 2, 100.0, 0.1,
        n_step=2, gamma=0.9, value_lr=0.5,
    )
    hand_two_ok = bool(
        np.allclose(hand_two["deltas"], [0.9, 1.0], rtol=0, atol=1e-15)
        and np.allclose(hand_two["value_table"], [0.45, 0.5], rtol=0, atol=1e-15)
    )
    hand_three = n_step_rpe(
        [10.0, 20.0, 30.0, 40.0], [0, 1, 2, 3], [0.0, 0.0, 0.0, 1.0],
        [1, 2, 3, None], 4, 100.0, 0.1, n_step=3, gamma=0.9, value_lr=0.5,
    )
    hand_three_ok = bool(
        np.allclose(hand_three["deltas"], [0.0, 0.81, 0.9, 1.0], rtol=0, atol=1e-15)
        and np.allclose(
            hand_three["value_table"], [0.0, 0.405, 0.45, 0.5], rtol=0, atol=1e-15
        )
    )
    # Early terminal truncation: terminal at event 1 stops the window, no bootstrap.
    early_terminal = n_step_rpe(
        [10.0, 20.0, 30.0], [0, 1, 0], [1.0, 2.0, 5.0], [1, None, None], 2,
        100.0, 0.1, n_step=3, gamma=0.9, value_lr=0.5,
    )
    early_terminal_ok = bool(
        np.allclose(early_terminal["td_targets"], [2.8, 2.0, 5.0], rtol=0, atol=1e-15)
        and np.allclose(early_terminal["deltas"], [2.8, 2.0, 3.6], rtol=0, atol=1e-15)
    )
    # List-end bootstrap: n_step larger than the event list, non-terminal end.
    list_end = n_step_rpe(
        [10.0, 20.0], [0, 1], [1.0, 0.0], [1, 2], 3, 100.0, 0.1,
        n_step=5, gamma=0.9, value_lr=0.5, value_initial=0.4,
    )
    list_end_ok = bool(
        np.allclose(list_end["td_targets"], [1.324, 0.36], rtol=0, atol=1e-15)
        and np.allclose(list_end["deltas"], [0.924, -0.04], rtol=0, atol=1e-15)
        and np.allclose(
            list_end["value_table"], [0.862, 0.38, 0.4], rtol=0, atol=1e-15
        )
    )

    # B. n_step = 1 reproduces TD(0) exactly; gamma = 0 reproduces TD(0) for every n.
    events = (
        [10.0, 30.0, 60.0, 80.0],
        [0, 1, 0, 1],
        [0.02, 0.0, 0.03, -0.01],
        [1, 0, 1, None],
    )
    td0_ref = td0_rpe(*events, 2, 100.0, 0.1, gamma=0.9, value_lr=0.5)
    n1 = n_step_rpe(*events, 2, 100.0, 0.1, n_step=1, gamma=0.9, value_lr=0.5)
    n1_equals_td0 = bool(
        np.allclose(n1["deltas"], td0_ref["deltas"], rtol=0, atol=1e-15)
        and np.allclose(n1["value_table"], td0_ref["value_table"], rtol=0, atol=1e-15)
        and np.array_equal(n1["dopamine_deltas"], td0_ref["dopamine_deltas"])
    )
    td0_g0 = td0_rpe(*events, 2, 100.0, 0.1, gamma=0.0, value_lr=0.5)
    gamma0_ok = True
    for n_step in (1, 2, 3, 5):
        got = n_step_rpe(*events, 2, 100.0, 0.1, n_step=n_step, gamma=0.0, value_lr=0.5)
        gamma0_ok = gamma0_ok and bool(
            np.allclose(got["deltas"], td0_g0["deltas"], rtol=0, atol=1e-15)
            and np.array_equal(got["dopamine_deltas"], td0_g0["dopamine_deltas"])
        )
    rw = rescorla_wagner_rpe([50.0, 120.0], [0.02, 0.0], 150.0, 0.1, value_lr=0.5)
    gamma0_same_state = n_step_rpe(
        [50.0, 120.0], [0, 0], [0.02, 0.0], [None, None], 1, 150.0, 0.1,
        n_step=4, gamma=0.0, value_lr=0.5,
    )
    gamma0_rw_ok = bool(
        np.allclose(gamma0_same_state["deltas"], rw["deltas"], rtol=0, atol=1e-15)
        and np.array_equal(gamma0_same_state["dopamine_deltas"], rw["dopamine_deltas"])
    )

    # C. Convergence of the 4-state chain by n_step, and first-sweep credit assignment.
    convergence = {}
    for n_step in (1, 2, 3, 4, 10):
        result = _run_chain(CHAIN_EPISODES, n_step)
        convergence[str(n_step)] = {
            "value_table": [float(v) for v in result["value_table"]],
            "deltas_first_sweep": [float(v) for v in _run_chain(1, n_step)["deltas"]],
            "value_table_first_sweep": [
                float(v) for v in _run_chain(1, n_step)["value_table"]
            ],
        }
    convergence["true_discounted_returns"] = TRUE_CHAIN
    converged_ok = all(
        np.allclose(entry["value_table"], TRUE_CHAIN, rtol=0, atol=2e-2)
        for key, entry in convergence.items()
        if key != "true_discounted_returns"
    )
    first_sweep = {
        key: entry["value_table_first_sweep"]
        for key, entry in convergence.items()
        if key != "true_discounted_returns"
    }
    first_sweep_ok = bool(
        np.allclose(first_sweep["1"], [0.0, 0.0, 0.0, 0.1], atol=1e-15)
        and np.allclose(first_sweep["2"], [0.0, 0.0, 0.09, 0.1], atol=1e-15)
        and np.allclose(first_sweep["3"], [0.0, 0.081, 0.09, 0.1], atol=1e-15)
        and np.allclose(first_sweep["4"], [0.0729, 0.081, 0.09, 0.1], atol=1e-15)
        and np.allclose(first_sweep["10"], [0.0729, 0.081, 0.09, 0.1], atol=1e-15)
    )
    early_credit = bool(
        first_sweep["3"][1] > first_sweep["1"][1]
        and first_sweep["4"][0] > first_sweep["1"][0]
    )

    # D. Single-reward sweep through the n-step critic into the network.
    sweep_values = [0.0, 0.005, 0.01, 0.02, 0.04]
    single_sweep = {}
    for value in sweep_values:
        td = n_step_rpe(
            [50.0], [0], [value], [None], 1, duration, dt,
            n_step=3, gamma=CHAIN_GAMMA, value_lr=0.5,
        )
        metrics = _metrics(
            simulate_lif_network_stdp(**CONFIG, dopamine_deltas=td["dopamine_deltas"])
        )
        metrics["td_delta"] = float(td["deltas"][0])
        metrics["event_step"] = int(td["event_steps"][0])
        single_sweep[f"{value}"] = metrics
    single_spike_counts = {
        value: single_sweep[f"{value}"]["spikes"] for value in sweep_values
    }
    single_feedback = len(set(single_spike_counts.values())) > 1

    # E. Zero-delta gating.
    zero_td = n_step_rpe(
        [50.0], [0], [0.0], [None], 1, duration, dt,
        n_step=3, gamma=CHAIN_GAMMA, value_lr=0.5,
    )
    zero_run = simulate_lif_network_stdp(**CONFIG, dopamine_deltas=zero_td["dopamine_deltas"])
    plain_run = simulate_lif_network_stdp(**CONFIG)
    zero_gate = {
        "td_delta": float(zero_td["deltas"][0]),
        "weight_updates": int(zero_run["weight_updates"]),
        "weights_equal_initial": bool(
            np.array_equal(
                _to_dense(zero_run["initial_weights"]), _to_dense(zero_run["weights"])
            )
        ),
        "plain_st_stdp_weight_updates": int(plain_run["weight_updates"]),
        "plain_max_abs_delta": float(
            np.max(np.abs(_to_dense(plain_run["weight_delta"])))
        ),
    }

    # F. n-dependence of network weights after the second event of a chain.
    chain3 = ([50.0, 120.0, 200.0], [0, 1, 0], [0.02, 0.02, 0.0], [1, 0, None])
    td_n1 = n_step_rpe(
        *chain3, 2, duration, dt, n_step=1, gamma=CHAIN_GAMMA, value_lr=0.5
    )
    td_n2 = n_step_rpe(
        *chain3, 2, duration, dt, n_step=2, gamma=CHAIN_GAMMA, value_lr=0.5
    )
    n_config = dict(CONFIG, duration=duration, dt=dt)
    run_n1 = simulate_lif_network_stdp(**n_config, dopamine_deltas=td_n1["dopamine_deltas"])
    run_n2 = simulate_lif_network_stdp(**n_config, dopamine_deltas=td_n2["dopamine_deltas"])
    n_dependence = {
        "n1_deltas": [float(v) for v in td_n1["deltas"]],
        "n2_deltas": [float(v) for v in td_n2["deltas"]],
        "n1_weights": _metrics(run_n1) | {"deltas": [float(v) for v in td_n1["deltas"]]},
        "n2_weights": _metrics(run_n2) | {"deltas": [float(v) for v in td_n2["deltas"]]},
        "weights_differ": bool(
            not np.allclose(
                _to_dense(run_n1["weights"]), _to_dense(run_n2["weights"]),
                rtol=0.0, atol=1e-12,
            )
        ),
    }
    n_dependence_ok = bool(
        n_dependence["weights_differ"]
        and run_n1["weight_updates"] > 0
        and run_n2["weight_updates"] > 0
        and not np.allclose(td_n1["deltas"], td_n2["deltas"], rtol=0, atol=1e-15)
    )

    # G. n_step = 1 network equals the TD(0) network after the second event.
    td0_two = td0_rpe(
        [50.0, 120.0], [0, 0], [0.02, 0.0], [None, None], 1, duration, dt,
        gamma=CHAIN_GAMMA, value_lr=0.5,
    )
    n1_two = n_step_rpe(
        [50.0, 120.0], [0, 0], [0.02, 0.0], [None, None], 1, duration, dt,
        n_step=1, gamma=CHAIN_GAMMA, value_lr=0.5,
    )
    n1_net = simulate_lif_network_stdp(**CONFIG, dopamine_deltas=n1_two["dopamine_deltas"])
    td0_net = simulate_lif_network_stdp(**CONFIG, dopamine_deltas=td0_two["dopamine_deltas"])
    n1_network_ok = bool(
        np.allclose(
            _to_dense(n1_net["weights"]), _to_dense(td0_net["weights"]),
            rtol=0.0, atol=1e-15,
        )
    )

    # H. Shared-core dense / CSR equivalence with n-step dopamine deltas.
    signal = n_step_rpe(
        [30.0, 70.0], [0, 0], [0.02, 0.0], [None, None], 2, 120.0, 0.1,
        n_step=2, gamma=0.9, value_lr=0.5,
    )
    base = _sample_network_weights(20, 5, 0.2, 0.1, 0.5, 3, sparse_weights=False)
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
    wrapper_run = simulate_lif_network_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    wrapper_matches_core = bool(
        np.allclose(
            _to_dense(core_dense["weights"]), _to_dense(wrapper_run["weights"]),
            rtol=1e-12, atol=1e-12,
        )
    )
    triplet_kwargs = dict(
        CORE_COMMON, a3_plus=0.0062, a3_minus=0.00023,
        dopamine_deltas=signal["dopamine_deltas"],
    )
    triplet_dense = _simulate_stdp_dynamics(base.copy(), **triplet_kwargs)
    triplet_csr = _simulate_stdp_dynamics(
        sparse.csr_matrix(base.copy()), **triplet_kwargs
    )
    triplet_td = {
        "config": TRIPLET,
        "weight_updates_dense": int(triplet_dense["weight_updates"]),
        "weight_updates_csr": int(triplet_csr["weight_updates"]),
        "weights_allclose": bool(
            np.allclose(
                _to_dense(triplet_dense["weights"]), _to_dense(triplet_csr["weights"]),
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
    sparse_wrapper = simulate_lif_network_stdp_sparse(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    sparse_wrapper_result = {
        "is_csr": bool(sparse.isspmatrix_csr(sparse_wrapper["weights"])),
        "weight_updates": int(sparse_wrapper["weight_updates"]),
        "all_finite": bool(np.all(np.isfinite(sparse_wrapper["weights"].data))),
    }

    # I. Conductance-based core dense/CSR equivalence and wrappers.
    cond_base = _sample_network_weights(20, 5, 0.2, 0.01, 0.05, 3, sparse_weights=False)
    cond_kwargs = dict(CONDUCTANCE_COMMON, dopamine_deltas=signal["dopamine_deltas"])
    cond_dense = _simulate_conductance_stdp_dynamics(cond_base.copy(), **cond_kwargs)
    cond_csr = _simulate_conductance_stdp_dynamics(
        sparse.csr_matrix(cond_base.copy()), **cond_kwargs
    )
    conductance_equiv = {
        "weight_updates_dense": int(cond_dense["weight_updates"]),
        "weight_updates_csr": int(cond_csr["weight_updates"]),
        "weights_allclose": bool(
            np.allclose(
                _to_dense(cond_dense["weights"]), _to_dense(cond_csr["weights"]),
                rtol=1e-12, atol=1e-12,
            )
        ),
        "weight_delta_allclose": bool(
            np.allclose(
                _to_dense(cond_dense["weight_delta"]), _to_dense(cond_csr["weight_delta"]),
                rtol=1e-12, atol=1e-12,
            )
        ),
        "spike_neurons_equal": bool(
            np.array_equal(cond_dense["spike_neurons"], cond_csr["spike_neurons"])
        ),
    }
    cond_wrapper_dense = simulate_lif_network_conductance_stdp(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    cond_wrapper_matches_core = bool(
        np.allclose(
            _to_dense(cond_dense["weights"]), _to_dense(cond_wrapper_dense["weights"]),
            rtol=1e-12, atol=1e-12,
        )
    )
    cond_wrapper_sparse = simulate_lif_network_conductance_stdp_sparse(
        **SMALL, dopamine_deltas=signal["dopamine_deltas"]
    )
    cond_sparse_result = {
        "is_csr": bool(sparse.isspmatrix_csr(cond_wrapper_sparse["weights"])),
        "weight_updates": int(cond_wrapper_sparse["weight_updates"]),
        "all_finite": bool(np.all(np.isfinite(cond_wrapper_sparse["weights"].data))),
    }

    checks = {
        "n_step_hand_derived_two_event_window": hand_two_ok,
        "n_step_hand_derived_three_event_window": hand_three_ok,
        "n_step_early_terminal_truncates_without_bootstrap": early_terminal_ok,
        "n_step_list_end_bootstraps_with_value_initial": list_end_ok,
        "n_step_one_reproduces_td0": n1_equals_td0,
        "n_step_gamma_zero_reproduces_td0_for_all_n": bool(gamma0_ok),
        "n_step_gamma_zero_shared_state_matches_rescorla_wagner": gamma0_rw_ok,
        "n_step_chain_converges_for_all_n": bool(converged_ok),
        "n_step_first_sweep_credit_assignment_by_n": first_sweep_ok,
        "n_step_larger_n_assigns_earlier_credit": bool(early_credit),
        "n_step_single_reward_sweep_changes_spiking": bool(single_feedback),
        "n_step_zero_reward_blocks_plasticity": bool(
            single_sweep["0.0"]["weight_updates"] == 0
            and single_sweep["0.0"]["ee_max_abs_delta"] == 0.0
        ),
        "n_step_zero_delta_gates_all_plasticity": bool(
            zero_gate["weight_updates"] == 0
            and zero_gate["weights_equal_initial"]
            and zero_gate["plain_st_stdp_weight_updates"] > 0
        ),
        "n_step_network_weights_depend_on_n": n_dependence_ok,
        "n_step_one_network_matches_td0_network": n1_network_ok,
        "n_step_dense_csr_core_equivalent": bool(
            dense_csr["weight_updates_dense"] > 0
            and dense_csr["weight_updates_dense"] == dense_csr["weight_updates_csr"]
            and dense_csr["weights_allclose"]
            and dense_csr["weight_delta_allclose"]
            and dense_csr["spike_neurons_equal"]
        ),
        "n_step_wrapper_matches_core": wrapper_matches_core,
        "n_step_triplet_dense_csr_equivalent": bool(
            triplet_td["weight_updates_dense"] > 0
            and triplet_td["weight_updates_dense"] == triplet_td["weight_updates_csr"]
            and triplet_td["weights_allclose"]
            and triplet_td["weight_delta_allclose"]
        ),
        "n_step_csr_structure_preserved": bool(
            csr_structure["is_csr"]
            and csr_structure["nnz_preserved"]
            and csr_structure["indptr_preserved"]
            and csr_structure["indices_preserved"]
        ),
        "n_step_sparse_wrapper_accepts_deltas": bool(
            sparse_wrapper_result["is_csr"]
            and sparse_wrapper_result["weight_updates"] > 0
            and sparse_wrapper_result["all_finite"]
        ),
        "n_step_conductance_dense_csr_core_equivalent": bool(
            conductance_equiv["weight_updates_dense"] > 0
            and conductance_equiv["weight_updates_dense"]
            == conductance_equiv["weight_updates_csr"]
            and conductance_equiv["weights_allclose"]
            and conductance_equiv["weight_delta_allclose"]
            and conductance_equiv["spike_neurons_equal"]
        ),
        "n_step_conductance_wrapper_matches_core": cond_wrapper_matches_core,
        "n_step_conductance_sparse_wrapper_accepts_deltas": bool(
            cond_sparse_result["is_csr"]
            and cond_sparse_result["weight_updates"] > 0
            and cond_sparse_result["all_finite"]
        ),
        "n_step_all_metrics_finite": bool(
            all(m["all_finite"] for m in single_sweep.values())
            and all(m["all_finite"] for m in n_dependence.values() if isinstance(m, dict) and "all_finite" in m)
        ),
    }

    payload = {
        "description": (
            "Reward-modulated (three-factor) STDP driven by a tabular on-policy "
            "n-step TD critic (Round 30). Each event carries a state and an "
            "optional next state; the return is the discounted sum of the next "
            "n_step rewards plus gamma^n * V of the state reached after the "
            "last reward used (V(terminal)=0). An early terminal truncates the "
            "window without bootstrap; a list end before n_step rewards "
            "bootstraps from the last known non-terminal next state. "
            "delta = G - V(s) updates V(s) and gates the eligibility trace "
            "through the standard dopamine kernel. n_step=1 reproduces TD(0); "
            "gamma=0 reproduces the Rescorla-Wagner critic on shared states."
        ),
        "reference": (
            "Sutton & Barto (2018) Reinforcement Learning: An Introduction, "
            "2nd ed., MIT Press, Section 7.1 (n-step returns, eq. 7.1); "
            "Section 6.1 (TD(0)); Rescorla & Wagner (1972); "
            "Schultz, Dayan & Montague (1997); "
            "Fremaux & Gerstner (2016) three-factor reward-modulated STDP."
        ),
        "rule": (
            "G_k = sum_{j=0}^{m-1} gamma^j r_{k+j} + gamma^m V(s'_{k+m-1}) "
            "(V(terminal)=0, m = min(n_step, rewards until terminal/list end)); "
            "delta_k = G_k - V(s_k); V(s_k) <- V(s_k) + value_lr * delta_k; "
            "dopamine_deltas[step_k] += delta_k."
        ),
        "config": CONFIG,
        "reward_defaults": REWARD_DEFAULTS,
        "triplet": TRIPLET,
        "chain": {
            "gamma": CHAIN_GAMMA,
            "value_lr": CHAIN_LR,
            "episodes": CHAIN_EPISODES,
            "hand_two": _td_summary(hand_two),
            "hand_three": _td_summary(hand_three),
            "early_terminal": _td_summary(early_terminal),
            "list_end_bootstrap": _td_summary(list_end),
            "convergence": convergence,
            "first_sweep": first_sweep,
        },
        "n1_vs_td0": {
            "n1_deltas": [float(v) for v in n1["deltas"]],
            "td0_deltas": [float(v) for v in td0_ref["deltas"]],
            "n1_value_table": [float(v) for v in n1["value_table"]],
            "td0_value_table": [float(v) for v in td0_ref["value_table"]],
        },
        "gamma_zero_vs_rescorla_wagner": {
            "rescorla_wagner_deltas": [float(v) for v in rw["deltas"]],
            "td0_gamma_zero_deltas": [float(v) for v in td0_g0["deltas"]],
            "n_step_gamma_zero_deltas": [
                float(v) for v in gamma0_same_state["deltas"]
            ],
        },
        "single_reward_sweep": single_sweep,
        "zero_delta_gate": zero_gate,
        "n_dependence": n_dependence,
        "dense_csr": dense_csr,
        "wrapper_matches_core": wrapper_matches_core,
        "triplet_td": triplet_td,
        "csr_structure": csr_structure,
        "sparse_wrapper_deltas": sparse_wrapper_result,
        "conductance_equiv": conductance_equiv,
        "conductance_wrapper_matches_core": cond_wrapper_matches_core,
        "conductance_sparse_wrapper": cond_sparse_result,
        "checks": checks,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("hand two deltas:", hand_two["deltas"])
    print("hand three deltas:", hand_three["deltas"])
    print("early terminal:", early_terminal["deltas"], early_terminal["td_targets"])
    print("list end:", list_end["deltas"], list_end["td_targets"])
    print("convergence:", {
        key: [round(float(v), 6) for v in entry["value_table"]]
        for key, entry in convergence.items()
        if key != "true_discounted_returns"
    })
    print("first sweep:", first_sweep)
    print("single sweep spike counts:", single_spike_counts)
    print("zero gate:", zero_gate)
    print("n dependence:", {
        "n1_deltas": n_dependence["n1_deltas"],
        "n2_deltas": n_dependence["n2_deltas"],
        "weights_differ": n_dependence["weights_differ"],
        "n1_updates": n_dependence["n1_weights"]["weight_updates"],
        "n2_updates": n_dependence["n2_weights"]["weight_updates"],
    })
    print("dense/csr:", dense_csr)
    print("triplet:", triplet_td)
    print("csr structure:", csr_structure)
    print("conductance equiv:", conductance_equiv)
    for key, value in checks.items():
        print(f"  [{'PASS' if value else 'FAIL'}] {key}")
    failed = [key for key, value in checks.items() if not value]
    print(f"checks: {len(checks) - len(failed)}/{len(checks)} true")
    print("saved:", OUT)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
