"""Tests for the tabular on-policy n-step Q(sigma) critic.

Reference: Sutton & Barto (2018), Reinforcement Learning: An Introduction,
2nd ed., Section 7.6 "n-step Q(sigma)" and Section 7.5 "n-step Tree Backup".
Q(sigma) unifies n-step SARSA and n-step Tree Backup through a per-event
mixing weight ``sigma`` in ``[0, 1]``. With ``sigma = 1`` every branch is
sampled and the critic reproduces :func:`n_step_sarsa_rpe`; with ``sigma = 0``
every non-taken branch is weighted by the target policy and the critic
reproduces :func:`n_step_tree_backup_rpe` (on trajectories whose next
actions follow the event order); intermediate values blend the two
continuations::

    tree_x = sum_a pi(a|x) Q(x, a)
             + pi(a_next|x) * (G - Q(x, a_next))
    G <- r_k + gamma * (sigma_k * G + (1 - sigma_k) * tree_x)

The leaf continuation blends the sampled action value
``Q(s_leaf, a_boot)`` (``a_boot = next_actions[last]``) with the policy
expectation ``sum_a pi(a)|s_leaf) Q(s_leaf, a)``.
"""

import numpy as np
import pytest

from spiking_lab.plasticity import simulate_lif_network_stdp
from spiking_lab.reward import (
    expected_sarsa_rpe,
    n_step_q_sigma_rpe,
    n_step_sarsa_rpe,
    n_step_tree_backup_rpe,
    sarsa_rpe,
)

EVENTS = dict(
    event_times=[30.0, 60.0, 90.0, 120.0],
    states=[0, 1, 0, 1],
    actions=[0, 1, 0, 1],
    rewards=[0.02, -0.01, 0.03, 0.0],
    next_states=[1, 0, 1, None],
)
NEXT_ACTIONS = [1, 0, 1, None]

COMMON_KEYS = {
    "event_times",
    "event_steps",
    "states",
    "actions",
    "next_states",
    "next_actions",
    "rewards",
    "deltas",
    "td_targets",
    "expected_next_values",
    "q_values_before",
    "q_values_after",
    "q_table",
    "policy_table",
    "dopamine_deltas",
    "n_states",
    "n_actions",
    "duration",
    "dt",
    "n_step",
    "sigma",
    "gamma",
    "learning_rate",
    "q_initial",
}


def _close(actual, expected, atol=1e-12):
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=0.0,
        atol=atol,
    )


def _qs(
    events=None,
    next_actions=None,
    n_states=2,
    n_actions=2,
    duration=300.0,
    dt=0.1,
    **kwargs,
):
    ev = dict(EVENTS if events is None else events)
    na = NEXT_ACTIONS if next_actions is None else next_actions
    defaults = dict(
        n_step=3,
        sigma=0.5,
        gamma=0.9,
        learning_rate=0.1,
        q_initial=0.0,
        policy=[[0.4, 0.6], [0.7, 0.3]],
    )
    defaults.update(kwargs)
    return n_step_q_sigma_rpe(
        ev["event_times"],
        ev["states"],
        ev["actions"],
        ev["rewards"],
        ev["next_states"],
        na,
        n_states,
        n_actions,
        duration,
        dt,
        **defaults,
    )


def _reference(
    events,
    next_actions,
    n_states,
    n_actions,
    dt,
    n_step,
    sigmas,
    gamma,
    learning_rate,
    q_initial,
    policy,
):
    """Independent pure-Python reference for the Q(sigma) core."""
    times = [float(t) for t in events["event_times"]]
    n_steps = int(round(300.0 / dt))
    steps = [min(max(int(np.rint(t / dt)), 0), n_steps - 1) for t in times]
    q = [
        [float(q_initial[s][a]) for a in range(n_actions)]
        for s in range(n_states)
    ]
    pi = [
        [float(policy[s][a]) for a in range(n_actions)]
        for s in range(n_states)
    ]
    states = list(events["states"])
    actions = list(events["actions"])
    rewards = [float(r) for r in events["rewards"]]
    next_states = list(events["next_states"])
    n_events = len(states)
    deltas, targets, expected_next, before, after = [], [], [], [], []
    dopamine = [0.0] * n_steps
    for i in range(n_events):
        s, a = states[i], actions[i]
        before.append(q[s][a])
        nxt = next_states[i]
        expected_next.append(
            0.0
            if nxt is None
            else sum(pi[nxt][b] * q[nxt][b] for b in range(n_actions))
        )
        max_last = min(i + n_step - 1, n_events - 1)
        last = i
        while last < max_last and next_states[last] is not None:
            last += 1
        leaf = next_states[last]
        if leaf is None:
            g = rewards[last]
        else:
            exp_leaf = sum(pi[leaf][b] * q[leaf][b] for b in range(n_actions))
            sampled = q[leaf][next_actions[last]]
            sl = sigmas[last]
            g = rewards[last] + gamma * (sl * sampled + (1 - sl) * exp_leaf)
        for k in range(last - 1, i - 1, -1):
            x = next_states[k]
            a_next = next_actions[k]
            exp_x = sum(pi[x][b] * q[x][b] for b in range(n_actions))
            tree = exp_x + pi[x][a_next] * (g - q[x][a_next])
            sk = sigmas[k]
            g = rewards[k] + gamma * (sk * g + (1 - sk) * tree)
        target = g
        targets.append(target)
        delta = target - q[s][a]
        deltas.append(delta)
        q[s][a] = q[s][a] + learning_rate * delta
        after.append(q[s][a])
        dopamine[steps[i]] += delta
    return dict(
        deltas=deltas,
        td_targets=targets,
        expected_next_values=expected_next,
        q_values_before=before,
        q_values_after=after,
        q_table=q,
        dopamine_deltas=dopamine,
        event_steps=steps,
    )


# ---------------------------------------------------------------------------
# Unification: sigma=1 -> n-step SARSA, sigma=0 -> n-step Tree Backup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_step", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.9, 1.0])
def test_sigma_one_matches_n_step_sarsa(n_step, gamma):
    qs = _qs(
        n_step=n_step,
        sigma=1.0,
        gamma=gamma,
        q_initial=[[0.1, -0.2], [0.3, 0.4]],
        policy=[[0.4, 0.6], [0.7, 0.3]],
    )
    ref = n_step_sarsa_rpe(
        **EVENTS,
        next_actions=NEXT_ACTIONS,
        n_states=2,
        n_actions=2,
        duration=300.0,
        dt=0.1,
        n_step=n_step,
        gamma=gamma,
        learning_rate=0.1,
        q_initial=[[0.1, -0.2], [0.3, 0.4]],
    )
    _close(qs["deltas"], ref["deltas"])
    _close(qs["td_targets"], ref["td_targets"])
    _close(qs["q_table"], ref["q_table"])
    _close(qs["q_values_before"], ref["q_values_before"])
    _close(qs["q_values_after"], ref["q_values_after"])
    _close(qs["dopamine_deltas"], ref["dopamine_deltas"])


@pytest.mark.parametrize("n_step", [1, 2, 3, 4, 7])
@pytest.mark.parametrize(
    "policy",
    [
        [[0.4, 0.6], [0.7, 0.3]],
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.25, 0.75], [0.5, 0.5]],
    ],
)
def test_sigma_zero_matches_tree_backup(n_step, policy):
    qs = _qs(
        n_step=n_step,
        sigma=0.0,
        q_initial=[[0.1, -0.2], [0.3, 0.4]],
        policy=policy,
    )
    ref = n_step_tree_backup_rpe(
        **EVENTS,
        n_states=2,
        n_actions=2,
        duration=300.0,
        dt=0.1,
        n_step=n_step,
        gamma=0.9,
        learning_rate=0.1,
        q_initial=[[0.1, -0.2], [0.3, 0.4]],
        policy=policy,
    )
    _close(qs["deltas"], ref["deltas"])
    _close(qs["td_targets"], ref["td_targets"])
    _close(qs["q_table"], ref["q_table"])
    _close(qs["expected_next_values"], ref["expected_next_values"])
    _close(qs["dopamine_deltas"], ref["dopamine_deltas"])


def test_sigma_one_ignores_policy():
    a = _qs(sigma=1.0, policy=[[0.4, 0.6], [0.7, 0.3]])
    b = _qs(sigma=1.0, policy=[[1.0, 0.0], [0.0, 1.0]])
    _close(a["deltas"], b["deltas"])
    _close(a["q_table"], b["q_table"])


def test_sigma_one_differs_from_tree_backup():
    sampled = _qs(sigma=1.0)
    tree = _qs(sigma=0.0)
    assert not np.allclose(sampled["td_targets"], tree["td_targets"])


def test_sigma_one_with_initial_values_and_nonterminal_tail():
    events = dict(
        event_times=[20.0, 50.0],
        states=[0, 0],
        actions=[1, 0],
        rewards=[0.1, 0.2],
        next_states=[0, 1],
    )
    qs = _qs(
        events=events,
        next_actions=[0, 1],
        n_states=2,
        n_actions=2,
        n_step=2,
        sigma=1.0,
        gamma=0.8,
        learning_rate=0.5,
        q_initial=[[0.2, 0.4], [0.1, 0.3]],
    )
    ref = n_step_sarsa_rpe(
        **events,
        next_actions=[0, 1],
        n_states=2,
        n_actions=2,
        duration=300.0,
        dt=0.1,
        n_step=2,
        gamma=0.8,
        learning_rate=0.5,
        q_initial=[[0.2, 0.4], [0.1, 0.3]],
    )
    _close(qs["deltas"], ref["deltas"])
    _close(qs["td_targets"], ref["td_targets"])
    _close(qs["q_table"], ref["q_table"])


def test_sigma_zero_equivalence_requires_trajectory_next_actions():
    events = dict(EVENTS)
    bad_next_actions = [0, 0, 0, None]
    qs = _qs(
        events=events,
        next_actions=bad_next_actions,
        n_step=3,
        sigma=0.0,
    )
    ref = n_step_tree_backup_rpe(
        **events,
        n_states=2,
        n_actions=2,
        duration=300.0,
        dt=0.1,
        n_step=3,
        gamma=0.9,
        learning_rate=0.1,
        q_initial=0.0,
        policy=[[0.4, 0.6], [0.7, 0.3]],
    )
    # Non-taken branch weighting is driven by next_actions[k], so a
    # different next-action array is expected to change the result.
    assert not np.allclose(qs["td_targets"], ref["td_targets"])


# ---------------------------------------------------------------------------
# Core arithmetic against an independent reference implementation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sigma", [0.0, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("n_step", [1, 2, 3, 4])
def test_matches_reference_for_scalar_sigma(sigma, n_step):
    q_init = [[0.1, -0.2], [0.3, 0.4]]
    policy = [[0.4, 0.6], [0.7, 0.3]]
    result = _qs(
        n_step=n_step,
        sigma=sigma,
        gamma=0.9,
        learning_rate=0.1,
        q_initial=q_init,
        policy=policy,
    )
    ref = _reference(
        EVENTS,
        NEXT_ACTIONS,
        2,
        2,
        0.1,
        n_step,
        [sigma] * len(EVENTS["event_times"]),
        0.9,
        0.1,
        q_init,
        policy,
    )
    for key in (
        "deltas",
        "td_targets",
        "expected_next_values",
        "q_values_before",
        "q_values_after",
        "q_table",
        "dopamine_deltas",
        "event_steps",
    ):
        _close(result[key], ref[key])


@pytest.mark.parametrize(
    "sigmas",
    [
        [1.0, 0.0, 0.5, 0.5],
        [0.0, 1.0, 0.0, 1.0],
        [0.2, 0.4, 0.6, 0.8],
        [0.75, 0.75, 0.75, 0.25],
    ],
)
def test_matches_reference_for_per_event_sigma(sigmas):
    q_init = [[0.05, 0.2], [-0.1, 0.3]]
    policy = [[0.6, 0.4], [0.3, 0.7]]
    result = _qs(
        n_step=3,
        sigma=sigmas,
        gamma=0.85,
        learning_rate=0.2,
        q_initial=q_init,
        policy=policy,
    )
    ref = _reference(
        EVENTS,
        NEXT_ACTIONS,
        2,
        2,
        0.1,
        3,
        sigmas,
        0.85,
        0.2,
        q_init,
        policy,
    )
    for key in (
        "deltas",
        "td_targets",
        "q_table",
        "dopamine_deltas",
        "q_values_before",
        "q_values_after",
    ):
        _close(result[key], ref[key])
    _close(result["sigma"], sigmas)


def test_default_sigma_is_one_half():
    default = _qs()
    explicit = _qs(sigma=0.5)
    _close(default["deltas"], explicit["deltas"])
    _close(default["q_table"], explicit["q_table"])
    _close(default["sigma"], [0.5, 0.5, 0.5, 0.5])


def test_intermediate_sigma_is_convex_blend_of_extremes():
    tree = _qs(n_step=2, sigma=0.0)
    sampled = _qs(n_step=2, sigma=1.0)
    for s in (0.25, 0.5, 0.75):
        mid = _qs(n_step=2, sigma=s)
        expected = s * np.asarray(sampled["td_targets"]) + (
            1.0 - s
        ) * np.asarray(tree["td_targets"])
        _close(mid["td_targets"], expected)
        for value in mid["td_targets"]:
            assert (
                min(sampled["td_targets"]) - 1e-12
                <= value
                <= max(sampled["td_targets"]) + 1e-12
            )


def test_hand_derived_terminal_two_event_case():
    events = dict(
        event_times=[30.0, 70.0],
        states=[0, 1],
        actions=[0, 0],
        rewards=[1.0, 0.0],
        next_states=[1, None],
    )
    result = _qs(
        events=events,
        next_actions=[0, None],
        n_states=2,
        n_actions=2,
        duration=100.0,
        dt=0.1,
        n_step=2,
        sigma=0.5,
        gamma=0.5,
        learning_rate=0.5,
        q_initial=[[0.0, 0.0], [0.1, 0.2]],
        policy=[[0.5, 0.5], [1.0, 0.0]],
    )
    _close(result["deltas"], [1.0, -0.1])
    _close(result["td_targets"], [1.0, 0.0])
    _close(result["q_table"], [[0.5, 0.0], [0.05, 0.2]])
    _close(result["expected_next_values"], [0.1, 0.0])
    assert result["event_steps"] == [300, 700]


def test_hand_derived_nonterminal_leaf_sampled_vs_expected():
    # Two events, n_step=1: the return is r_0 + gamma * continuation where
    # the continuation blends Q(s_1, a_boot) and pi(s_1).Q(s_1, .).
    events = dict(
        event_times=[10.0, 40.0],
        states=[0, 1],
        actions=[0, 0],
        rewards=[0.5, 0.0],
        next_states=[1, 0],
    )
    q_init = [[0.2, 0.4], [0.1, 0.3]]
    policy = [[0.5, 0.5], [0.25, 0.75]]
    qs = _qs(
        events=events,
        next_actions=[0, 1],
        n_step=1,
        sigma=1.0,
        gamma=0.8,
        learning_rate=0.0,
        q_initial=q_init,
        policy=policy,
    )
    # sigma=1, n_step=1 -> one-step SARSA target r + gamma*Q(s', a')
    _close(qs["td_targets"], [0.5 + 0.8 * 0.1, 0.0 + 0.8 * 0.4])
    # sigma=0 -> one-step Expected SARSA target r + gamma*E[Q(s',.)]
    qs0 = _qs(
        events=events,
        next_actions=[0, 1],
        n_step=1,
        sigma=0.0,
        gamma=0.8,
        learning_rate=0.0,
        q_initial=q_init,
        policy=policy,
    )
    _close(
        qs0["td_targets"],
        [0.5 + 0.8 * (0.25 * 0.1 + 0.75 * 0.3), 0.0 + 0.8 * (0.5 * 0.2 + 0.5 * 0.4)],
    )


def test_gamma_zero_returns_own_reward_any_sigma():
    for sigma in (0.0, 0.3, 1.0):
        result = _qs(
            n_step=3,
            sigma=sigma,
            gamma=0.0,
            learning_rate=0.0,
            q_initial=[[0.1, 0.2], [0.3, 0.4]],
        )
        _close(result["td_targets"], EVENTS["rewards"])
        _close(
            result["deltas"],
            np.asarray(EVENTS["rewards"])
            - np.asarray([0.1, 0.4, 0.1, 0.4]),
        )


def test_learning_rate_zero_keeps_table_and_uses_initial_values():
    q_init = [[0.2, -0.1], [0.05, 0.3]]
    result = _qs(learning_rate=0.0, q_initial=q_init, sigma=0.6)
    _close(result["q_table"], q_init)
    _close(result["q_values_before"], result["q_values_after"])


def test_learning_rate_one_overwrites_to_target():
    result = _qs(n_step=1, sigma=0.5, learning_rate=1.0, gamma=0.0)
    _close(result["q_values_after"], result["td_targets"])


def test_terminal_mid_episode_truncates_window():
    events = dict(
        event_times=[20.0, 40.0, 60.0, 80.0],
        states=[0, 1, 0, 1],
        actions=[0, 0, 1, 1],
        rewards=[1.0, 2.0, 3.0, 4.0],
        next_states=[1, None, 0, None],
    )
    result = _qs(
        events=events,
        next_actions=[0, None, 1, None],
        n_step=4,
        sigma=1.0,
        gamma=0.9,
        learning_rate=0.0,
    )
    # Event 0 window covers events 0 and 1 and stops at event 1's terminal.
    _close(result["td_targets"][0], 1.0 + 0.9 * 2.0)
    _close(result["td_targets"][1], 2.0)
    _close(result["td_targets"][2], 3.0 + 0.9 * 4.0)
    _close(result["td_targets"][3], 4.0)


def test_event_list_ends_before_n_step():
    events = dict(
        event_times=[20.0, 40.0],
        states=[0, 1],
        actions=[0, 0],
        rewards=[1.0, 2.0],
        next_states=[1, 0],
    )
    result = _qs(
        events=events,
        next_actions=[0, 1],
        n_step=4,
        sigma=1.0,
        gamma=0.5,
        learning_rate=0.0,
        q_initial=[[0.0, 0.0], [0.0, 0.0]],
    )
    _close(result["td_targets"][0], 1.0 + 0.5 * 2.0 + 0.25 * 0.0)
    _close(result["td_targets"][1], 2.0 + 0.5 * 0.0)


def test_zero_delta_leaves_table_unchanged():
    events = dict(
        event_times=[30.0],
        states=[0],
        actions=[0],
        rewards=[0.0],
        next_states=[None],
    )
    result = _qs(
        events=events,
        next_actions=[None],
        n_states=1,
        n_actions=1,
        n_step=2,
        sigma=0.5,
        q_initial=0.0,
        policy=None,
    )
    _close(result["deltas"], [0.0])
    _close(result["q_table"], [[0.0]])
    _close(result["dopamine_deltas"], np.zeros(result["dopamine_deltas"].size))


def test_dopamine_deltas_accumulate_into_nearest_step():
    events = dict(
        event_times=[10.0, 10.04, 50.0],
        states=[0, 0, 1],
        actions=[0, 0, 0],
        rewards=[1.0, 1.0, 0.0],
        next_states=[None, None, None],
    )
    result = _qs(
        events=events,
        next_actions=[None, None, None],
        n_step=1,
        sigma=0.5,
        gamma=0.0,
        learning_rate=0.0,
    )
    assert result["event_steps"] == [100, 100, 500]
    _close(result["dopamine_deltas"][100], 2.0)
    _close(result["dopamine_deltas"][500], 0.0)


# ---------------------------------------------------------------------------
# n_step=1 reductions to one-step critics
# ---------------------------------------------------------------------------


def test_n_step_one_sigma_one_matches_sarsa():
    events = dict(EVENTS)
    qs = _qs(
        events=events,
        next_actions=NEXT_ACTIONS,
        n_step=1,
        sigma=1.0,
        gamma=0.9,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    ref = sarsa_rpe(
        event_times=events["event_times"],
        states=events["states"],
        actions=events["actions"],
        rewards=events["rewards"],
        next_states=events["next_states"],
        next_actions=NEXT_ACTIONS,
        n_states=2,
        n_actions=2,
        duration=300.0,
        dt=0.1,
        gamma=0.9,
        learning_rate=0.1,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
    )
    _close(qs["deltas"], ref["deltas"])
    _close(qs["q_table"], ref["q_table"])


def test_n_step_one_sigma_zero_matches_expected_sarsa():
    events = dict(EVENTS)
    qs = _qs(
        events=events,
        next_actions=NEXT_ACTIONS,
        n_step=1,
        sigma=0.0,
        gamma=0.9,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
        policy=[[0.4, 0.6], [0.7, 0.3]],
    )
    ref = expected_sarsa_rpe(
        **events,
        n_states=2,
        n_actions=2,
        duration=300.0,
        dt=0.1,
        gamma=0.9,
        learning_rate=0.1,
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
        policy=[[0.4, 0.6], [0.7, 0.3]],
    )
    _close(qs["deltas"], ref["deltas"])
    _close(qs["q_table"], ref["q_table"])


# ---------------------------------------------------------------------------
# Return structure, types and echo fields
# ---------------------------------------------------------------------------


def test_return_keys_and_echo_fields():
    q_init = [[0.1, 0.2], [0.3, 0.4]]
    result = _qs(q_initial=q_init, gamma=0.85, learning_rate=0.2, n_step=3)
    assert set(result) == COMMON_KEYS
    assert result["n_states"] == 2
    assert result["n_actions"] == 2
    assert result["duration"] == 300.0
    assert result["dt"] == 0.1
    assert result["n_step"] == 3
    assert result["gamma"] == 0.85
    assert result["learning_rate"] == 0.2
    _close(result["q_initial"], q_init)
    _close(result["policy_table"], [[0.4, 0.6], [0.7, 0.3]])
    _close(result["sigma"], [0.5, 0.5, 0.5, 0.5])
    _close(result["rewards"], EVENTS["rewards"])
    _close(result["event_times"], EVENTS["event_times"])
    assert result["next_actions"] == NEXT_ACTIONS
    assert isinstance(result["dopamine_deltas"], np.ndarray)
    assert result["dopamine_deltas"].shape == (3000,)
    assert np.all(np.isfinite(result["dopamine_deltas"]))


def test_q_initial_scalar_and_flat_and_nested_agree():
    scalar = _qs(q_initial=0.25, sigma=0.4, n_step=2)
    flat = _qs(q_initial=[0.25, 0.25, 0.25, 0.25], sigma=0.4, n_step=2)
    nested = _qs(
        q_initial=[[0.25, 0.25], [0.25, 0.25]], sigma=0.4, n_step=2
    )
    _close(scalar["deltas"], flat["deltas"])
    _close(scalar["deltas"], nested["deltas"])
    _close(scalar["q_table"], nested["q_table"])
    _close(scalar["q_initial"], [[0.25, 0.25], [0.25, 0.25]])


def test_default_policy_is_uniform():
    result = _qs(policy=None, n_states=2, n_actions=2)
    _close(result["policy_table"], [[0.5, 0.5], [0.5, 0.5]])
    explicit = _qs(policy=[[0.5, 0.5], [0.5, 0.5]])
    _close(result["deltas"], explicit["deltas"])


def test_expected_next_values_are_policy_expectations_before_update():
    static = _qs(
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
        learning_rate=0.0,
        n_step=1,
        sigma=0.5,
    )
    _close(
        static["expected_next_values"],
        [
            0.7 * 0.3 + 0.3 * 0.4,
            0.4 * 0.1 + 0.6 * 0.2,
            0.7 * 0.3 + 0.3 * 0.4,
            0.0,
        ],
    )
    dynamic = _qs(
        q_initial=[[0.1, 0.2], [0.3, 0.4]],
        learning_rate=0.1,
        n_step=1,
        sigma=0.5,
    )
    # Event 0 is read before any update, so it matches the static run.
    _close(dynamic["expected_next_values"][0], static["expected_next_values"][0])
    # Later events see the table updated by earlier events.
    assert not np.allclose(
        dynamic["expected_next_values"][1:], static["expected_next_values"][1:]
    )


def test_q_values_before_and_after_bookkeeping():
    result = _qs(learning_rate=0.1, n_step=1, sigma=0.5)
    q_before = np.asarray(result["q_values_before"])
    q_after = np.asarray(result["q_values_after"])
    deltas = np.asarray(result["deltas"])
    _close(q_after - q_before, 0.1 * deltas)
    _close(
        q_after,
        q_before + np.asarray(result["deltas"]) * 0.1,
    )


def test_deterministic_output():
    first = _qs()
    second = _qs()
    for key in ("deltas", "td_targets", "q_table", "dopamine_deltas"):
        _close(first[key], second[key])


def test_all_metrics_finite():
    result = _qs(sigma=[0.1, 0.2, 0.3, 0.4], n_step=3)
    for key in (
        "deltas",
        "td_targets",
        "expected_next_values",
        "q_values_before",
        "q_values_after",
        "q_table",
        "policy_table",
        "dopamine_deltas",
    ):
        assert np.all(np.isfinite(result[key]))


# ---------------------------------------------------------------------------
# Validation: n_step, sigma, next_actions, policy, inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, False, "3", None])
def test_n_step_invalid(bad):
    with pytest.raises(ValueError):
        _qs(n_step=bad)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_sigma_scalar_out_of_range(bad):
    with pytest.raises(ValueError):
        _qs(sigma=bad)


@pytest.mark.parametrize("bad", [True, False])
def test_sigma_bool_rejected(bad):
    with pytest.raises(ValueError):
        _qs(sigma=bad)


@pytest.mark.parametrize(
    "bad",
    [
        [0.1, 0.2],
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [[0.1, 0.2, 0.3, 0.4]],
        "0.5",
        None,
        [0.1, -0.1, 0.3, 0.4],
        [0.1, 0.2, 0.3, float("nan")],
    ],
)
def test_sigma_sequence_invalid(bad):
    with pytest.raises(ValueError):
        _qs(sigma=bad)


def test_sigma_list_and_array_agree():
    as_list = _qs(sigma=[0.2, 0.8, 0.2, 0.8], n_step=3)
    as_array = _qs(sigma=np.array([0.2, 0.8, 0.2, 0.8]), n_step=3)
    _close(as_list["deltas"], as_array["deltas"])
    _close(as_list["q_table"], as_array["q_table"])


def test_sigma_zero_dimensional_numpy_array():
    result = _qs(sigma=np.array(0.25), n_step=2)
    _close(result["sigma"], [0.25, 0.25, 0.25, 0.25])


@pytest.mark.parametrize("bad", [True, False, 1.5, -1, 2, "0", None])
def test_next_actions_invalid_values(bad):
    with pytest.raises(ValueError):
        _qs(next_actions=[bad, 0, 1, None])


def test_next_actions_wrong_length():
    with pytest.raises(ValueError):
        _qs(next_actions=[1, 0, 1])


def test_next_actions_not_a_sequence():
    with pytest.raises(ValueError):
        _qs(next_actions=5)


def test_next_actions_terminal_must_be_none():
    with pytest.raises(ValueError):
        _qs(next_actions=[1, 0, 1, 0])


def test_next_actions_nonterminal_must_be_int():
    with pytest.raises(ValueError):
        _qs(next_actions=[1, None, 1, None])


@pytest.mark.parametrize("bad", [-1, 1.5, True, None])
def test_actions_invalid_values(bad):
    events = dict(EVENTS, actions=[bad, 1, 0, 1])
    with pytest.raises(ValueError):
        _qs(events=events)


def test_actions_out_of_range_rejected():
    events = dict(EVENTS, actions=[0, 1, 2, 1])
    with pytest.raises(ValueError):
        _qs(events=events)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf")])
def test_gamma_invalid(bad):
    with pytest.raises(ValueError):
        _qs(gamma=bad)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf")])
def test_learning_rate_invalid(bad):
    with pytest.raises(ValueError):
        _qs(learning_rate=bad)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, None])
def test_n_actions_invalid(bad):
    with pytest.raises(ValueError):
        _qs(n_actions=bad)


def test_n_states_invalid():
    with pytest.raises(ValueError):
        _qs(n_states=0)


def test_event_times_nonfinite_rejected():
    events = dict(EVENTS, event_times=[30.0, 60.0, float("nan"), 120.0])
    with pytest.raises(ValueError):
        _qs(events=events)


def test_event_after_duration_rejected():
    events = dict(EVENTS, event_times=[30.0, 60.0, 90.0, 500.0])
    with pytest.raises(ValueError):
        _qs(events=events, duration=300.0)


def test_next_state_out_of_range_rejected():
    events = dict(EVENTS, next_states=[1, 0, 1, 5])
    with pytest.raises(ValueError):
        _qs(events=events)


def test_states_out_of_range_rejected():
    events = dict(EVENTS, states=[0, 1, 0, 7])
    with pytest.raises(ValueError):
        _qs(events=events)


def test_q_initial_bad_shape():
    with pytest.raises(ValueError):
        _qs(q_initial=[0.1, 0.2])


def test_q_initial_nonfinite():
    with pytest.raises(ValueError):
        _qs(q_initial=[[0.1, float("nan")], [0.0, 0.0]])


@pytest.mark.parametrize(
    "bad_policy",
    [
        [[0.5, 0.5]],
        [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]],
        [[0.5, 0.4], [0.5, 0.5]],
        [[-0.1, 1.1], [0.5, 0.5]],
        [[float("nan"), 1.0], [0.5, 0.5]],
        [[True, False], [False, True]],
        [["a", "b"], ["c", "d"]],
        "uniform",
    ],
)
def test_policy_invalid(bad_policy):
    with pytest.raises(ValueError):
        _qs(policy=bad_policy)


# ---------------------------------------------------------------------------
# Integration with the spiking STDP pathway
# ---------------------------------------------------------------------------


def test_stdp_accepts_dopamine_deltas_signal():
    events = dict(
        event_times=[30.0, 70.0],
        states=[0, 0],
        actions=[0, 1],
        rewards=[0.02, 0.0],
        next_states=[None, None],
    )
    signal = _qs(
        events=events,
        next_actions=[None, None],
        n_states=1,
        n_actions=2,
        duration=200.0,
        dt=0.1,
        n_step=2,
        sigma=0.5,
        gamma=0.9,
        learning_rate=0.1,
        policy=None,
    )
    result = simulate_lif_network_stdp(
        n_exc=20,
        n_inh=5,
        p_connect=0.2,
        duration=200.0,
        dt=0.1,
        seed=3,
        dopamine_deltas=signal["dopamine_deltas"],
    )
    assert result["weight_updates"] > 0
    assert np.all(np.isfinite(result["weights"]))
    assert np.all(np.isfinite(signal["dopamine_deltas"]))


def test_zero_signal_gates_all_plasticity():
    events = dict(
        event_times=[30.0],
        states=[0],
        actions=[0],
        rewards=[0.0],
        next_states=[None],
    )
    signal = _qs(
        events=events,
        next_actions=[None],
        n_states=1,
        n_actions=1,
        duration=150.0,
        dt=0.1,
        n_step=1,
        sigma=0.5,
        policy=None,
    )
    result = simulate_lif_network_stdp(
        n_exc=20,
        n_inh=5,
        p_connect=0.2,
        duration=150.0,
        dt=0.1,
        seed=3,
        dopamine_deltas=signal["dopamine_deltas"],
    )
    assert result["weight_updates"] == 0
    _close(
        result["weights"].toarray() if hasattr(result["weights"], "toarray") else result["weights"],
        result["initial_weights"].toarray()
        if hasattr(result["initial_weights"], "toarray")
        else result["initial_weights"],
    )
