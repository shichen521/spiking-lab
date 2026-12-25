"""Pair-based spike-timing-dependent plasticity (STDP).

Classic pair rule with exponential windows:
  dt = t_post - t_pre > 0  (pre before post)  -> LTP: +A_plus  * exp(-dt / tau_plus)
  dt < 0                   (post before pre)  -> LTD: -A_minus * exp(dt / tau_minus)
Weights are clipped to [w_min, w_max].
"""

from __future__ import annotations

import numpy as np


def stdp_pair_change(
    dt: float,
    a_plus: float = 0.01,
    a_minus: float = 0.0105,
    tau_plus: float = 20.0,
    tau_minus: float = 20.0,
) -> float:
    """Weight change for one pre/post spike pair (dt = t_post - t_pre, ms)."""
    if dt > 0:
        return a_plus * float(np.exp(-dt / tau_plus))
    if dt < 0:
        return -a_minus * float(np.exp(dt / tau_minus))
    return 0.0


def simulate_stdp(
    pre_spikes,
    post_spikes,
    w0: float = 0.5,
    a_plus: float = 0.01,
    a_minus: float = 0.0105,
    tau_plus: float = 20.0,
    tau_minus: float = 20.0,
    w_min: float = 0.0,
    w_max: float = 1.0,
):
    """Apply all pre/post pairs in chronological order, clipping weights.

    Returns dict with ``w`` (final weight) and ``delta`` (total change).
    """
    pre = sorted(float(t) for t in pre_spikes)
    post = sorted(float(t) for t in post_spikes)
    w = float(w0)
    for t_post in post:
        for t_pre in pre:
            w = min(w_max, max(w_min, w + stdp_pair_change(
                t_post - t_pre, a_plus, a_minus, tau_plus, tau_minus)))
    return {"w": w, "delta": w - float(w0)}
