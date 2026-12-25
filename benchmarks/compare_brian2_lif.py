"""Cross-validate our LIF implementation against Brian2 (euler integrator).

Run from the repository root with ``python benchmarks/compare_brian2_lif.py``.
Requires an importable ``brian2`` (pip install brian2, or PYTHONPATH pointing
at a brian2 source tree). Writes benchmarks/results/brian2_lif_crosscheck.json
and exits non-zero if the trajectories disagree.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from spiking_lab.models import simulate_lif

N_SAMPLES = 2000
DT_MS = 0.1
I_NA = 1.5


def brian2_lif(n: int = N_SAMPLES, dt_ms: float = DT_MS, i_na: float = I_NA):
    from brian2 import (
        Mohm,
        NeuronGroup,
        SpikeMonitor,
        StateMonitor,
        defaultclock,
        mV,
        ms,
        nA,
        run,
        start_scope,
    )

    start_scope()
    group = NeuronGroup(
        1,
        """
        dv/dt = (-(v + 65*mV) + 10*Mohm * I) / (20*ms) : volt (unless refractory)
        """,
        threshold="v > -55*mV",
        reset="v = -70*mV",
        refractory="2*ms",
        method="euler",
        namespace={"I": i_na * nA},
    )
    group.v = -65 * mV
    state = StateMonitor(group, "v", record=True)
    spikes = SpikeMonitor(group)
    defaultclock.dt = dt_ms * ms
    run(n * dt_ms * ms)
    return np.asarray(state.v[0] / mV), np.asarray(spikes.t / ms)


def main() -> int:
    try:
        import brian2
    except ImportError as exc:  # pragma: no cover - exercised only without brian2
        print(f"SKIP: brian2 not importable ({exc})")
        return 0

    current = np.full(N_SAMPLES, I_NA)
    ours = simulate_lif(current, dt=DT_MS)
    v_ref, spikes_ref = brian2_lif()

    v_ours = np.asarray(ours["v"])
    max_v_diff = float(np.max(np.abs(v_ours - v_ref)))
    spikes_ours = np.asarray(ours["spike_times"])
    spikes_match = (
        len(spikes_ours) == len(spikes_ref)
        and np.max(np.abs(spikes_ours - spikes_ref)) < 1e-9
        if len(spikes_ref)
        else len(spikes_ours) == 0
    )
    passed = max_v_diff < 1e-9 and spikes_match

    result = {
        "passed": bool(passed),
        "brian2_version": brian2.__version__,
        "n_samples": N_SAMPLES,
        "dt_ms": DT_MS,
        "I_nA": I_NA,
        "max_abs_v_diff_mV": max_v_diff,
        "spike_count": int(ours["spike_count"]),
        "brian2_spike_count": int(len(spikes_ref)),
        "spike_times_match": bool(spikes_match),
        "spike_times_ms": [float(t) for t in spikes_ours],
    }
    out = Path(__file__).resolve().parent / "results" / "brian2_lif_crosscheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"{'PASS' if passed else 'FAIL'}: max|dv|={max_v_diff:.3e} mV, "
        f"spikes ours={len(spikes_ours)} vs brian2={len(spikes_ref)}, "
        f"match={spikes_match} -> {out}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
