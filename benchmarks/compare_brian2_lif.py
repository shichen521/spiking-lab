"""Cross-validate our implementations against Brian2 (euler integrator).

Covers LIF (with refractory period) and Izhikevich. Run from the repository
root with ``python benchmarks/compare_brian2_lif.py``. Requires an
importable ``brian2`` (pip install brian2, or PYTHONPATH pointing at a brian2
source tree). Writes benchmarks/results/brian2_lif_crosscheck.json and exits
non-zero if any trajectory disagrees.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from spiking_lab.models import simulate_izhikevich, simulate_lif

LIF_N = 2000
IZH_N = 4000
DT_MS = 0.1
LIF_I_NA = 1.5
IZH_I = 10.0


def brian2_lif(n: int = LIF_N, dt_ms: float = DT_MS, i_na: float = LIF_I_NA):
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


def brian2_izhikevich(n: int = IZH_N, dt_ms: float = DT_MS, i_value: float = IZH_I):
    from brian2 import (
        NeuronGroup,
        SpikeMonitor,
        StateMonitor,
        defaultclock,
        ms,
        run,
        start_scope,
    )

    start_scope()
    group = NeuronGroup(
        1,
        """
        dv/dt = (0.04*v**2 + 5*v + 140 - u + I)/ms : 1
        du/dt = (0.02*(0.2*v - u))/ms : 1
        """,
        threshold="v >= 30",
        reset="v = -65; u += 8",
        method="euler",
        namespace={"I": i_value},
    )
    group.v = -65.0
    group.u = -13.0
    state = StateMonitor(group, ["v", "u"], record=True)
    spikes = SpikeMonitor(group)
    defaultclock.dt = dt_ms * ms
    run(n * dt_ms * ms)
    return (
        np.asarray(state.v[0]),
        np.asarray(state.u[0]),
        np.asarray(spikes.t / ms),
    )


def _spikes_match(a: np.ndarray, b: np.ndarray) -> bool:
    if len(a) != len(b):
        return False
    if len(b) == 0:
        return True
    return bool(np.max(np.abs(a - b)) < 1e-9)


def main() -> int:
    try:
        import brian2
    except ImportError as exc:  # pragma: no cover - exercised only without brian2
        print(f"SKIP: brian2 not importable ({exc})")
        return 0

    # LIF
    ours_lif = simulate_lif(np.full(LIF_N, LIF_I_NA), dt=DT_MS)
    v_ref, spikes_ref = brian2_lif()
    lif_v_diff = float(np.max(np.abs(np.asarray(ours_lif["v"]) - v_ref)))
    lif_spikes = np.asarray(ours_lif["spike_times"])
    lif_spikes_match = _spikes_match(lif_spikes, spikes_ref)

    # Izhikevich
    ours_izh = simulate_izhikevich(np.full(IZH_N, IZH_I), dt=DT_MS)
    v_izh_ref, u_izh_ref, izh_spikes_ref = brian2_izhikevich()
    izh_v_diff = float(np.max(np.abs(np.asarray(ours_izh["v"]) - v_izh_ref)))
    izh_u_diff = float(np.max(np.abs(np.asarray(ours_izh["u"]) - u_izh_ref)))
    izh_spikes = np.asarray(ours_izh["spike_times"])
    izh_spikes_match = _spikes_match(izh_spikes, izh_spikes_ref)

    passed = (
        lif_v_diff < 1e-9
        and lif_spikes_match
        and izh_v_diff < 1e-9
        and izh_u_diff < 1e-9
        and izh_spikes_match
    )

    result = {
        "passed": bool(passed),
        "brian2_version": brian2.__version__,
        "dt_ms": DT_MS,
        "lif": {
            "n_samples": LIF_N,
            "I_nA": LIF_I_NA,
            "max_abs_v_diff_mV": lif_v_diff,
            "spike_count": int(ours_lif["spike_count"]),
            "brian2_spike_count": int(len(spikes_ref)),
            "spike_times_match": lif_spikes_match,
            "spike_times_ms": [float(t) for t in lif_spikes],
        },
        "izhikevich": {
            "n_samples": IZH_N,
            "I": IZH_I,
            "max_abs_v_diff": izh_v_diff,
            "max_abs_u_diff": izh_u_diff,
            "spike_count": int(ours_izh["spike_count"]),
            "brian2_spike_count": int(len(izh_spikes_ref)),
            "spike_times_match": izh_spikes_match,
            "spike_times_ms": [float(t) for t in izh_spikes],
        },
    }
    out = Path(__file__).resolve().parent / "results" / "brian2_lif_crosscheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"{'PASS' if passed else 'FAIL'}: "
        f"LIF max|dv|={lif_v_diff:.3e} mV spikes={len(lif_spikes)}/{len(spikes_ref)} "
        f"match={lif_spikes_match}; "
        f"IZH max|dv|={izh_v_diff:.3e} max|du|={izh_u_diff:.3e} "
        f"spikes={len(izh_spikes)}/{len(izh_spikes_ref)} match={izh_spikes_match} "
        f"-> {out}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
