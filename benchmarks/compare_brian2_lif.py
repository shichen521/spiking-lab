"""Cross-validate our implementations against Brian2 (euler integrator).

Covers LIF (with refractory period), Izhikevich, Hodgkin-Huxley, and AdEx. Run from the repository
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spiking_lab.models import (
    simulate_adex,
    simulate_hh,
    simulate_izhikevich,
    simulate_lif,
)
from spiking_lab.stdp import stdp_pair_change

LIF_N = 2000
IZH_N = 4000
HH_N = 10000
ADEX_N = 5000
DT_MS = 0.1
HH_DT_MS = 0.01
LIF_I_NA = 1.5
IZH_I = 10.0
HH_I = 10.0
ADEX_I = 700.0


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


def brian2_hh(n_neurons: int = HH_N, dt_ms: float = HH_DT_MS, i_ext: float = HH_I):
    from brian2 import (
        NeuronGroup,
        SpikeMonitor,
        StateMonitor,
        defaultclock,
        implementation,
        ms,
        run,
        start_scope,
    )
    from brian2.units.fundamentalunits import check_units

    @implementation("numpy", discard_units=True)
    @check_units(x=1, result=1)
    def alpha_m(v):
        x = v + 40.0
        return 0.1 * x / (-np.expm1(-x / 10.0)) if abs(x) > 1e-9 else 1.0

    @implementation("numpy", discard_units=True)
    @check_units(x=1, result=1)
    def beta_m(v):
        return 4.0 * np.exp(-(v + 65.0) / 18.0)

    @implementation("numpy", discard_units=True)
    @check_units(x=1, result=1)
    def alpha_h(v):
        return 0.07 * np.exp(-(v + 65.0) / 20.0)

    @implementation("numpy", discard_units=True)
    @check_units(x=1, result=1)
    def beta_h(v):
        return 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))

    @implementation("numpy", discard_units=True)
    @check_units(x=1, result=1)
    def alpha_n(v):
        x = v + 55.0
        return 0.01 * x / (-np.expm1(-x / 10.0)) if abs(x) > 1e-9 else 0.1

    @implementation("numpy", discard_units=True)
    @check_units(x=1, result=1)
    def beta_n(v):
        return 0.125 * np.exp(-(v + 65.0) / 80.0)

    start_scope()
    group = NeuronGroup(
        1,
        """
        dv/dt = (I - g_na*m**3*h*(v-e_na) - g_k*n**4*(v-e_k) - g_l*(v-e_l))/(c_m*ms) : 1
        dm/dt = (alpha_m(v)*(1-m) - beta_m(v)*m)/ms : 1
        dh/dt = (alpha_h(v)*(1-h) - beta_h(v)*h)/ms : 1
        dn/dt = (alpha_n(v)*(1-n) - beta_n(v)*n)/ms : 1
        """,
        method="rk4",
        threshold="v > 0",
        reset="",
        namespace={
            "I": i_ext,
            "c_m": 1.0,
            "g_na": 120.0,
            "g_k": 36.0,
            "g_l": 0.3,
            "e_na": 50.0,
            "e_k": -77.0,
            "e_l": -54.3,
        },
    )
    group.v = -65.0
    group.m = 0.0529
    group.h = 0.5961
    group.n = 0.3177
    state = StateMonitor(group, "v", record=True)
    spikes = SpikeMonitor(group)
    defaultclock.dt = dt_ms * ms
    run(n_neurons * dt_ms * ms)
    # Without a reset, Brian2's threshold stays true for consecutive steps
    # within one action potential; keep the first event of each burst.
    raw = np.asarray(spikes.t / ms)
    if len(raw):
        keep = np.concatenate(([True], np.diff(raw) > 1.5 * dt_ms))
        raw = raw[keep]
    return np.asarray(state.v[0]), raw


def brian2_adex(
    n_neurons: int = ADEX_N, dt_ms: float = DT_MS, current_pA: float = ADEX_I
):
    from brian2 import (
        NeuronGroup,
        SpikeMonitor,
        StateMonitor,
        defaultclock,
        ms,
        mV,
        nS,
        pA,
        pF,
        run,
        start_scope,
    )

    start_scope()
    group = NeuronGroup(
        1,
        """
        dV/dt = (-g_l*(V - e_l) + g_l*delta_t*exp((V - v_t)/delta_t) - w + I_ext)/c : volt (unless refractory)
        dw/dt = (a*(V - e_l) - w)/tau_w : amp
        """,
        threshold="V > 0*mV",
        reset="V = e_l; w += b",
        refractory="2*ms",
        method="euler",
        namespace={
            "c": 281.0 * pF,
            "g_l": 30.0 * nS,
            "e_l": -70.6 * mV,
            "v_t": -50.4 * mV,
            "delta_t": 2.0 * mV,
            "tau_w": 144.0 * ms,
            "a": 4.0 * nS,
            "b": 80.5 * pA,
            "I_ext": current_pA * pA,
        },
    )
    group.V = -70.6 * mV
    group.w = 0 * pA
    state = StateMonitor(group, ["V", "w"], record=True)
    spikes = SpikeMonitor(group)
    defaultclock.dt = dt_ms * ms
    run(n_neurons * dt_ms * ms)
    return (
        np.asarray(state.V[0] / mV),
        np.asarray(state.w[0] / pA),
        np.asarray(spikes.t / ms),
    )


def _spikes_match(a: np.ndarray, b: np.ndarray) -> bool:
    if len(a) != len(b):
        return False
    if len(b) == 0:
        return True
    return bool(np.max(np.abs(a - b)) < 1e-9)


def brian2_stdp_pair(dt_ms: float = 10.0, w0: float = 0.5, a_pre: float = 0.01,
                     a_post: float = 0.0105, tau_ms: float = 20.0):
    """Run one pre/post pair through Brian2's event-driven STDP and return final w."""
    from brian2 import (StateMonitor, SpikeGeneratorGroup, Synapses, defaultclock,
                        ms, run, start_scope)

    start_scope()
    pre_t = 10.0 if dt_ms >= 0 else 20.0
    post_t = 20.0 if dt_ms >= 0 else 10.0
    pre = SpikeGeneratorGroup(1, [0], [pre_t * ms])
    post = SpikeGeneratorGroup(1, [0], [post_t * ms])
    syn = Synapses(
        pre,
        post,
        f"""
        w : 1
        dapre/dt = -apre/({tau_ms}*ms) : 1 (event-driven)
        dapost/dt = -apost/({tau_ms}*ms) : 1 (event-driven)
        """,
        on_pre=f"""
        apre += {a_pre}
        w = clip(w - apost, 0, 1)
        """,
        on_post=f"""
        apost += {a_post}
        w = clip(w + apre, 0, 1)
        """,
        namespace={"Apre": a_pre, "Apost": a_post},
    )
    syn.connect()
    syn.w = w0
    defaultclock.dt = 0.1 * ms
    mon = StateMonitor(syn, "w", record=True)
    run(40 * ms)
    return float(np.asarray(mon.w[0][-1]))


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

    # Hodgkin-Huxley
    ours_hh = simulate_hh(np.full(HH_N, HH_I), dt=HH_DT_MS)
    v_hh_ref, hh_spikes_ref = brian2_hh()
    hh_v_diff = float(np.max(np.abs(np.asarray(ours_hh["v"]) - v_hh_ref)))
    hh_spikes = np.asarray(ours_hh["spike_times"])
    hh_spikes_match = _spikes_match(hh_spikes, hh_spikes_ref)

    # AdEx
    ours_adex = simulate_adex(np.full(ADEX_N, ADEX_I), dt=DT_MS)
    v_adex_ref, w_adex_ref, adex_spikes_ref = brian2_adex()
    adex_v_diff = float(np.max(np.abs(np.asarray(ours_adex["v"]) - v_adex_ref)))
    adex_w_diff = float(np.max(np.abs(np.asarray(ours_adex["w"]) - w_adex_ref)))
    adex_spikes = np.asarray(ours_adex["spike_times"])
    adex_spikes_match = _spikes_match(adex_spikes, adex_spikes_ref)

    # STDP single pair (pre-before-post LTP, post-before-pre LTD)
    stdp_diffs = {}
    for dt_ms in (10.0, -10.0):
        w_ref = brian2_stdp_pair(dt_ms)
        w_ours = 0.5 + stdp_pair_change(dt_ms)
        stdp_diffs[dt_ms] = {
            "ours": float(w_ours),
            "brian2": float(w_ref),
            "abs_diff": float(abs(w_ours - w_ref)),
        }
    stdp_match = all(v["abs_diff"] < 1e-9 for v in stdp_diffs.values())

    passed = (
        lif_v_diff < 1e-9
        and lif_spikes_match
        and izh_v_diff < 1e-9
        and izh_u_diff < 1e-9
        and izh_spikes_match
        and hh_v_diff < 1e-9
        and hh_spikes_match
        and adex_v_diff < 1e-9
        and adex_w_diff < 1e-9
        and adex_spikes_match
        and stdp_match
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
        "hodgkin_huxley": {
            "n_samples": HH_N,
            "dt_ms": HH_DT_MS,
            "I_ext": HH_I,
            "max_abs_v_diff": hh_v_diff,
            "spike_count": int(ours_hh["spike_count"]),
            "brian2_spike_count": int(len(hh_spikes_ref)),
            "spike_times_match": hh_spikes_match,
            "spike_times_ms": [float(t) for t in hh_spikes],
        },
        "adex": {
            "n_samples": ADEX_N,
            "I_pA": ADEX_I,
            "max_abs_v_diff": adex_v_diff,
            "max_abs_w_diff": adex_w_diff,
            "spike_count": int(ours_adex["spike_count"]),
            "brian2_spike_count": int(len(adex_spikes_ref)),
            "spike_times_match": adex_spikes_match,
            "spike_times_ms": [float(t) for t in adex_spikes],
        },
        "stdp": {
            "pairs_dt_ms": [10.0, -10.0],
            "match": stdp_match,
            "results": {str(k): v for k, v in stdp_diffs.items()},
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
        f"spikes={len(izh_spikes)}/{len(izh_spikes_ref)} match={izh_spikes_match}; "
        f"HH max|dv|={hh_v_diff:.3e} spikes={len(hh_spikes)}/{len(hh_spikes_ref)} "
        f"match={hh_spikes_match}; "
        f"AdEx max|dv|={adex_v_diff:.3e} max|dw|={adex_w_diff:.3e} "
        f"spikes={len(adex_spikes)}/{len(adex_spikes_ref)} match={adex_spikes_match}; "
        f"STDP match={stdp_match} -> {out}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
