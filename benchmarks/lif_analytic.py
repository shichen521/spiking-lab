"""LIF f-I check against the analytic firing-rate formula.

For dv/dt = (-(v - v_rest) + r_m * I) / tau_m with reset v_reset and absolute
refractory period t_ref, the inter-spike interval in the tonic regime is

    T(I) = t_ref + tau_m * ln((v_inf - v_reset) / (v_inf - v_th)),
    v_inf = v_rest + r_m * I,   valid for v_inf > v_th.

The benchmark compares this closed form with the simulated mean ISI.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spiking_lab.models import simulate_lif  # noqa: E402

PARAMS = {
    "dt": 0.1,
    "tau_m": 20.0,
    "v_rest": -65.0,
    "v_reset": -70.0,
    "v_th": -55.0,
    "r_m": 10.0,
    "t_ref": 2.0,
}
CURRENTS = (1.2, 1.4, 1.6, 1.8, 2.0)
DURATION_MS = 5000.0
WARMUP_SPIKES = 5


def analytic_period_ms(i_amp: float) -> float:
    v_inf = PARAMS["v_rest"] + PARAMS["r_m"] * i_amp
    return PARAMS["t_ref"] + PARAMS["tau_m"] * math.log(
        (v_inf - PARAMS["v_reset"]) / (v_inf - PARAMS["v_th"])
    )


def run() -> dict:
    n = int(round(DURATION_MS / PARAMS["dt"]))
    rows = []
    for i_amp in CURRENTS:
        result = simulate_lif(np.full(n, i_amp), **PARAMS)
        spikes = result["spike_times"]
        steady = spikes[WARMUP_SPIKES:]
        mean_isi = float(np.mean(np.diff(steady)))
        period = analytic_period_ms(i_amp)
        rows.append(
            {
                "I": i_amp,
                "spikes": int(len(spikes)),
                "mean_isi_ms": mean_isi,
                "analytic_period_ms": period,
                "rel_error": abs(mean_isi - period) / period,
                "rate_hz": 1000.0 / mean_isi,
                "analytic_rate_hz": 1000.0 / period,
            }
        )
    return {
        "model": "lif",
        "params": PARAMS,
        "currents": list(CURRENTS),
        "duration_ms": DURATION_MS,
        "rows": rows,
    }


if __name__ == "__main__":
    result = run()
    out = ROOT / "benchmarks" / "results" / "lif_analytic.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
