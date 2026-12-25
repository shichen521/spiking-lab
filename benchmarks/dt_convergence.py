"""Temporal convergence of the Hodgkin-Huxley RK4 implementation.

Runs the same fixed-input simulation with successively smaller time steps and
compares the final membrane potential against a fine reference (dt = 0.001 ms).
A correct fourth-order Runge-Kutta step is expected to show an error ratio near
16 (observed order ~4) whenever dt is halved.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spiking_lab.models import simulate_hh  # noqa: E402

DURATION_MS = 20.0
I_EXT = 10.0
REF_DT_MS = 0.001
DTS_MS = (0.05, 0.025, 0.0125, 0.00625)


def final_v(dt_ms: float) -> float:
    n_steps = int(round(DURATION_MS / dt_ms)) + 1
    current = np.full(n_steps, I_EXT)
    return float(simulate_hh(current, dt=dt_ms)["v"][-1])


def run() -> dict:
    reference = final_v(REF_DT_MS)
    rows = []
    previous_error = None
    for dt_ms in DTS_MS:
        value = final_v(dt_ms)
        error = abs(value - reference)
        order = None if previous_error is None else float(np.log2(previous_error / error))
        rows.append(
            {
                "dt_ms": dt_ms,
                "v_final_mV": value,
                "abs_error_mV": error,
                "observed_order": order,
            }
        )
        previous_error = error
    return {
        "model": "hodgkin_huxley",
        "integrator": "rk4",
        "duration_ms": DURATION_MS,
        "i_ext": I_EXT,
        "reference_dt_ms": REF_DT_MS,
        "reference_v_final_mV": reference,
        "rows": rows,
        "expected_order": 4.0,
    }


if __name__ == "__main__":
    result = run()
    out = ROOT / "benchmarks" / "results" / "dt_convergence.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
