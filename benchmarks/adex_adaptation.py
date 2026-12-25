"""AdEx adaptation benchmark: firing rate vs input current with/without b."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spiking_lab.models import simulate_adex  # noqa: E402


def main():
    duration_ms = 1000.0
    dt_ms = 0.1
    n = int(round(duration_ms / dt_ms))
    currents = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]
    rows = []
    for i_pa in currents:
        current = np.full(n, float(i_pa))
        no_ad = simulate_adex(current, dt=dt_ms, b=0.0)
        ad = simulate_adex(current, dt=dt_ms, b=80.5)
        rows.append(
            {
                "I_pA": i_pa,
                "spikes_no_adapt": int(no_ad["spike_count"]),
                "spikes_adapt": int(ad["spike_count"]),
                "rate_hz_no_adapt": round(1000.0 * no_ad["spike_count"] / duration_ms, 3),
                "rate_hz_adapt": round(1000.0 * ad["spike_count"] / duration_ms, 3),
                "max_w_adapt_pA": round(float(ad["w"].max()), 3),
            }
        )

    out = {
        "model": "AdEx",
        "duration_ms": duration_ms,
        "dt_ms": dt_ms,
        "b_adapt_pA": 80.5,
        "parameters": {
            "C_pF": 281.0,
            "g_L_nS": 30.0,
            "E_L_mV": -70.6,
            "V_T_mV": -50.4,
            "delta_T_mV": 2.0,
            "tau_w_ms": 144.0,
            "a_nS": 4.0,
            "V_reset_mV": -70.6,
            "V_peak_mV": 0.0,
            "t_ref_ms": 2.0,
        },
        "rows": rows,
    }
    results = ROOT / "benchmarks" / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "adex_adaptation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    lines = [
        "# AdEx adaptation benchmark (1000 ms, dt=0.1 ms)",
        "",
        "| I (pA) | spikes b=0 | spikes b=80.5 pA | rate b=0 (Hz) | rate adapt (Hz) | max w (pA) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['I_pA']} | {r['spikes_no_adapt']} | {r['spikes_adapt']} | "
            f"{r['rate_hz_no_adapt']} | {r['rate_hz_adapt']} | {r['max_w_adapt_pA']} |"
        )
    (results / "adex_adaptation.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
