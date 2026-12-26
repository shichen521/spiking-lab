"""f-I curve benchmark for LIF, Izhikevich and HH (fixed parameters, deterministic)."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spiking_lab.models import simulate_hh, simulate_izhikevich, simulate_lif  # noqa: E402


def rate_hz(trace_duration_ms, spike_count):
    return 1000.0 * spike_count / trace_duration_ms


def run():
    out = {}
    dur_ms = 500.0

    # LIF: currents in nA
    t = np.arange(0, dur_ms, 0.1)
    lif = []
    for i_amp in [0.0, 0.5, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]:
        cur = np.where((t >= 20.0) & (t <= dur_ms - 20.0), i_amp, 0.0)
        r = simulate_lif(cur, dt=0.1, r_m=10.0)
        lif.append({"I": i_amp, "spikes": r["spike_count"],
                    "rate_hz": round(rate_hz(dur_ms, r["spike_count"]), 2)})
    out["lif"] = lif

    # Izhikevich: I in uA/cm^2
    t = np.arange(0, dur_ms, 0.1)
    izh = []
    for i_amp in [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0]:
        cur = np.where((t >= 20.0) & (t <= dur_ms - 20.0), i_amp, 0.0)
        r = simulate_izhikevich(cur, dt=0.1)
        izh.append({"I": i_amp, "spikes": r["spike_count"],
                    "rate_hz": round(rate_hz(dur_ms, r["spike_count"]), 2)})
    out["izhikevich"] = izh

    # HH: I in uA/cm^2
    t = np.arange(0, dur_ms, 0.01)
    hh = []
    for i_amp in [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0]:
        cur = np.where((t >= 20.0) & (t <= dur_ms - 20.0), i_amp, 0.0)
        r = simulate_hh(cur, dt=0.01)
        hh.append({"I": i_amp, "spikes": r["spike_count"],
                   "rate_hz": round(rate_hz(dur_ms, r["spike_count"]), 2),
                   "vmax_mv": round(float(r["v"].max()), 2)})
    out["hh"] = hh

    out["duration_ms"] = dur_ms
    out["window_ms"] = [20.0, dur_ms - 20.0]
    return out


def main():
    results = run()
    out_dir = ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fi_curve.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = ["# f-I 曲线基准（500 ms 持续输入，20–480 ms）", ""]
    for name, title in [("lif", "LIF (I nA)"), ("izhikevich", "Izhikevich (I uA/cm²)"),
                        ("hh", "HH (I uA/cm²)")]:
        lines += [f"## {title}", "", "| I | spikes | rate (Hz) |", "|---|---|---|"]
        for row in results[name]:
            lines.append(f"| {row['I']} | {row['spikes']} | {row['rate_hz']} |")
        lines.append("")
    (out_dir / "fi_curve.md").write_text("\n".join(lines), encoding="utf-8")

    for name in ("lif", "izhikevich", "hh"):
        rates = [(r["I"], r["rate_hz"]) for r in results[name]]
        print(name, "rate_hz:", rates)


if __name__ == "__main__":
    main()
