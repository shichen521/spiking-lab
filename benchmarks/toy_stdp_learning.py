"""Toy associative STDP task: one 'preferred' synapse is followed by a post spike,
a 'non-preferred' synapse fires much later. Repeating trials should potentiate the
preferred synapse and depress the non-preferred one (fixed schedule, deterministic)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spiking_lab.stdp import simulate_stdp_synapses  # noqa: E402


def run(trials=50):
    # Per trial: synapse 0 spikes at 10 ms, synapse 1 at 100 ms; post at 20 ms.
    pre_by_syn = [[10.0], [100.0]]
    post = [20.0]
    w = [0.5, 0.5]
    trace = [{"trial": 0, "w": list(w)}]
    for k in range(trials):
        r = simulate_stdp_synapses(pre_by_syn, post, w0=w)
        w = [float(x) for x in r["w"]]
        trace.append({"trial": k + 1, "w": list(w)})
    return {
        "trials": trials,
        "preferred_synapse_pre_ms": pre_by_syn[0],
        "nonpreferred_synapse_pre_ms": pre_by_syn[1],
        "post_ms": post,
        "initial_w": [0.5, 0.5],
        "final_w": w,
        "delta": [w[0] - 0.5, w[1] - 0.5],
        "trace": trace,
    }


def main():
    result = run()
    out_dir = ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "toy_stdp.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"trials={result['trials']} final_w={result['final_w']} delta={result['delta']}")


if __name__ == "__main__":
    main()
