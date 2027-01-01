"""Benchmark dense vs sparse LIF network simulation scaling.

Writes ``benchmarks/results/network_sparse_scaling.json``. Wall-clock times are
machine dependent; spike counts and storage sizes are deterministic for the
fixed seeds/configurations below.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from spiking_lab.network import simulate_lif_network, simulate_lif_network_sparse

DENSE_RUNS = [
    dict(n_exc=80, n_inh=20, p_connect=0.1),
    dict(n_exc=400, n_inh=100, p_connect=0.05),
    dict(n_exc=800, n_inh=200, p_connect=0.02),
]
SPARSE_RUNS = [
    dict(n_exc=400, n_inh=100, p_connect=0.05),
    dict(n_exc=2000, n_inh=500, p_connect=0.02),
    dict(n_exc=8000, n_inh=2000, p_connect=0.02),
]


def _run(fn, kwargs):
    t0 = time.perf_counter()
    res = fn(**kwargs, duration=100.0, seed=0)
    elapsed = time.perf_counter() - t0
    n_total = kwargs["n_exc"] + kwargs["n_inh"]
    w = res["weights"]
    if sparse.issparse(w):
        storage_bytes = int(w.data.nbytes + w.indices.nbytes + w.indptr.nbytes)
        nnz = int(w.nnz)
    else:
        storage_bytes = int(w.nbytes)
        nnz = int(np.count_nonzero(w))
    return {
        "neurons": n_total,
        "n_exc": kwargs["n_exc"],
        "n_inh": kwargs["n_inh"],
        "p_connect": kwargs["p_connect"],
        "nnz": nnz,
        "weight_storage_bytes": storage_bytes,
        "spikes": int(res["spike_times"].size),
        "spiking_neurons": int(np.count_nonzero(res["counts"])),
        "mean_rate_hz": float(res["rates"].mean()),
        "wall_time_s": round(float(elapsed), 4),
    }


def main():
    dense = [_run(simulate_lif_network, kw) for kw in DENSE_RUNS]
    sparse_runs = [_run(simulate_lif_network_sparse, kw) for kw in SPARSE_RUNS]
    payload = {
        "description": "Dense vs sparse CSR LIF network, duration=100 ms, dt=0.1 ms, seed=0",
        "dense": dense,
        "sparse": sparse_runs,
    }
    out = Path(__file__).resolve().parent / "results" / "network_sparse_scaling.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, rows in (("dense", dense), ("sparse", sparse_runs)):
        for r in rows:
            print(
                f"{name:6s} N={r['neurons']:5d} nnz={r['nnz']:8d} "
                f"storage={r['weight_storage_bytes']:9d}B spikes={r['spikes']:6d} "
                f"time={r['wall_time_s']:.3f}s"
            )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
