"""Homeostatic synaptic scaling for excitatory weights.

Implements multiplicative scaling of existing positive excitatory weights so
their mean returns to a target value. Zero-weight (non-connected) pairs and the
inhibitory block are left untouched, and scaled weights are clipped to bounds.

Reference: Turrigiano GG (2008) The self-tuning neuron: synaptic scaling of
excitatory synapses. Cell 135(3):422-435. doi:10.1016/j.cell.2008.10.008
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def homeostatic_synaptic_scaling(
    weights,
    n_exc: int,
    target_mean: float,
    *,
    weight_min: float = 0.0,
    weight_max: float | None = None,
):
    """Scale existing positive excitatory weights to ``target_mean``.

    Parameters
    ----------
    weights : ndarray or scipy.sparse CSR matrix
        Square synaptic weight matrix (rows are presynaptic, columns are
        postsynaptic). The leading ``n_exc`` rows/columns form the excitatory
        block.
    n_exc : int
        Number of excitatory neurons; must be positive and not exceed the
        matrix size.
    target_mean : float
        Desired mean of the existing positive excitatory weights. Must be
        positive and, when ``weight_max`` is given, at most ``weight_max``.
    weight_min, weight_max : float or None
        Bounds applied after scaling. ``weight_min`` defaults to 0; ``None``
        for ``weight_max`` disables the upper clip.

    Returns
    -------
    dict
        ``weights`` (scaled copy, same dense/CSR type as the input), ``scale``,
        ``mean_before``, ``mean_after``, ``n_scaled`` and ``n_clipped``.
    """
    if isinstance(n_exc, bool) or not isinstance(n_exc, (int, np.integer)) or n_exc <= 0:
        raise ValueError("n_exc must be a positive integer")
    if not np.isfinite(target_mean) or target_mean <= 0:
        raise ValueError("target_mean must be positive and finite")
    if not np.isfinite(weight_min):
        raise ValueError("weight_min must be finite")
    if weight_max is not None:
        if not np.isfinite(weight_max) or weight_max < weight_min:
            raise ValueError("weight_max must be finite and >= weight_min")
        if target_mean > weight_max:
            raise ValueError("target_mean must not exceed weight_max")
    if target_mean < weight_min:
        raise ValueError("target_mean must not be below weight_min")

    is_sparse = sparse.issparse(weights)
    if is_sparse:
        if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
            raise ValueError("weights must be a square matrix")
        n_total = weights.shape[0]
        if n_exc > n_total:
            raise ValueError("n_exc must not exceed the matrix size")
        out = weights.tocsr(copy=True).astype(float, copy=False)
        rows = np.repeat(np.arange(n_total), np.diff(out.indptr))
        mask = (rows < n_exc) & (out.indices < n_exc) & (out.data > 0)
        values = out.data[mask]
    else:
        arr = np.asarray(weights, dtype=float)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError("weights must be a square matrix")
        n_total = arr.shape[0]
        if n_exc > n_total:
            raise ValueError("n_exc must not exceed the matrix size")
        out = arr.copy()
        mask = out[:n_exc, :n_exc] > 0
        values = out[:n_exc, :n_exc][mask]

    if values.size == 0:
        raise ValueError("no positive excitatory weights to scale")
    if not np.all(np.isfinite(values)):
        raise ValueError("excitatory weights must be finite")

    mean_before = float(values.mean())
    scale = float(target_mean / mean_before)
    raw_scaled = values * scale
    if weight_max is None:
        scaled = np.maximum(raw_scaled, weight_min)
    else:
        scaled = np.clip(raw_scaled, weight_min, weight_max)
    n_clipped = int(np.count_nonzero(scaled != raw_scaled))

    if is_sparse:
        out.data[mask] = scaled
    else:
        out[:n_exc, :n_exc][mask] = scaled

    return {
        "weights": out,
        "scale": scale,
        "mean_before": mean_before,
        "mean_after": float(scaled.mean()),
        "n_scaled": int(values.size),
        "n_clipped": n_clipped,
    }
