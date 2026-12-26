"""
Zero-framework shared training, calibration, and release utilities for OpenFlow.

Used by both the PyTorch 2.x pipeline (`torch_train.py`, `torch_model.py`,
`export_torch.py`) and the legacy TensorFlow pipeline (`train.py`, `model.py`,
`export_mobile.py`) so sample weighting, conformal band calibration, and
artifact checksums share one single source of truth with zero ML framework
import overhead.
"""

import hashlib
from typing import Sequence

import numpy as np


def event_weights_arrays(
    persistence: np.ndarray,
    targets: np.ndarray,
    event_weight: float = 2.0,
) -> np.ndarray:
    """Per-window weights emphasising change from persistence (mean 1)."""
    change = np.abs(targets - persistence[:, None, :]).mean(axis=(1, 2))
    w = 1.0 + float(event_weight) * change
    return (w / max(float(w.mean()), 1e-8)).astype('float32')


def lead_weights_arrays(
    persistence: np.ndarray,
    targets: np.ndarray,
    power: float = 1.0,
) -> np.ndarray:
    """Per-lead-day weights `(1 / persistence MAE) ** power`, mean 1; shape `(H,)`."""
    mae = np.abs(targets - persistence[:, None, :]).mean(axis=(0, 2))
    w = (1.0 / np.maximum(mae, 1e-6)) ** float(power)
    return (w / max(float(w.mean()), 1e-8)).astype('float32')


def station_nse_weights_arrays(
    station_ids: np.ndarray,
    targets: np.ndarray,
    eps: float = 0.1,
) -> np.ndarray:
    """
    Kratzert et al. (2019) per-basin NSE* inverse-variance weights:
        w_s = 1 / (var(y_s) + eps^2), renormalized to mean 1 across windows.
    """
    st = np.asarray(station_ids).reshape(-1)
    y = np.asarray(targets, dtype='float64')
    w = np.ones(len(st), dtype='float64')
    eps_sq = float(eps) * float(eps)
    for sid in np.unique(st):
        m = st == sid
        if m.any():
            w[m] = 1.0 / (float(np.var(y[m])) + eps_sq)
    return (w / max(float(w.mean()), 1e-8)).astype('float32')


def band_calibration_numpy(
    quantiles_pred,
    point_pred,
    y,
    quantiles: Sequence[float],
    lo: float = 0.25,
    hi: float = 4.0,
) -> np.ndarray:
    """
    Normalised split-conformal per-lead, per-target, per-side scale factors
    `(H, T, 2)` (Lei et al. 2018; Romano et al. 2019), clipped to `[lo, hi]`.
    """
    q = np.asarray(quantiles_pred, dtype='float64')
    m = np.asarray(point_pred, dtype='float64')
    y_arr = np.asarray(y, dtype='float64')
    r_lo = (m - y_arr) / np.maximum(m - q[..., 0], 1e-6)
    r_hi = (y_arr - m) / np.maximum(q[..., -1] - m, 1e-6)
    lower = np.quantile(r_lo, 1.0 - quantiles[0], axis=0)
    upper = np.quantile(r_hi, quantiles[-1], axis=0)
    return np.clip(np.stack([lower, upper], axis=-1), lo, hi).astype('float32')


def sha256_file(path: str) -> str:
    """Streaming SHA-256 hex digest for artifact manifests and verification."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
