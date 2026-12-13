"""Imperfect / delayed CSI for planner inputs only."""
from __future__ import annotations

from collections import deque
from typing import Deque, Sequence

import numpy as np

from scope_core import SimConfig


def apply_csi_error(channels: np.ndarray, rng: np.random.Generator, cfg: SimConfig) -> np.ndarray:
    """Multiplicative log-domain error on effective gains."""
    out = np.asarray(channels, dtype=np.float64).copy()
    if cfg.csi_error_std_db <= 0.0:
        return out
    db_err = rng.normal(0.0, cfg.csi_error_std_db, size=out.shape)
    return np.maximum(out * (10.0 ** (db_err / 10.0)), 1e-6)


def planner_channels(
    history: Sequence[np.ndarray],
    rng: np.random.Generator,
    cfg: SimConfig,
) -> np.ndarray:
    """CSI available to SLM / matching heuristics (delayed + noisy)."""
    if not history:
        raise ValueError('channel history is empty')
    tau = max(0, int(cfg.csi_staleness_slots))
    idx = max(0, len(history) - 1 - tau)
    base = np.asarray(history[idx], dtype=np.float64)
    return apply_csi_error(base, rng, cfg)


def channel_history_deque(cfg: SimConfig) -> Deque[np.ndarray]:
    maxlen = max(1, int(cfg.csi_staleness_slots) + 1)
    return deque(maxlen=maxlen)