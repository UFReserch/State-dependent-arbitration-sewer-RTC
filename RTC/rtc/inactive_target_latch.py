from __future__ import annotations

import numpy as np


def passive_target_latch_v122(target_setting: np.ndarray, horizon_steps: int) -> np.ndarray:
    """Repeat a validated supervisory target over the prediction horizon."""

    target = np.asarray(target_setting, dtype=np.float64).reshape(-1)
    if target.size == 0 or int(horizon_steps) <= 0:
        raise ValueError("V122 passive target must be non-empty with positive horizon")
    if not np.isfinite(target).all() or np.any((target < 0.0) | (target > 1.0)):
        raise ValueError("V122 passive target is outside [0, 1] or non-finite")
    return np.repeat(target[None, :], int(horizon_steps), axis=0)
