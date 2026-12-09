from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InputNormalizationV60:
    state_mean: np.ndarray
    state_std: np.ndarray
    rainfall_mean: np.ndarray
    rainfall_std: np.ndarray
    flow_mean: np.ndarray
    flow_std: np.ndarray
