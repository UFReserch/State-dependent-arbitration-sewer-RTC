from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GraphSchema:
    node_ids: tuple[str, ...]
    edge_index: np.ndarray
    static_node_features: np.ndarray
    static_node_feature_names: tuple[str, ...]
    actuator_ids: tuple[str, ...]
    actuator_upstream: np.ndarray
    actuator_downstream: np.ndarray
    actuator_physics: np.ndarray
    actuator_physics_feature_names: tuple[str, ...]
    system_units: str
