from __future__ import annotations

from dataclasses import fields

from pathlib import Path

import numpy as np

from .state_feedback_controller import ControllerConfig

from .graph_schema import GraphSchema


def _load_lines(path: str | Path) -> tuple[str, ...]:
    return tuple(
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )


def _load_graph(path: str | Path) -> GraphSchema:
    with np.load(path, allow_pickle=False) as raw:
        return GraphSchema(
            node_ids=tuple(raw["node_ids"].astype(str).tolist()),
            edge_index=raw["edge_index"].astype(np.int64),
            static_node_features=raw["static_node_features"].astype(np.float32),
            static_node_feature_names=tuple(raw["static_node_feature_names"].astype(str).tolist()),
            actuator_ids=tuple(raw["actuator_ids"].astype(str).tolist()),
            actuator_upstream=raw["actuator_upstream"].astype(np.int64),
            actuator_downstream=raw["actuator_downstream"].astype(np.int64),
            actuator_physics=raw["actuator_physics"].astype(np.float32),
            actuator_physics_feature_names=tuple(
                raw["actuator_physics_feature_names"].astype(str).tolist()
            ),
            system_units=str(raw["system_units"].item()),
        )


def _controller_config(raw: dict[str, object], *, control_block_steps: int) -> ControllerConfig:
    allowed = {f.name for f in fields(ControllerConfig)}
    payload = {k: v for k, v in raw.items() if k in allowed}
    payload["control_block_steps"] = control_block_steps
    result = ControllerConfig(**payload)
    result.validate()
    return result
