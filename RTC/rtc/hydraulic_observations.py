from __future__ import annotations

import hashlib

from pathlib import Path

import numpy as np

from .unit_conversion import flow_rate_to_m3s, length_to_m, volume_to_m3

STATE_CHANNELS = (
    "depth_m",
    "head_m",
    "flooding_m3s",
    "volume_m3",
    "total_inflow_m3s",
    "total_outflow_m3s",
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _node_state_si(
    node_obj: dict[str, object],
    node_ids: tuple[str, ...],
    *,
    system_units: str,
    flow_units: str,
) -> np.ndarray:
    depth = length_to_m(np.array([node_obj[n].depth for n in node_ids], dtype=float), system_units)
    head = length_to_m(np.array([node_obj[n].head for n in node_ids], dtype=float), system_units)
    flooding = flow_rate_to_m3s(
        np.array([node_obj[n].flooding for n in node_ids], dtype=float), flow_units
    )
    volume = volume_to_m3(
        np.array([node_obj[n].volume for n in node_ids], dtype=float), system_units
    )
    inflow = flow_rate_to_m3s(
        np.array([node_obj[n].total_inflow for n in node_ids], dtype=float), flow_units
    )
    outflow = flow_rate_to_m3s(
        np.array([node_obj[n].total_outflow for n in node_ids], dtype=float), flow_units
    )
    return np.stack([depth, head, flooding, volume, inflow, outflow], axis=-1).astype(np.float32)
