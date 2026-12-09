from __future__ import annotations

import numpy as np

_SUPPORTED_KINDS = {"pump", "orifice", "weir", "outlet"}


def release_setting_sign(kind: str) -> float:
    """Return d(SETTING)/d(release-intent) for one SWMM actuator type."""

    value = str(kind).strip().lower()
    if value not in _SUPPORTED_KINDS:
        raise ValueError(f"unsupported SWMM actuator kind for release semantics: {kind!r}")
    return -1.0 if value == "weir" else 1.0


def release_fraction_to_setting(kind: str, release_fraction: float) -> float:
    """Map a normalized desired release fraction to the actuator's SWMM SETTING coordinate."""

    release = float(np.clip(float(release_fraction), 0.0, 1.0))
    return float(1.0 - release) if str(kind).strip().lower() == "weir" else release


def graph_release_setting_signs(graph) -> np.ndarray:
    """Return one release-to-setting sign per graph actuator from frozen type indicators."""

    names = tuple(str(value) for value in getattr(graph, "actuator_physics_feature_names", ()))
    physics = np.asarray(getattr(graph, "actuator_physics", ()), dtype=np.float64)
    actuator_ids = tuple(str(value) for value in getattr(graph, "actuator_ids", ()))
    if physics.ndim != 2 or physics.shape[0] != len(actuator_ids):
        raise ValueError("graph actuator physics is not aligned with actuator IDs")
    type_columns = {
        kind: names.index(f"is_{kind}")
        for kind in ("pump", "orifice", "weir", "outlet")
        if f"is_{kind}" in names
    }
    if len(type_columns) != 4:
        raise ValueError("graph lacks complete pump/orifice/weir/outlet type indicators")
    result = np.empty(len(actuator_ids), dtype=np.float64)
    for row in range(len(actuator_ids)):
        kinds = [kind for kind, column in type_columns.items() if physics[row, column] > 0.5]
        if len(kinds) != 1:
            raise ValueError(f"actuator {actuator_ids[row]!r} has ambiguous SWMM type indicators")
        result[row] = release_setting_sign(kinds[0])
    return result
