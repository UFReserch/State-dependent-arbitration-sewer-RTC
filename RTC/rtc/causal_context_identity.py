from __future__ import annotations

import hashlib

import json

from typing import Iterable

import numpy as np

CONTEXT_KEYS = (
    "current_state",
    "rainfall_scenarios",
    "active_target",
    "previous_actuator_flow",
)


def _sha_bytes(parts: Iterable[bytes]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part)
    return digest.hexdigest()


def _array_bytes(value: np.ndarray) -> bytes:
    array = np.ascontiguousarray(value)
    return (
        str(array.dtype).encode("utf-8")
        + b"|"
        + json.dumps(list(array.shape), separators=(",", ":")).encode("utf-8")
        + b"|"
        + array.tobytes(order="C")
    )


def causal_context_sha256(context: dict[str, np.ndarray]) -> str:
    return _sha_bytes(
        key.encode("utf-8") + b"\0" + _array_bytes(np.asarray(context[key])) for key in CONTEXT_KEYS
    )


def action_sha256(target: np.ndarray) -> str:
    target32 = np.ascontiguousarray(np.asarray(target, dtype=np.float32).reshape(-1))
    return hashlib.sha256(target32.tobytes(order="C")).hexdigest()


def normalize_context(context: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
    try:
        state = np.asarray(context["current_state"]).copy()
        rain = np.asarray(context["rainfall_scenarios"]).copy()
        active = np.asarray(context["active_target"]).reshape(-1).copy()
        flow = np.asarray(context["previous_actuator_flow"]).reshape(-1).copy()
    except (KeyError, TypeError, ValueError):
        return None
    if state.ndim == 3 and state.shape[0] == 1:
        state = state[0]
    if rain.ndim == 5 and rain.shape[0] == 1:
        rain = rain[0]
    if (
        state.ndim != 2
        or rain.ndim != 4
        or active.shape != (109,)
        or flow.shape != (109,)
        or not all(np.isfinite(value).all() for value in (state, rain, active, flow))
    ):
        return None
    return {
        "current_state": state,
        "rainfall_scenarios": rain,
        "active_target": active,
        "previous_actuator_flow": flow,
    }
