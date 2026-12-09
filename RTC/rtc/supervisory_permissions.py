from __future__ import annotations

import hashlib

import json

from pathlib import Path

from typing import Any, Mapping, Sequence

import numpy as np

NATIVE_SUPERVISORY_CONTROL_CONTRACT = "PROJECT7_NATIVE_SWMM_CONTROLS_82_OF_109_SUPERVISORY_MASK_V1"

PROJECT7_MODEL_ACTION_CHANNEL_COUNT = 109

PROJECT7_EXPECTED_SUPERVISORY_CONTROL_DIMENSION = 82

PROJECT7_EXPECTED_SUPERVISORY_KIND_COUNTS = {
    "pump": 57,
    "orifice": 16,
    "weir": 9,
}


def _normalize_kind_counts(value: Mapping[str, Any]) -> dict[str, int]:
    return {str(key).lower(): int(count) for key, count in value.items() if int(count) != 0}


def validate_native_supervisory_control(
    payload: Mapping[str, Any],
    *,
    actuator_ids: Sequence[str],
    expected_control_dimension: int | None = PROJECT7_EXPECTED_SUPERVISORY_CONTROL_DIMENSION,
    expected_kind_counts: Mapping[str, int] | None = PROJECT7_EXPECTED_SUPERVISORY_KIND_COUNTS,
) -> np.ndarray:
    if str(payload.get("contract", "")) != NATIVE_SUPERVISORY_CONTROL_CONTRACT:
        raise ValueError("wrong native supervisory-control contract")
    ids = tuple(str(value) for value in payload.get("actuator_ids", ()))
    expected_ids = tuple(str(value) for value in actuator_ids)
    if ids != expected_ids or len(ids) != PROJECT7_MODEL_ACTION_CHANNEL_COUNT:
        raise ValueError(
            "native supervisory-control actuator order differs from the 109-channel graph"
        )
    raw = np.asarray(payload.get("supervisory_mask", ()), dtype=np.int64).reshape(-1)
    if raw.shape != (PROJECT7_MODEL_ACTION_CHANNEL_COUNT,) or not np.all(np.isin(raw, (0, 1))):
        raise ValueError("native supervisory-control mask must contain 109 binary entries")
    mask = raw.astype(bool)
    dimension = int(mask.sum())
    if int(payload.get("supervisory_control_dimension", -1)) != dimension:
        raise ValueError("native supervisory-control dimension does not match its mask")
    if int(payload.get("passive_setting_channel_count", -1)) != int((~mask).sum()):
        raise ValueError("native passive-setting count does not match its mask")
    if expected_control_dimension is not None and dimension != int(expected_control_dimension):
        raise ValueError(
            f"current Project7 requires {int(expected_control_dimension)} supervisory facilities, got {dimension}"
        )
    if expected_kind_counts is not None:
        observed = _normalize_kind_counts(dict(payload.get("controlled_kind_counts", {})))
        expected = _normalize_kind_counts(expected_kind_counts)
        if observed != expected:
            raise ValueError(
                f"current Project7 supervisory type census differs: observed={observed} expected={expected}"
            )
    expected_sha = hashlib.sha256(np.ascontiguousarray(mask.astype(np.uint8)).tobytes()).hexdigest()
    if str(payload.get("supervisory_mask_sha256", "")).lower() != expected_sha:
        raise ValueError("native supervisory-control mask SHA is inconsistent")
    controlled = tuple(str(value) for value in payload.get("controlled_actuator_ids", ()))
    passive = tuple(str(value) for value in payload.get("passive_setting_channel_ids", ()))
    expected_controlled = tuple(
        value for value, enabled in zip(ids, mask.tolist(), strict=True) if enabled
    )
    expected_passive = tuple(
        value for value, enabled in zip(ids, mask.tolist(), strict=True) if not enabled
    )
    if controlled != expected_controlled or passive != expected_passive:
        raise ValueError("native supervisory-control ID lists differ from the frozen mask/order")
    return mask


def load_native_supervisory_control(
    path: str | Path,
    *,
    actuator_ids: Sequence[str],
    expected_control_dimension: int | None = PROJECT7_EXPECTED_SUPERVISORY_CONTROL_DIMENSION,
    expected_kind_counts: Mapping[str, int] | None = PROJECT7_EXPECTED_SUPERVISORY_KIND_COUNTS,
) -> tuple[dict[str, Any], np.ndarray]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("native supervisory-control artifact must contain one JSON object")
    mask = validate_native_supervisory_control(
        payload,
        actuator_ids=actuator_ids,
        expected_control_dimension=expected_control_dimension,
        expected_kind_counts=expected_kind_counts,
    )
    return payload, mask
