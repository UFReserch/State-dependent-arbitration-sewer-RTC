from __future__ import annotations

import hashlib

from typing import Any, Mapping, Sequence

import numpy as np

DIRECT_TFV_SEQUENCE_SUPPORT_CONTRACT = "PROJECT7_DIRECT_TFV_D3_HOLD_JOINT_SEQUENCE_SUPPORT_V1"

SEQUENCE_SUPPORT_METRICS = (
    "first_block_l1",
    "h120_l1",
    "h120_total_variation_l1",
)

SUPPORTED_SEQUENCE_QUANTILES = ("q90", "q95", "q99")


def _mask_array(
    supervisory_mask: Sequence[bool] | np.ndarray | None, actuator_count: int
) -> np.ndarray:
    if supervisory_mask is None:
        return np.ones(int(actuator_count), dtype=bool)
    mask = np.asarray(supervisory_mask, dtype=bool).reshape(-1)
    if mask.shape != (int(actuator_count),) or int(mask.sum()) <= 0:
        raise ValueError(
            "sequence support supervisory mask has the wrong shape or no enabled channel"
        )
    return mask


def validate_direct_tfv_sequence_support(
    payload: Mapping[str, Any],
    *,
    actuator_ids: Sequence[str],
    step2_checkpoint_sha256: str | None = None,
    supervisory_mask: Sequence[bool] | np.ndarray | None = None,
    supervisory_control_contract: str | None = None,
) -> None:
    if str(payload.get("contract")) != DIRECT_TFV_SEQUENCE_SUPPORT_CONTRACT:
        raise ValueError("wrong Direct-TFV joint-sequence support contract")
    if payload.get("development_only") is not True or payload.get("label_independent") is not True:
        raise ValueError(
            "Direct-TFV sequence support must be label-independent Development evidence"
        )
    if str(payload.get("reference_semantics", "")) != "HOLD_ACTIVE_TARGET_H360":
        raise ValueError("Direct-TFV sequence support has the wrong reference semantics")
    ids = tuple(str(value) for value in payload.get("actuator_ids", ()))
    expected = tuple(str(value) for value in actuator_ids)
    if ids != expected or len(ids) != 109:
        raise ValueError("Direct-TFV sequence-support actuator order differs from the graph")
    if (
        int(payload.get("control_block_steps", -1)) != 2
        or int(payload.get("free_control_blocks", -1)) != 12
    ):
        raise ValueError(
            "Direct-TFV sequence support does not match the frozen 10-min/H120 contract"
        )
    if int(payload.get("joint_branch_count", 0)) <= 0:
        raise ValueError("Direct-TFV sequence support contains no joint branches")

    if supervisory_mask is not None:
        mask = _mask_array(supervisory_mask, len(ids))
        stored = np.asarray(payload.get("supervisory_mask", ()), dtype=np.int64).reshape(-1)
        if stored.shape != (109,) or not np.array_equal(stored.astype(bool), mask):
            raise ValueError(
                "Direct-TFV sequence support was not built on the current supervisory mask"
            )
        expected_sha = hashlib.sha256(
            np.ascontiguousarray(mask.astype(np.uint8)).tobytes()
        ).hexdigest()
        if str(payload.get("supervisory_mask_sha256", "")).lower() != expected_sha:
            raise ValueError("Direct-TFV sequence support supervisory-mask SHA mismatch")
        if int(payload.get("supervisory_control_dimension", -1)) != int(mask.sum()):
            raise ValueError("Direct-TFV sequence support control dimension mismatch")
    if supervisory_control_contract is not None:
        if str(payload.get("supervisory_control_contract", "")) != str(
            supervisory_control_contract
        ):
            raise ValueError(
                "Direct-TFV sequence support uses another supervisory-control contract"
            )

    for metric in ("joint_changed_facility_count", *SEQUENCE_SUPPORT_METRICS):
        maximum = float(payload.get(f"{metric}_max", float("nan")))
        if not np.isfinite(maximum) or maximum <= 0.0:
            raise ValueError(f"Direct-TFV sequence support has invalid {metric}_max")
        for quantile in SUPPORTED_SEQUENCE_QUANTILES:
            value = float(payload.get(f"{metric}_{quantile}", float("nan")))
            if not np.isfinite(value) or value <= 0.0 or value > maximum + 1.0e-9:
                raise ValueError(f"Direct-TFV sequence support has invalid {metric}_{quantile}")
    if step2_checkpoint_sha256 is not None:
        lineage = payload.get("lineage")
        if not isinstance(lineage, Mapping):
            raise ValueError("Direct-TFV sequence support lacks checkpoint lineage")
        trained = str(lineage.get("step2_checkpoint_sha256", "")).lower()
        if trained != str(step2_checkpoint_sha256).lower():
            raise ValueError(
                "Direct-TFV sequence support was built for a different Step2 checkpoint"
            )


def sequence_support_limit(payload: Mapping[str, Any], metric: str, quantile: str) -> float:
    if metric not in SEQUENCE_SUPPORT_METRICS:
        raise ValueError(f"unknown Direct-TFV sequence-support metric: {metric}")
    if quantile not in SUPPORTED_SEQUENCE_QUANTILES:
        raise ValueError(f"unsupported Direct-TFV sequence-support quantile: {quantile}")
    value = float(payload[f"{metric}_{quantile}"])
    maximum = float(payload[f"{metric}_max"])
    return float(min(value, maximum))


def changed_facility_support_limit(payload: Mapping[str, Any], quantile: str = "q95") -> int:
    if quantile not in SUPPORTED_SEQUENCE_QUANTILES:
        raise ValueError(f"unsupported changed-facility support quantile: {quantile}")
    value = float(payload[f"joint_changed_facility_count_{quantile}"])
    maximum = float(payload["joint_changed_facility_count_max"])
    dimension = int(payload.get("supervisory_control_dimension", 109))
    return max(1, min(dimension, int(np.ceil(min(value, maximum)))))
