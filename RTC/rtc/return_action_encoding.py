from __future__ import annotations

import math

from typing import Any, Mapping

import torch

DIRECT_TFV_POLICY_RETURN_ESTIMAND = (
    "EXECUTE_CANDIDATE_H10_THEN_FROZEN_POLICY_VS_HOLD_H10_THEN_SAME_FROZEN_POLICY"
)

DIRECT_TFV_POLICY_RETURN_ACTION_ENCODING = "H10_CANDIDATE_THEN_H350_HOLD_ACTION_TOKEN_V1"

DIRECT_TFV_POLICY_RETURN_ADMISSION_CONTRACT = (
    "PROJECT7_DIRECT_TFV_RECEDING_POLICY_RETURN_ONE_SIDED_ADMISSION_V2_H10_ACTION_TOKEN"
)

DIRECT_TFV_POLICY_RETURN_NORMALIZATION = "SQRT_ACTUAL_FIRST_MOVE_CHANGED_FACILITY_COUNT"


def _finite(value: Any, *, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _scale(changed_facility_count: int) -> float:
    count = int(changed_facility_count)
    if count <= 0 or count > 109:
        raise ValueError("policy-return calibration requires changed-facility count in [1,109]")
    return math.sqrt(float(count))


def encode_policy_return_action_token(
    active_target: torch.Tensor,
    candidate_target: torch.Tensor,
    *,
    horizon_steps: int = 72,
    first_action_steps: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode HOLD reference and the executable H10 intervention for the value model."""
    active = active_target
    candidate = candidate_target
    if active.ndim == 1:
        active = active.unsqueeze(0)
    if candidate.ndim == 1:
        candidate = candidate.unsqueeze(0)
    if active.ndim != 2 or candidate.ndim != 2 or tuple(active.shape) != tuple(candidate.shape):
        raise ValueError("policy-return action targets must be aligned [B,109] tensors")
    if int(active.shape[1]) != 109:
        raise ValueError("policy-return action encoding requires 109 actuators")
    if int(horizon_steps) <= 0 or not 0 < int(first_action_steps) <= int(horizon_steps):
        raise ValueError("invalid policy-return action-token horizon")
    if active.device != candidate.device:
        raise ValueError("policy-return active/candidate targets must share a device")
    if not bool(torch.isfinite(active).all()) or not bool(torch.isfinite(candidate).all()):
        raise ValueError("policy-return action targets contain non-finite values")
    reference = active[:, None, :].expand(-1, int(horizon_steps), -1).clone()
    encoded = reference.clone()
    encoded[:, : int(first_action_steps), :] = candidate[:, None, :]
    return reference, encoded


def policy_return_margin_m3(calibration: Mapping[str, Any], changed_facility_count: int) -> float:
    if str(calibration.get("contract", "")) != DIRECT_TFV_POLICY_RETURN_ADMISSION_CONTRACT:
        raise ValueError("wrong policy-return admission contract")
    if str(calibration.get("estimand", "")) != DIRECT_TFV_POLICY_RETURN_ESTIMAND:
        raise ValueError("wrong policy-return execution estimand")
    if (
        str(calibration.get("action_encoding_contract", ""))
        != DIRECT_TFV_POLICY_RETURN_ACTION_ENCODING
    ):
        raise ValueError("wrong policy-return H10 action encoding")
    if str(calibration.get("normalization", "")) != DIRECT_TFV_POLICY_RETURN_NORMALIZATION:
        raise ValueError("wrong policy-return residual normalization")
    q = _finite(
        calibration.get("normalized_residual_conformal_upper"),
        label="policy-return conformal upper",
    )
    if q < 0.0:
        raise ValueError("policy-return conformal upper must be non-negative")
    return float(q * _scale(int(changed_facility_count)))
