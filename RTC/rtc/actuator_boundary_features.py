from __future__ import annotations

from dataclasses import dataclass

import math

from typing import Any

import numpy as np

import torch

from .return_action_encoding import encode_policy_return_action_token

from .candidate_source_contract import CURRENT_THREE_FAMILY_SOURCES


@dataclass(frozen=True)
class FacilityBoundaryPartsV20:
    """One zero-anchored facility-resolved candidate feature vector."""

    feature: torch.Tensor


def _tensor(value: Any, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(value, dtype=dtype, device=device)


def _normalize_inputs(
    *,
    current_state: torch.Tensor,
    rainfall_scenarios: torch.Tensor,
    previous_actuator_flow: torch.Tensor,
    normalization: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = current_state.dtype
    device = current_state.device
    state_mean = _tensor(normalization.state_mean, dtype=dtype, device=device)
    state_std = _tensor(normalization.state_std, dtype=dtype, device=device).clamp_min(1.0e-6)
    rain_mean = _tensor(normalization.rainfall_mean, dtype=dtype, device=device)
    rain_std = _tensor(normalization.rainfall_std, dtype=dtype, device=device).clamp_min(1.0e-6)
    flow_mean = _tensor(normalization.flow_mean, dtype=dtype, device=device)
    flow_std = _tensor(normalization.flow_std, dtype=dtype, device=device).clamp_min(1.0e-6)
    return (
        (current_state - state_mean) / state_std,
        (rainfall_scenarios - rain_mean) / rain_std,
        (previous_actuator_flow.reshape(-1) - flow_mean) / flow_std,
    )


def _weighted_pair(
    values: torch.Tensor,
    signed_weight: torch.Tensor,
    absolute_weight: torch.Tensor,
) -> torch.Tensor:
    if values.ndim == 1:
        values = values[:, None]
    signed = torch.sum(values * signed_weight[:, None], dim=0)
    absolute = torch.sum(values * absolute_weight[:, None], dim=0)
    return torch.cat((signed, absolute), dim=0)


def build_facility_boundary_parts_v20(
    *,
    step2_model: torch.nn.Module,
    normalization: Any,
    graph: Any,
    current_state: torch.Tensor,
    rainfall_scenarios: torch.Tensor,
    previous_actuator_flow: torch.Tensor,
    active_target: torch.Tensor,
    candidate_target: torch.Tensor,
    candidate_source: str,
    supervisory_mask: np.ndarray | torch.Tensor,
    target_scale_m3: float,
) -> FacilityBoundaryPartsV20:
    """Build spatially aligned candidate-minus-HOLD features from frozen Step2 decomposition."""
    if current_state.ndim != 2:
        raise ValueError("V20 current_state must be [node,state_feature]")
    if rainfall_scenarios.ndim != 4:
        raise ValueError("V20 rainfall_scenarios must be [scenario,H,node,rain_feature]")
    if tuple(previous_actuator_flow.reshape(-1).shape) != (109,):
        raise ValueError("V20 previous_actuator_flow must contain 109 channels")
    if tuple(active_target.shape) != (109,) or tuple(candidate_target.shape) != (109,):
        raise ValueError("V20 active/candidate target must be [109]")
    if any(parameter.requires_grad for parameter in step2_model.parameters()):
        raise ValueError("V20 feature extraction requires frozen Step2")
    mask = torch.as_tensor(
        supervisory_mask,
        dtype=torch.bool,
        device=candidate_target.device,
    ).reshape(-1)
    if tuple(mask.shape) != (109,) or int(mask.sum()) != 82:
        raise ValueError("V20 requires the frozen 82/109 supervisory mask")
    passive = ~mask
    if bool(torch.any(torch.abs(candidate_target[passive] - active_target[passive]) > 1.0e-7)):
        raise ValueError("V20 candidate changed a passive/reference-only channel")
    allowed = tuple(CURRENT_THREE_FAMILY_SOURCES)
    if str(candidate_source) not in allowed:
        raise ValueError(f"V20 received non-current candidate family: {candidate_source}")
    scale = float(target_scale_m3)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("V20 target scale must be finite and positive")

    delta_all = candidate_target - active_target
    delta = delta_all[mask]
    abs_delta = torch.abs(delta)
    action_mass = torch.sum(abs_delta)
    dtype = current_state.dtype
    device = current_state.device
    if float(action_mass.detach().cpu()) <= 1.0e-9:
        state_width = int(current_state.shape[-1])
        rain_width = int(rainfall_scenarios.shape[-1])
        embed_width = int(step2_model.actuator_embedding.embedding_dim)
        scalar_width = 18 + len(allowed)
        local_width = 4 * state_width + 4 * rain_width + 2 * embed_width
        return FacilityBoundaryPartsV20(
            feature=torch.zeros(scalar_width + local_width, dtype=dtype, device=device)
        )

    signed_weight = torch.zeros(109, dtype=dtype, device=device)
    absolute_weight = torch.zeros(109, dtype=dtype, device=device)
    signed_weight[mask] = delta / action_mass
    absolute_weight[mask] = abs_delta / action_mass

    state_norm, rain_norm, flow_norm = _normalize_inputs(
        current_state=current_state,
        rainfall_scenarios=rainfall_scenarios,
        previous_actuator_flow=previous_actuator_flow,
        normalization=normalization,
    )
    scenarios = int(rain_norm.shape[0])
    horizon = int(rain_norm.shape[1])
    state_batch = state_norm[None].expand(scenarios, -1, -1)
    flow_batch = flow_norm[None].expand(scenarios, -1)
    active_batch = active_target[None].expand(scenarios, -1)
    candidate_batch = candidate_target[None].expand(scenarios, -1)
    reference, encoded = encode_policy_return_action_token(
        active_batch,
        candidate_batch,
        horizon_steps=horizon,
        first_action_steps=2,
    )
    upstream = torch.as_tensor(graph.actuator_upstream, dtype=torch.long, device=device)
    downstream = torch.as_tensor(graph.actuator_downstream, dtype=torch.long, device=device)
    physics = torch.as_tensor(graph.actuator_physics, dtype=dtype, device=device)

    with torch.no_grad():
        output = step2_model(
            current_state=state_batch,
            rainfall=rain_norm,
            reference_settings=reference,
            candidate_settings=encoded,
            previous_actuator_flow=flow_batch,
            actuator_upstream=upstream,
            actuator_downstream=downstream,
            actuator_physics=physics,
        )
    facility_effect = output.facility_main_effect_m3.reshape(scenarios, 109).mean(dim=0) / scale
    interaction = output.interaction_residual_m3.reshape(scenarios).mean() / scale
    total = output.total_delta_tfv_m3.reshape(scenarios).mean() / scale
    activity = output.action_activity.reshape(scenarios, 109).mean(dim=0)

    local_up_state = state_norm[upstream]
    local_down_state = state_norm[downstream]
    rain_node = rain_norm.mean(dim=(0, 1))
    local_up_rain = rain_node[upstream]
    local_down_rain = rain_node[downstream]
    ids = torch.arange(109, device=device)
    embedding = step2_model.actuator_embedding(ids).to(dtype=dtype)

    changed = abs_delta > 1.0e-7
    changed_fraction = torch.count_nonzero(changed).to(dtype) / 82.0
    mean_abs = abs_delta.mean()
    max_abs = abs_delta.amax()
    rms = torch.sqrt(torch.mean(torch.square(delta)).clamp_min(0.0))
    signed_mean = delta.mean()
    positive_mean = torch.clamp(delta, min=0.0).mean()
    negative_mean = torch.clamp(-delta, min=0.0).mean()
    main_active = facility_effect[mask]
    main_positive = torch.clamp(main_active, min=0.0).sum()
    main_negative = torch.clamp(-main_active, min=0.0).sum()
    main_abs = torch.abs(main_active).sum()
    weighted_main_signed = torch.sum(facility_effect * signed_weight)
    weighted_main_abs = torch.sum(facility_effect * absolute_weight)
    weighted_flow_signed = torch.sum(flow_norm * signed_weight) * rms
    weighted_flow_abs = torch.sum(flow_norm * absolute_weight) * rms
    weighted_activity = torch.sum(activity * absolute_weight)
    family = torch.zeros(len(allowed), dtype=dtype, device=device)
    family[allowed.index(str(candidate_source))] = rms

    scalar = torch.cat(
        (
            torch.stack(
                (
                    total,
                    interaction,
                    facility_effect.sum(),
                    main_positive,
                    main_negative,
                    main_abs,
                    weighted_main_signed,
                    weighted_main_abs,
                    changed_fraction * rms,
                    mean_abs,
                    max_abs,
                    rms,
                    signed_mean,
                    positive_mean,
                    negative_mean,
                    weighted_flow_signed,
                    weighted_flow_abs,
                    weighted_activity,
                )
            ),
            family,
        ),
        dim=0,
    )
    local = (
        torch.cat(
            (
                _weighted_pair(local_up_state, signed_weight, absolute_weight),
                _weighted_pair(local_down_state, signed_weight, absolute_weight),
                _weighted_pair(local_up_rain, signed_weight, absolute_weight),
                _weighted_pair(local_down_rain, signed_weight, absolute_weight),
                _weighted_pair(embedding, signed_weight, absolute_weight),
            ),
            dim=0,
        )
        * rms
    )
    feature = torch.cat((scalar, local), dim=0)
    if not bool(torch.isfinite(feature).all()):
        raise RuntimeError("V20 facility-resolved feature contains non-finite values")
    return FacilityBoundaryPartsV20(feature=feature)
