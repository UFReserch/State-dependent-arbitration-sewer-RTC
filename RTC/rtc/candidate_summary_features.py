from __future__ import annotations

import math

from typing import Sequence

import numpy as np

import torch

from .candidate_source_contract import CURRENT_THREE_FAMILY_SOURCES

QUERY_MARGIN_CONTEXT_DIM = 11

QUERY_MARGIN_CANDIDATE_DIM = 9


def _finite_tensor(value: torch.Tensor, *, label: str) -> torch.Tensor:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{label} contains non-finite values")
    return value


def _summary4(value: torch.Tensor) -> torch.Tensor:
    flat = value.reshape(-1)
    return torch.stack((flat.mean(), flat.std(unbiased=False), flat.amax(), flat.amin()))


def build_query_margin_features(
    *,
    current_state: torch.Tensor,
    rainfall_scenarios: torch.Tensor,
    previous_actuator_flow: torch.Tensor,
    active_target: torch.Tensor,
    candidate_targets: torch.Tensor,
    base_step2_scores_m3: torch.Tensor,
    candidate_sources: Sequence[str],
    supervisory_mask: torch.Tensor | np.ndarray,
    target_scale_m3: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build causal fixed-width context/candidate features for one same-prefix query."""
    target = candidate_targets
    if target.ndim != 2 or int(target.shape[1]) != 109 or not 1 <= int(target.shape[0]) <= 3:
        raise ValueError("query-margin features require 1--3 candidate targets [K,109]")
    k = int(target.shape[0])
    if len(candidate_sources) != k:
        raise ValueError("candidate source count does not match query cardinality")
    if tuple(active_target.shape) != (109,):
        raise ValueError("active_target must be [109]")
    if tuple(previous_actuator_flow.shape) not in {(109,), (1, 109)}:
        raise ValueError("previous_actuator_flow must contain 109 channels")
    if int(base_step2_scores_m3.numel()) != k:
        raise ValueError("base Step2 score count does not match candidates")
    if not math.isfinite(float(target_scale_m3)) or float(target_scale_m3) <= 0.0:
        raise ValueError("target_scale_m3 must be finite and positive")
    mask = torch.as_tensor(supervisory_mask, dtype=torch.bool, device=target.device).reshape(-1)
    if tuple(mask.shape) != (109,) or int(mask.sum()) != 82:
        raise ValueError("query-margin features require the frozen 82/109 supervisory mask")
    passive = ~mask
    if bool(torch.any(torch.abs(target[:, passive] - active_target[None, passive]) > 1.0e-7)):
        raise ValueError("query-margin candidate changed a passive model channel")

    state4 = _summary4(current_state)
    rain4 = _summary4(rainfall_scenarios)
    flow = previous_actuator_flow.reshape(-1)
    flow3 = torch.stack((flow.mean(), flow.std(unbiased=False), torch.abs(flow).amax()))
    context = torch.cat((state4, rain4, flow3)).to(dtype=target.dtype, device=target.device)
    if tuple(context.shape) != (QUERY_MARGIN_CONTEXT_DIM,):
        raise RuntimeError("query-margin context feature dimension drifted")

    delta = target - active_target[None]
    changed = torch.count_nonzero(torch.abs(delta[:, mask]) > 1.0e-7, dim=1).to(target.dtype)
    active_delta = delta[:, mask]
    mean_abs = torch.mean(torch.abs(active_delta), dim=1)
    max_abs = torch.amax(torch.abs(active_delta), dim=1)
    rms = torch.sqrt(torch.mean(torch.square(active_delta), dim=1).clamp_min(0.0))
    base = base_step2_scores_m3.reshape(-1).to(dtype=target.dtype, device=target.device) / float(
        target_scale_m3
    )
    family = torch.zeros((k, 3), dtype=target.dtype, device=target.device)
    allowed = tuple(CURRENT_THREE_FAMILY_SOURCES)
    for row, source in enumerate(candidate_sources):
        if str(source) not in allowed:
            raise ValueError(f"query-margin received non-current candidate family: {source}")
        family[row, allowed.index(str(source))] = 1.0
    candidate = torch.cat(
        (
            base[:, None],
            (changed / 82.0)[:, None],
            mean_abs[:, None],
            max_abs[:, None],
            rms[:, None],
            family,
            torch.ones((k, 1), dtype=target.dtype, device=target.device),
        ),
        dim=1,
    )
    if tuple(candidate.shape) != (k, QUERY_MARGIN_CANDIDATE_DIM):
        raise RuntimeError("query-margin candidate feature dimension drifted")
    return _finite_tensor(context, label="query context"), _finite_tensor(
        candidate, label="query candidate features"
    )
