from __future__ import annotations

from dataclasses import fields

from pathlib import Path

from typing import Any

import numpy as np

import torch

from .action_support_contract import DIRECT_TFV_ACTION_SUPPORT_CONTRACT

from .action_effect_model import (
    DIRECT_TFV_VALUE_CONTRACT,
    DirectFacilityTFVValueModel,
    DirectTFVValueDesign,
)

from .action_effect_training_contract import DIRECT_TFV_TRAINING_CONTRACT

from .input_normalization import InputNormalizationV60

DIRECT_TFV_RUNTIME_CHECKPOINT_CONTRACT = "PROJECT7_DIRECT_TFV_RUNTIME_CHECKPOINT_V3"

LEGACY_DIRECT_TFV_TRAINING_CONTRACT = "PROJECT7_DIRECT_TFV_CORE_TRAINING_V4"


def _design_from_payload(payload: dict[str, Any]) -> DirectTFVValueDesign:
    allowed = {field.name for field in fields(DirectTFVValueDesign)}
    values = {key: value for key, value in dict(payload).items() if key in allowed}
    design = DirectTFVValueDesign(**values)
    design.validate()
    return design


def _normalization(payload: dict[str, Any]) -> InputNormalizationV60:
    required = (
        "state_mean",
        "state_std",
        "rainfall_mean",
        "rainfall_std",
        "flow_mean",
        "flow_std",
    )
    missing = [name for name in required if name not in payload]
    if missing:
        raise ValueError(f"Direct-TFV checkpoint normalization lacks {missing}")
    arrays = {name: np.asarray(payload[name], dtype=np.float32) for name in required}
    for name, value in arrays.items():
        if value.size == 0 or not np.isfinite(value).all():
            raise ValueError(f"Direct-TFV checkpoint normalization {name} is invalid")
    return InputNormalizationV60(**arrays)


def load_direct_tfv_runtime_checkpoint(
    path: str | Path,
    *,
    graph: Any,
    device: torch.device,
) -> tuple[DirectFacilityTFVValueModel, InputNormalizationV60, dict[str, Any]]:
    # The exact-return bulk repeatedly creates short-lived frozen controllers.  Memory-map the
    # checkpoint on CPU so tensor storages are faulted in lazily instead of eagerly duplicating the
    # whole checkpoint in 16-GB host memory at every branch construction.
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(payload, dict):
        raise ValueError("Direct-TFV runtime checkpoint payload must be a mapping")
    if str(payload.get("contract")) != DIRECT_TFV_VALUE_CONTRACT:
        raise ValueError("Direct-TFV runtime checkpoint has the wrong model contract")
    training_contract = str(payload.get("training_contract"))
    if training_contract not in {
        DIRECT_TFV_TRAINING_CONTRACT,
        LEGACY_DIRECT_TFV_TRAINING_CONTRACT,
    }:
        raise ValueError(
            "Direct-TFV runtime requires the V4 legacy or current V5 training contract"
        )
    if str(payload.get("profile")) != "dev" or payload.get("development_only") is not True:
        raise ValueError("Direct-TFV runtime requires a full Development checkpoint")
    support = payload.get("action_support")
    if (
        not isinstance(support, dict)
        or str(support.get("contract")) != DIRECT_TFV_ACTION_SUPPORT_CONTRACT
    ):
        raise ValueError("Direct-TFV runtime checkpoint lacks current action-support evidence")
    if int(support.get("single_facility_coverage_count", -1)) != 109:
        raise ValueError(
            "Direct-TFV runtime requires 109/109 exact single-facility TrainFit coverage"
        )
    if tuple(str(value) for value in support.get("actuator_ids", ())) != tuple(
        str(value) for value in graph.actuator_ids
    ):
        raise ValueError("Direct-TFV runtime action-support actuator order differs from graph")
    design = _design_from_payload(dict(payload["model_design"]))
    model = DirectFacilityTFVValueModel(
        state_dim=int(payload["state_dim"]),
        rainfall_dim=int(payload["rainfall_dim"]),
        actuator_physics_dim=int(payload["actuator_physics_dim"]),
        target_scale_m3=float(payload["target_scale_m3"]),
        design=design,
    ).to(device)
    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Direct-TFV runtime checkpoint lacks model_state_dict")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    normalization = _normalization(dict(payload["normalization"]))

    # Runtime callers need model metadata/action support, not a second CPU copy of the parameters.
    # Drop the serialized state_dict after it has been copied into the frozen module.  This is a
    # memory-only optimization and does not change model weights, support, scoring, or policy lineage.
    runtime_payload = dict(payload)
    runtime_payload.pop("model_state_dict", None)
    runtime_payload["runtime_loader_contract"] = DIRECT_TFV_RUNTIME_CHECKPOINT_CONTRACT
    runtime_payload["runtime_training_contract_is_legacy"] = (
        training_contract == LEGACY_DIRECT_TFV_TRAINING_CONTRACT
    )
    runtime_payload["runtime_checkpoint_mmap"] = True
    runtime_payload["runtime_model_state_dict_retained"] = False
    del state_dict, payload
    return model, normalization, runtime_payload
