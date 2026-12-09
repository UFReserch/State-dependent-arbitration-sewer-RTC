from __future__ import annotations

from pathlib import Path

import time

from typing import Any, Mapping

import numpy as np

import torch

from .return_action_encoding import (
    DIRECT_TFV_POLICY_RETURN_ACTION_ENCODING,
    DIRECT_TFV_POLICY_RETURN_ESTIMAND,
)

from .hybrid_candidate_generation import (
    DIRECT_TFV_H10_PROBE_GENERATOR_CONTRACT,
    DIRECT_TFV_POLICY_RETURN_PORTFOLIO_CONTRACT,
    build_hybrid_policy_return_portfolio,
)

from .learned_candidate_generation import score_h10_first_action_targets

from .candidate_summary_features import build_query_margin_features

from .actuator_boundary_features import (
    build_facility_boundary_parts_v20,
)

from .candidate_boundary_model import (
    BOUNDARY_ZERO,
    DIRECT_TFV_SELECTED_BOUNDARY_V21_CHECKPOINT_CONTRACT,
    SelectedBoundaryCalibratorV21,
    SelectedBoundaryPreprocessorV21,
    build_selected_portfolio_feature_v21,
)

from .engineering_constraints import (
    changed_facility_support_limit,
    validate_direct_tfv_sequence_support,
)

from .supported_receding_horizon import DirectTFVMPCDesignV4, DirectTFVRecedingMPCV4

from .candidate_portfolio_base import DirectTFVMPCResultV12

from .hybrid_candidate_base import DirectTFVHybridPolicyReturnMPCV13

OPERATIONAL_V21_RUNTIME_CONTRACT = "PROJECT7_OPERATIONAL_DEVELOPMENT_V21_RAW_BOUNDARY_RTC_V1"

OPERATIONAL_RAW_BOUNDARY_ADMISSION = "DEVELOPMENT_RAW_V21_ZERO_BOUNDARY_NO_CONFORMAL"

CURRENT_THREE_FAMILY_PORTFOLIO = (
    "STEP2_H10_PROBE_SCALE_0.50",
    "STEP2_H10_PROBE_SCALE_1.00",
    "TYPE_AWARE_HYDRAULIC_PRESSURE",
)


def load_v21_calibrator(
    path: str | Path, *, device: torch.device
) -> tuple[SelectedBoundaryCalibratorV21, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if (
        not isinstance(payload, dict)
        or payload.get("contract") != DIRECT_TFV_SELECTED_BOUNDARY_V21_CHECKPOINT_CONTRACT
    ):
        raise ValueError("operational V21 runtime requires the V21 selected-boundary checkpoint")
    if payload.get("development_only") is not True:
        raise ValueError("V21 checkpoint must remain Development-only")
    pre = SelectedBoundaryPreprocessorV21(
        feature_scale=torch.as_tensor(payload["feature_scale"], dtype=torch.float32, device=device),
        components=torch.as_tensor(payload["svd_components"], dtype=torch.float32, device=device),
    )
    model = SelectedBoundaryCalibratorV21(
        preprocessor=pre,
        boundary_weight=torch.as_tensor(
            payload["boundary_weight"], dtype=torch.float32, device=device
        ),
        magnitude_weight=torch.as_tensor(
            payload["magnitude_weight"], dtype=torch.float32, device=device
        ),
        target_scale_m3=float(payload["target_scale_m3"]),
    ).to(device)
    model.eval()
    return model, payload


class DirectTFVOperationalV21MPC(DirectTFVHybridPolicyReturnMPCV13):
    policy_mode = "operational_development_v21_selected_boundary"
    policy_mode_contract = OPERATIONAL_V21_RUNTIME_CONTRACT

    def __init__(
        self,
        *,
        model: Any,
        graph: Any,
        normalization: Any,
        action_support: Mapping[str, Any],
        sequence_support: Mapping[str, Any],
        supervisory_mask: np.ndarray,
        policy_return_model: Any,
        policy_return_normalization: Any,
        rank_adapter: Any,
        boundary_calibrator: SelectedBoundaryCalibratorV21,
        continuation_policy_sha256: str,
        design: DirectTFVMPCDesignV4,
        proposal_probe_chunk_size: int = 24,
    ) -> None:
        # Intentionally bypass V13's calibrated-admission constructor. This lane is raw-boundary
        # Development only and is forbidden from Policy Lock.
        DirectTFVRecedingMPCV4.__init__(
            self,
            model=model,
            graph=graph,
            normalization=normalization,
            action_support=action_support,
            design=design,
        )
        mask = np.asarray(supervisory_mask, dtype=bool).reshape(-1)
        if mask.shape != (109,) or int(mask.sum()) != 82:
            raise ValueError("operational V21 runtime requires frozen 82/109 supervisory geometry")
        validate_direct_tfv_sequence_support(
            sequence_support, actuator_ids=graph.actuator_ids, supervisory_mask=mask
        )
        self.sequence_support = dict(sequence_support)
        self.supervisory_mask = mask
        self.supervisory_control_dimension = 82
        self.policy_return_model = policy_return_model
        self.policy_return_model.eval()
        self.policy_return_normalization = policy_return_normalization
        self.rank_adapter = rank_adapter
        self.rank_adapter.eval()
        self.boundary_calibrator = boundary_calibrator
        self.boundary_calibrator.eval()
        self.policy_return_parent_continuation_sha256 = str(continuation_policy_sha256).lower()
        self.proposal_probe_chunk_size = int(proposal_probe_chunk_size)
        self.projected_gradient_steps = 1
        self.projected_gradient_step_fraction = 0.25

    def _hold_result(
        self, *, started: float, active_target: torch.Tensor, learned: Any
    ) -> DirectTFVMPCResultV12:
        hold = (
            active_target.reshape(1, 109)
            .expand(int(self.design.prediction_horizon_steps), -1)
            .detach()
        )
        return DirectTFVMPCResultV12(
            settings=hold,
            optimized_candidate_settings=hold,
            predicted_delta_tfv_m3=0.0,
            raw_optimized_predicted_delta_tfv_m3=0.0,
            selected_source="LATCH_PREVIOUS_TARGET_EMPTY_OPERATIONAL_V21_PORTFOLIO",
            candidate_valid=False,
            admission_margin_m3=0.0,
            admission_upper_bound_m3=0.0,
            admission_margin_kind="development_raw_v21_zero_boundary",
            admission_passed=False,
            calibrated_admission_contract=OPERATIONAL_RAW_BOUNDARY_ADMISSION,
            elapsed_seconds=float(time.perf_counter() - started),
            screened_facility_count=82,
            predicted_beneficial_facility_count=int(learned.predicted_beneficial_facility_count),
            active_facility_count=0,
            active_facility_ids=(),
            active_facility_screening_scores_m3=learned.facility_best_scores_m3,
            first_move_changed_facility_count=0,
            maximum_support_ratio=0.0,
            joint_sequence_support_quantile="q95",
            joint_sequence_first_block_l1=0.0,
            joint_sequence_h120_l1=0.0,
            joint_sequence_h120_total_variation_l1=0.0,
            joint_sequence_support_max_ratio=0.0,
            joint_sequence_support_binding=False,
            policy_return_predicted_delta_tfv_m3=0.0,
            policy_return_margin_m3=0.0,
            policy_return_upper_bound_m3=0.0,
            policy_return_admission_passed=False,
            policy_return_admission_contract=OPERATIONAL_RAW_BOUNDARY_ADMISSION,
            policy_return_estimand=DIRECT_TFV_POLICY_RETURN_ESTIMAND,
            policy_return_parent_continuation_sha256=self.policy_return_parent_continuation_sha256,
            policy_return_portfolio_contract=DIRECT_TFV_POLICY_RETURN_PORTFOLIO_CONTRACT,
            policy_return_portfolio_candidate_count=0,
            policy_return_portfolio_selected_source="HOLD",
            policy_return_portfolio_sources=(),
            policy_return_portfolio_scores_m3=(),
            policy_return_portfolio_upper_bounds_m3=(),
            policy_return_portfolio_base_step2_scores_m3=(),
            h10_probe_generator_contract=DIRECT_TFV_H10_PROBE_GENERATOR_CONTRACT,
            h10_probe_count=int(learned.probe_count),
            policy_mode=self.policy_mode,
            policy_mode_contract=self.policy_mode_contract,
            refined_first_move_semantics=DIRECT_TFV_POLICY_RETURN_ACTION_ENCODING,
            refined_first_move_changed_facility_count=0,
            refined_first_move_changed_facility_ids=(),
            optimizer_success=True,
            optimizer_steps=0,
            optimizer_starts=0,
            gradient_norm=0.0,
            scipy_message="NOT_USED_OPERATIONAL_V21_FINITE_PORTFOLIO",
        )

    def optimize(self, **kwargs: Any) -> DirectTFVMPCResultV12:
        started = time.perf_counter()
        active_target = kwargs.get("active_target")
        if not isinstance(active_target, torch.Tensor) or tuple(active_target.shape) != (109,):
            raise ValueError("operational V21 requires active_target [109]")
        current_state = kwargs["current_state"]
        rainfall = kwargs["rainfall"]
        flow = kwargs["previous_actuator_flow"]
        if tuple(flow.shape) != (1, 109):
            raise ValueError("operational V21 requires previous_actuator_flow [1,109]")

        ceiling = changed_facility_support_limit(self.sequence_support, "q95")
        hybrid = build_hybrid_policy_return_portfolio(
            model=self.model,
            normalization=self.normalization,
            graph=self.graph,
            current_state=current_state,
            rainfall_scenarios=rainfall,
            previous_actuator_flow=flow,
            active_target=active_target,
            first_radius=self.first_radius,
            max_changed_facilities=ceiling,
            max_delta_per_update=float(self.design.max_setting_delta_per_update),
            probe_chunk_size=self.proposal_probe_chunk_size,
            supervisory_mask=self.supervisory_mask,
            include_projected_gradient_ablation=False,
        )
        learned = hybrid.learned_probe
        evaluated: list[dict[str, Any]] = []
        seen: set[bytes] = set()
        passive = torch.as_tensor(
            ~self.supervisory_mask, dtype=torch.bool, device=active_target.device
        )
        for proposal in hybrid.candidates:
            target, sequence, changed, diagnostics = self._h10_supported_target(
                proposal.target, active_target
            )
            if changed <= 0:
                continue
            if bool(torch.any(torch.abs(target[passive] - active_target[passive]) > 1.0e-7)):
                raise RuntimeError("operational V21 candidate changed a passive channel")
            key = target.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
            if key in seen:
                continue
            seen.add(key)
            raw_rank = float(
                self._score_policy_return_target(
                    current_state=current_state,
                    rainfall=rainfall,
                    previous_actuator_flow=flow,
                    active_target=active_target,
                    candidate_target=target,
                )
                .detach()
                .cpu()
            )
            base_score = float(
                score_h10_first_action_targets(
                    model=self.model,
                    normalization=self.normalization,
                    graph=self.graph,
                    current_state=current_state,
                    rainfall_scenarios=rainfall,
                    previous_actuator_flow=flow,
                    active_target=active_target,
                    candidate_targets=target.reshape(1, 109),
                    probe_chunk_size=1,
                )[0]
                .detach()
                .cpu()
            )
            facility = build_facility_boundary_parts_v20(
                step2_model=self.model,
                normalization=self.normalization,
                graph=self.graph,
                current_state=(
                    current_state[0]
                    if current_state.ndim == 3 and int(current_state.shape[0]) == 1
                    else current_state
                ),
                rainfall_scenarios=rainfall,
                previous_actuator_flow=flow[0],
                active_target=active_target,
                candidate_target=target,
                candidate_source=str(proposal.source),
                supervisory_mask=self.supervisory_mask,
                target_scale_m3=float(self.model.target_scale_m3.detach().cpu()),
            ).feature
            evaluated.append(
                {
                    "source": str(proposal.source),
                    "target": target,
                    "sequence": sequence,
                    "changed": changed,
                    "raw_rank": raw_rank,
                    "base_score": base_score,
                    "diagnostics": diagnostics,
                    "facility_feature": facility,
                }
            )
        if not evaluated:
            return self._hold_result(started=started, active_target=active_target, learned=learned)

        targets = torch.stack([row["target"] for row in evaluated])
        raw_rank = torch.as_tensor(
            [row["raw_rank"] for row in evaluated],
            dtype=targets.dtype,
            device=targets.device,
        )
        base_scores = torch.as_tensor(
            [row["base_score"] for row in evaluated],
            dtype=targets.dtype,
            device=targets.device,
        )
        context_features, candidate_features = build_query_margin_features(
            current_state=(
                current_state[0]
                if current_state.ndim == 3 and int(current_state.shape[0]) == 1
                else current_state
            ),
            rainfall_scenarios=rainfall,
            previous_actuator_flow=flow[0],
            active_target=active_target,
            candidate_targets=targets,
            base_step2_scores_m3=base_scores,
            candidate_sources=[row["source"] for row in evaluated],
            supervisory_mask=self.supervisory_mask,
            target_scale_m3=float(self.policy_return_model.target_scale_m3.detach().cpu()),
        )
        with torch.no_grad():
            joint = self.rank_adapter(
                raw_rank_scores_m3=raw_rank,
                context_features=context_features,
                candidate_features=candidate_features,
            )
        relative = joint.relative_rank_normalized
        selected = int(torch.argmin(relative).item())
        row = evaluated[selected]
        facility_features = torch.stack([item["facility_feature"] for item in evaluated])
        delta = (row["target"] - active_target)[
            torch.as_tensor(self.supervisory_mask, dtype=torch.bool, device=active_target.device)
        ]
        action_mass = torch.sqrt(torch.mean(torch.square(delta)))
        parts = build_selected_portfolio_feature_v21(
            candidate_features=facility_features,
            rank_scores=relative,
            selected_index=selected,
            selected_action_mass=action_mass,
        )
        with torch.no_grad():
            boundary = self.boundary_calibrator.predict(parts)
        score = float(boundary.hold_score.detach().cpu())
        advantage = float(boundary.advantage_m3.detach().cpu())
        passed = bool(score < BOUNDARY_ZERO)
        hold = (
            active_target.reshape(1, 109)
            .expand(int(self.design.prediction_horizon_steps), -1)
            .detach()
        )
        executed = row["sequence"] if passed else hold
        changed_indices = (
            torch.nonzero(torch.abs(row["target"] - active_target) > 1.0e-7).reshape(-1).tolist()
        )
        changed_ids = tuple(str(self.graph.actuator_ids[int(i)]) for i in changed_indices)
        diagnostics = row["diagnostics"]
        return DirectTFVMPCResultV12(
            settings=executed,
            optimized_candidate_settings=row["sequence"],
            predicted_delta_tfv_m3=advantage if passed else 0.0,
            raw_optimized_predicted_delta_tfv_m3=advantage,
            selected_source=(
                f"OPERATIONAL_V21::{row['source']}"
                if passed
                else "LATCH_PREVIOUS_TARGET_OPERATIONAL_V21_BOUNDARY_NONNEGATIVE"
            ),
            candidate_valid=passed,
            admission_margin_m3=0.0,
            admission_upper_bound_m3=advantage,
            admission_margin_kind="development_raw_v21_zero_boundary",
            admission_passed=passed,
            calibrated_admission_contract=OPERATIONAL_RAW_BOUNDARY_ADMISSION,
            elapsed_seconds=float(time.perf_counter() - started),
            screened_facility_count=82,
            predicted_beneficial_facility_count=int(learned.predicted_beneficial_facility_count),
            active_facility_count=int(row["changed"]),
            active_facility_ids=changed_ids,
            active_facility_screening_scores_m3=learned.facility_best_scores_m3,
            first_move_changed_facility_count=int(row["changed"]) if passed else 0,
            maximum_support_ratio=self._first_move_support_ratio(row["target"], active_target),
            joint_sequence_support_quantile=str(diagnostics["quantile"]),
            joint_sequence_first_block_l1=float(diagnostics["first_block_l1"]),
            joint_sequence_h120_l1=float(diagnostics["h120_l1"]),
            joint_sequence_h120_total_variation_l1=float(diagnostics["h120_total_variation_l1"]),
            joint_sequence_support_max_ratio=float(diagnostics["max_ratio"]),
            joint_sequence_support_binding=bool(diagnostics["binding"]),
            policy_return_predicted_delta_tfv_m3=advantage,
            policy_return_margin_m3=0.0,
            policy_return_upper_bound_m3=advantage,
            policy_return_admission_passed=passed,
            policy_return_admission_contract=OPERATIONAL_RAW_BOUNDARY_ADMISSION,
            policy_return_estimand=DIRECT_TFV_POLICY_RETURN_ESTIMAND,
            policy_return_parent_continuation_sha256=self.policy_return_parent_continuation_sha256,
            policy_return_portfolio_contract=DIRECT_TFV_POLICY_RETURN_PORTFOLIO_CONTRACT,
            policy_return_portfolio_candidate_count=len(evaluated),
            policy_return_portfolio_selected_source=row["source"] if passed else "HOLD",
            policy_return_portfolio_sources=tuple(item["source"] for item in evaluated),
            policy_return_portfolio_scores_m3=tuple(float(item["raw_rank"]) for item in evaluated),
            policy_return_portfolio_upper_bounds_m3=tuple(
                float(item["raw_rank"]) for item in evaluated
            ),
            policy_return_portfolio_base_step2_scores_m3=tuple(
                float(item["base_score"]) for item in evaluated
            ),
            h10_probe_generator_contract=DIRECT_TFV_H10_PROBE_GENERATOR_CONTRACT,
            h10_probe_count=int(learned.probe_count),
            policy_mode=self.policy_mode,
            policy_mode_contract=self.policy_mode_contract,
            refined_first_move_semantics=DIRECT_TFV_POLICY_RETURN_ACTION_ENCODING,
            refined_first_move_changed_facility_count=int(row["changed"]),
            refined_first_move_changed_facility_ids=changed_ids,
            optimizer_success=True,
            optimizer_steps=0,
            optimizer_starts=0,
            gradient_norm=0.0,
            scipy_message="NOT_USED_OPERATIONAL_V21_FINITE_PORTFOLIO",
        )
