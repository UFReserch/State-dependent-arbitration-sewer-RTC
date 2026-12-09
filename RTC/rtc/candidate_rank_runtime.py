from __future__ import annotations

from pathlib import Path

import time

from typing import Any

import torch

from .candidate_boundary_runtime import (
    OPERATIONAL_RAW_BOUNDARY_ADMISSION,
    DirectTFVOperationalV21MPC,
)

from .return_action_encoding import (
    DIRECT_TFV_POLICY_RETURN_ACTION_ENCODING,
    DIRECT_TFV_POLICY_RETURN_ESTIMAND,
)

from .actuator_boundary_features import (
    build_facility_boundary_parts_v20,
)

from .hybrid_candidate_generation import (
    DIRECT_TFV_H10_PROBE_GENERATOR_CONTRACT,
    DIRECT_TFV_POLICY_RETURN_PORTFOLIO_CONTRACT,
    build_hybrid_policy_return_portfolio,
)

from .learned_candidate_generation import score_h10_first_action_targets

from .candidate_context_features import build_query_margin_v2_features

from .candidate_rank_model import (
    LEGACY_V15_CHECKPOINT_CONTRACT,
    QueryConditionedPolicyReturnAdapterV17,
    import_v15_rank_state,
)

from .candidate_boundary_model import (
    BOUNDARY_ZERO,
    build_selected_portfolio_feature_v21,
)

from .engineering_constraints import changed_facility_support_limit

from .candidate_portfolio_base import DirectTFVMPCResultV12

OPERATIONAL_V21_RUNTIME_CONTRACT = (
    "PROJECT7_OPERATIONAL_DEVELOPMENT_V21_RAW_BOUNDARY_RTC_V2_V15_RANK_PARITY"
)

RANK_REUSE_ACCURACY_MIN = 0.90


def load_v15_rank_only_adapter(
    path: str | Path,
    *,
    target_scale_m3: float,
    base_step2_sha256: str,
    device: torch.device,
) -> tuple[QueryConditionedPolicyReturnAdapterV17, dict[str, Any]]:
    """Load only the frozen V15 rank path; never require/import its failed HOLD margin heads."""
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(payload, dict) or payload.get("contract") != LEGACY_V15_CHECKPOINT_CONTRACT:
        raise ValueError("operational V21 V2 requires the V15 selection-consistent rank source")
    if str(payload.get("base_step2_sha256", "")).lower() != str(base_step2_sha256).lower():
        raise ValueError("V15 rank source/base Step2 lineage mismatch")
    metrics = payload.get("validation_metrics")
    if not isinstance(metrics, dict):
        raise ValueError("V15 rank source lacks its frozen validation metrics")
    if float(metrics.get("within_query_pairwise_rank_accuracy", 0.0)) < RANK_REUSE_ACCURACY_MIN:
        raise ValueError("V15 rank source pairwise accuracy is below the frozen reuse threshold")
    if float(metrics.get("within_query_candidate_top1_accuracy", 0.0)) < RANK_REUSE_ACCURACY_MIN:
        raise ValueError("V15 rank source top1 accuracy is below the frozen reuse threshold")
    context_dim = int(payload.get("context_dim", 0))
    candidate_dim = int(payload.get("candidate_dim", 0))
    if min(context_dim, candidate_dim) <= 0:
        raise ValueError("V15 rank source lacks latent feature dimensions")
    adapter = QueryConditionedPolicyReturnAdapterV17(
        target_scale_m3=float(target_scale_m3),
        context_dim=context_dim,
        candidate_dim=candidate_dim,
    ).to(device)
    import_v15_rank_state(adapter, payload)
    adapter.eval()
    return adapter, payload


class DirectTFVOperationalV21MPCV2(DirectTFVOperationalV21MPC):
    """V21 operational MPC with exact V15 latent-rank feature parity."""

    policy_mode = "operational_development_v21_selected_boundary_v2"
    policy_mode_contract = OPERATIONAL_V21_RUNTIME_CONTRACT

    def optimize(self, **kwargs: Any) -> DirectTFVMPCResultV12:
        started = time.perf_counter()
        active_target = kwargs.get("active_target")
        if not isinstance(active_target, torch.Tensor) or tuple(active_target.shape) != (109,):
            raise ValueError("operational V21 V2 requires active_target [109]")
        current_state = kwargs["current_state"]
        rainfall = kwargs["rainfall"]
        flow = kwargs["previous_actuator_flow"]
        if tuple(flow.shape) != (1, 109):
            raise ValueError("operational V21 V2 requires previous_actuator_flow [1,109]")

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
            ~self.supervisory_mask,
            dtype=torch.bool,
            device=active_target.device,
        )
        for proposal in hybrid.candidates:
            target, sequence, changed, diagnostics = self._h10_supported_target(
                proposal.target,
                active_target,
            )
            if changed <= 0:
                continue
            if bool(torch.any(torch.abs(target[passive] - active_target[passive]) > 1.0e-7)):
                raise RuntimeError("operational V21 V2 candidate changed a passive channel")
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
            return self._hold_result(
                started=started,
                active_target=active_target,
                learned=learned,
            )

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
        context_features, candidate_features = build_query_margin_v2_features(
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
            candidate_targets=targets,
            base_step2_scores_m3=base_scores,
            candidate_sources=[row["source"] for row in evaluated],
            supervisory_mask=self.supervisory_mask,
            target_scale_m3=float(self.model.target_scale_m3.detach().cpu()),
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
        mask = torch.as_tensor(
            self.supervisory_mask,
            dtype=torch.bool,
            device=active_target.device,
        )
        delta = (row["target"] - active_target)[mask]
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
                f"OPERATIONAL_V21_V2::{row['source']}"
                if passed
                else "LATCH_PREVIOUS_TARGET_OPERATIONAL_V21_V2_BOUNDARY_NONNEGATIVE"
            ),
            candidate_valid=passed,
            admission_margin_m3=0.0,
            admission_upper_bound_m3=advantage,
            admission_margin_kind="development_raw_v21_zero_boundary_v2",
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
            policy_return_parent_continuation_sha256=(
                self.policy_return_parent_continuation_sha256
            ),
            policy_return_portfolio_contract=DIRECT_TFV_POLICY_RETURN_PORTFOLIO_CONTRACT,
            policy_return_portfolio_candidate_count=len(evaluated),
            policy_return_portfolio_selected_source=(row["source"] if passed else "HOLD"),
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
            scipy_message="NOT_USED_OPERATIONAL_V21_V2_FINITE_PORTFOLIO",
        )
