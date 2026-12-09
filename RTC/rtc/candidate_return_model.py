from __future__ import annotations

from dataclasses import dataclass

import math

from typing import Any, Mapping

import numpy as np

import torch

from torch import nn

V27_VALUE_CHECKPOINT_CONTRACT = "PROJECT7_STEP3_V27_DECISION_AWARE_VALUE_CHECKPOINT_V1"

V27_REPORT_LATENT_CLIP = 8.0


def _vector(value: Any, *, name: str) -> np.ndarray:
    out = np.asarray(value, dtype=np.float64).reshape(-1)
    if out.size < 1 or not np.isfinite(out).all():
        raise ValueError(f"{name} must be a finite non-empty vector")
    return out


@dataclass(frozen=True)
class FittedV27DecisionValueModel:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    weight: np.ndarray
    intercept: float
    target_scale_m3: float
    ridge: float
    pairwise_weight: float

    @property
    def feature_width(self) -> int:
        return int(self.weight.size)

    def latent_numpy(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or int(x.shape[1]) != self.feature_width or not np.isfinite(x).all():
            raise ValueError("V27 feature shape/content is invalid")
        return ((x - self.feature_mean) / self.feature_scale) @ self.weight + self.intercept

    def predict_m3_numpy(self, features: np.ndarray) -> np.ndarray:
        latent = self.latent_numpy(features)
        return np.sinh(np.clip(latent, -V27_REPORT_LATENT_CLIP, V27_REPORT_LATENT_CLIP)) * float(
            self.target_scale_m3
        )

    def clip_hit_numpy(self, features: np.ndarray) -> np.ndarray:
        return np.abs(self.latent_numpy(features)) >= V27_REPORT_LATENT_CLIP


class V27DecisionValueModule(nn.Module):
    def __init__(self, fitted: FittedV27DecisionValueModel) -> None:
        super().__init__()
        self.register_buffer(
            "feature_mean", torch.as_tensor(fitted.feature_mean, dtype=torch.float32)
        )
        self.register_buffer(
            "feature_scale", torch.as_tensor(fitted.feature_scale, dtype=torch.float32)
        )
        self.register_buffer("weight", torch.as_tensor(fitted.weight, dtype=torch.float32))
        self.register_buffer(
            "intercept", torch.tensor(float(fitted.intercept), dtype=torch.float32)
        )
        self.register_buffer(
            "target_scale_m3",
            torch.tensor(float(fitted.target_scale_m3), dtype=torch.float32),
        )

    def latent_score(self, feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim != 1 or int(feature.numel()) != int(self.weight.numel()):
            raise ValueError("V27 runtime feature width drifted")
        x = feature.to(dtype=self.weight.dtype, device=self.weight.device)
        return torch.dot((x - self.feature_mean) / self.feature_scale, self.weight) + self.intercept

    def reported_prediction_m3(self, feature: torch.Tensor) -> torch.Tensor:
        latent = self.latent_score(feature)
        return (
            torch.sinh(torch.clamp(latent, -V27_REPORT_LATENT_CLIP, V27_REPORT_LATENT_CLIP))
            * self.target_scale_m3
        )

    def clip_hit(self, feature: torch.Tensor) -> bool:
        return bool(torch.abs(self.latent_score(feature)).detach().cpu() >= V27_REPORT_LATENT_CLIP)


def load_v27_value_model(
    path: str,
    *,
    device: torch.device,
    expected_lineage: Mapping[str, Any],
) -> tuple[V27DecisionValueModule, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("contract") != V27_VALUE_CHECKPOINT_CONTRACT:
        raise ValueError("V27 runtime requires a V27 decision-aware value checkpoint")
    lineage = payload.get("lineage")
    if not isinstance(lineage, dict):
        raise ValueError("V27 checkpoint lacks lineage")
    for key, expected in expected_lineage.items():
        actual = lineage.get(key)
        if isinstance(expected, str):
            if not isinstance(actual, str) or actual.lower() != expected.lower():
                raise ValueError(f"V27 checkpoint lineage mismatch: {key}")
        elif actual != expected:
            raise ValueError(f"V27 checkpoint lineage mismatch: {key}")
    fitted = FittedV27DecisionValueModel(
        feature_mean=_vector(payload["feature_mean"], name="feature_mean"),
        feature_scale=np.maximum(_vector(payload["feature_scale"], name="feature_scale"), 1.0e-6),
        weight=_vector(payload["weight"], name="weight"),
        intercept=float(payload["intercept"]),
        target_scale_m3=float(payload["target_scale_m3"]),
        ridge=float(payload["ridge"]),
        pairwise_weight=float(payload["pairwise_weight"]),
    )
    if (
        fitted.feature_mean.size != fitted.weight.size
        or fitted.feature_scale.size != fitted.weight.size
    ):
        raise ValueError("V27 checkpoint feature width mismatch")
    if fitted.target_scale_m3 <= 0.0 or not math.isfinite(fitted.target_scale_m3):
        raise ValueError("V27 checkpoint target scale is invalid")
    model = V27DecisionValueModule(fitted).to(device)
    model.eval()
    return model, payload
