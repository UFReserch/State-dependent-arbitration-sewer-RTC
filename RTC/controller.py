"""Factory for the proposed sewer real-time controller."""

from __future__ import annotations
import os
import json
import hashlib
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def publication_config():
    return dict(
        methods=["proposed"],
        nodes=932,
        conduits=1167,
        sensors=89,
        supervisory_controls=82,
        controlled_kinds=dict(pump=57, orifice=16, weir=9),
        observation_seconds=300,
        control_seconds=600,
        history_frames=13,
        first_control_minutes=60,
        rainfall_warmup_minutes=120,
        recession_minutes=360,
        label_free_horizon_minutes=120,
        label_total_horizon_minutes=360,
        max_single_move=0.5,
        joint_changed_count_limit=20,
        action_support="q95",
        score="frozen pointwise asinh return regression with ridge",
        admission="argmin over engineering-feasible candidates and HOLD=0; strictly negative active score required",
        priority_objective=False,
        baseline_dominance_gate=False,
        extra_safety_arbitration=False,
    )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local_assets(manifest_path):
    """Read a privately held manifest; do not copy any private asset into this release."""
    manifest_path = Path(manifest_path).resolve()
    if manifest_path.is_relative_to(ROOT.parent):
        raise ValueError("Private assets must remain outside the public upload directory")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = Path(data.get("asset_base", manifest_path.parent))
    if not base.is_absolute(): base = manifest_path.parent / base
    base = base.resolve()
    out = {}
    for name,item in {**data["assets"],"original_asset_manifest":data["original_asset_manifest"]}.items():
        path = (base / item["path"]).resolve()
        if path.is_relative_to(ROOT.parent) or not path.is_file() or digest(path)!=item["sha256"]:
            raise ValueError("External private asset identity failed: " + name)
        out[name] = path
    return out



def validate_targets(previous, target, mask):
    previous = np.asarray(previous, dtype=float)
    target = np.asarray(target, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if (
        previous.shape != target.shape
        or target.ndim != 1
        or mask.shape != target.shape
        or mask.sum() != 82
    ):
        raise ValueError("Exactly 82 supervisory permissions required")
    if (
        not np.isfinite(previous).all()
        or not np.isfinite(target).all()
        or target.min() < 0
        or target.max() > 1
    ):
        raise ValueError("Invalid target bounds/finiteness")
    if np.max(np.abs(target[~mask] - previous[~mask]), initial=0) > 1e-7:
        raise ValueError("Passive channel changed")
    if np.max(np.abs(target[mask] - previous[mask]), initial=0) > 0.500001:
        raise ValueError("Single-step change exceeds 0.5")
    if np.count_nonzero(abs(target[mask] - previous[mask]) > 1e-7) > 20:
        raise ValueError("Joint-control support exceeds 20 changed facilities")


def build_controller(method, source, *, private_manifest, device="cuda"):
    if method not in publication_config()["methods"]:
        raise ValueError("Unsupported publication method: " + str(method))
    import torch

    # Reproducible evaluation of the unchanged frozen models. These settings do not
    # fit weights or tune hydrological/control parameters against the paper results.
    torch.set_num_threads(1)
    torch.manual_seed(20261126)
    np.random.seed(20261126)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    from rtc.proposed_controller import build_operational_v30_controller


    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; choose --device cpu explicitly")
    assets = local_assets(private_manifest)
    kw = {
        k + "_path": assets[k]
        for k in (
            "graph",
            "sensors",
            "config",
            "step1",
            "step2",
            "supervisory_control",
            "sequence_support",
        )
    }
    kw.update(
        v15_rank_checkpoint_path=assets["v15"],
        v21_boundary_checkpoint_path=assets["v21"],
        device=torch.device(device),
        decision_runtime_budget_seconds=180.0,
        proposal_probe_chunk_size=24,
    )
    c, g, s, lineage = build_operational_v30_controller(
        **kw,
        v27_value_checkpoint_path=assets["v27"],
        dataset_manifest_path=assets["dataset"],
        asset_manifest_path=assets["original_asset_manifest"],
    )
    mask = np.asarray(
        json.loads(assets["supervisory_control"].read_text())["supervisory_mask"], bool
    )
    if len(g.node_ids) != 932 or len(s) != 89 or len(g.actuator_ids) != len(mask) or mask.sum() != 82:
        raise ValueError("Graph/sensor/permission contract differs from submission")
    if c.controller.step1.runtime_metadata["history_steps"] != 13:
        raise ValueError("Causal history differs from submission")
    original = c

    class PermissionChecked:
        def observe(self, obs):
            return original.observe(obs)

        def decide(self, obs, *, observation_already_recorded=False):
            action = original.decide(obs, observation_already_recorded=observation_already_recorded)
            if tuple(obs.actuator_ids) != tuple(g.actuator_ids):
                raise ValueError("Model/input actuator order differs")
            target = np.array([action.settings[aid] for aid in g.actuator_ids])
            validate_targets(obs.actuator_target_setting, target, mask)
            return action

    # The adapter never changes scores, proposals, zero threshold or selected targets.
    release = dict(
        method=method,
        publication_config=publication_config(),
        parent_lineage=lineage,
        original_asset_manifest_sha256=digest(assets["original_asset_manifest"]),
        weights_sha256={k: digest(assets[k]) for k in ("step1", "step2", "v15", "v21", "v27")},
        numerical_environment=dict(
            torch=torch.__version__,
            numpy=np.__version__,
            cuda=torch.version.cuda,
            matmul_precision=torch.get_float32_matmul_precision(),
            tf32=torch.backends.cuda.matmul.allow_tf32,
        ),
        numerical_scope="Frozen weights and algorithms; deterministic highest-float32 evaluation seed20261126, no TF32; archival timing/TFV remain historical evidence, fresh runs reported separately",
    )
    return PermissionChecked(), g, s, mask, release, original
