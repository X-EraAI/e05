"""RGB + instruction + current state inference without importing any simulator.

Supports both E0.5 (K=1) and E0.5 MoG (K=2) checkpoints. Camera keys, their
order, state/action dimensions, and action horizon come from ``--config``,
which accepts either a full configuration (``configs/release.yaml``,
``configs/e05_mog_real_robot.yaml``, or a run's saved ``config.yaml``) or a
real-robot task template (``configs/task/real_robot_mog_template.yaml`` or
``configs/task/real_robot_template.yaml``).
"""
import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from e05.checkpoint_compat import normalize_config
from e05.datasets.lerobot.processors.e05_processor import prepare_vggt_images
from e05.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from experiments.robotwin.e05_policy.deploy_policy import WorldActionRobotWinPolicy

ROOT = Path(__file__).resolve().parents[1]


def load_config(config):
    cfg = OmegaConf.load(config)
    if OmegaConf.select(cfg, "model._target_") is None:
        base_name = (
            "configs/e05_mog_real_robot.yaml"
            if "mog" in Path(config).stem.lower()
            else "configs/release.yaml"
        )
        cfg = OmegaConf.merge(OmegaConf.load(ROOT / base_name), cfg)
    return normalize_config(cfg)


def resolve_stats(cfg, config, checkpoint, stats=None):
    if stats:
        return Path(stats)
    for path in (
        Path(checkpoint).parent / "dataset_stats.json",
        Path(checkpoint).parent.parent / "dataset_stats.json",
        Path(config).parent / "dataset_stats.json",
    ):
        if path.is_file():
            return path
    if not cfg.data.train.get("pretrained_norm_stats"):
        raise FileNotFoundError(
            "No dataset_stats.json beside the checkpoint or config; pass --stats"
        )
    return Path(cfg.data.train.pretrained_norm_stats)


def load_policy(
    config,
    checkpoint,
    device="cuda",
    online=True,
    stats=None,
    text_cfg_scale=1.0,
    num_inference_steps=10,
):
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Inference checkpoint not found: {checkpoint}")
    cfg = load_config(config)
    action_horizon = int(
        cfg.data.train.get("action_horizon") or (int(cfg.data.train.num_frames) - 1)
    )
    return WorldActionRobotWinPolicy(
        model_cfg=cfg.model,
        processor_cfg=cfg.data.train.processor,
        checkpoint_path=str(checkpoint),
        dataset_stats_path=resolve_stats(cfg, config, checkpoint, stats),
        device=device,
        model_dtype=torch.bfloat16,
        action_horizon=action_horizon,
        replan_steps=min(24, action_horizon),
        num_inference_steps=int(num_inference_steps),
        sigma_shift=None,
        seed=42,
        text_cfg_scale=float(text_cfg_scale),
        negative_prompt="",
        rand_device="cpu",
        tiled=False,
        timing_enabled=True,
        num_video_frames=9,
        text_embedding_cache_dir=cfg.data.train.text_embedding_cache_dir,
        context_len=int(cfg.data.train.get("context_len", 128)),
        online_text_embeddings=online,
        write_text_embedding_cache=False,
    )


def predict(policy, payload, reconstruction=False):
    meta = policy.processor.shape_meta
    keys = list(policy.processor.vggt_camera_keys)
    state_dim = int(meta["state"][0]["raw_shape"])
    action_dim = int(meta["action"][0]["shape"])
    state = np.asarray(payload["state"], dtype=np.float32)
    if state.shape != (state_dim,) or not np.isfinite(state).all():
        raise ValueError(f"state must be finite float32[{state_dim}]")
    images = {}
    for key in keys:
        if key not in payload:
            raise KeyError(f"Observation is missing camera {key!r}; expected {keys}")
        rgb = np.asarray(payload[key])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(f"{key}: expected uint8 RGB[H,W,3]")
        images[key] = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
    vggt_images = (
        prepare_vggt_images(
            images, camera_keys=keys, image_size=int(policy.processor.vggt_image_size)
        )
        .unsqueeze(0)
        .contiguous()
    )
    context, mask, language_mask = policy._get_text_context(
        DEFAULT_PROMPT.format(task=str(payload["instruction"].item()))
    )
    infer_kwargs = dict(
        vggt_images=vggt_images,
        context=context,
        context_mask=mask,
        language_context_mask=language_mask,
        proprio=policy._normalize_state(state),
        action_horizon=policy.action_horizon,
        num_inference_steps=policy.num_inference_steps,
        seed=policy.seed,
        rand_device="cpu",
        return_reconstruction=reconstruction,
    )
    if "text_cfg_scale" in inspect.signature(policy.model.infer_action).parameters:
        infer_kwargs["text_cfg_scale"] = policy.text_cfg_scale
    with torch.inference_mode():
        out = policy.model.infer_action(**infer_kwargs)
    norm = out["action"] if isinstance(out, dict) else out
    action = policy._denormalize_action(norm)[0]
    if action.shape != (policy.action_horizon, action_dim) or not np.isfinite(action).all():
        raise ValueError("Invalid predicted actions")
    result = {"action": action, "normalized_action": norm[0].numpy()}
    if isinstance(out, dict):
        for target, geometry in out["reconstruction"].items():
            for k, v in geometry.items():
                if isinstance(v, torch.Tensor):
                    if not torch.isfinite(v).all():
                        raise ValueError(f"Non-finite geometry: {k}")
                    result[f"{target}_{k}"] = v.numpy()
                elif isinstance(v, (str, bool, int, float)):
                    result[f"{target}_{k}"] = np.asarray(v)
    return result


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--config", default="configs/release.yaml")
    p.add_argument("--checkpoint", default="checkpoints/release/step_109000.pt")
    p.add_argument(
        "--stats",
        default=None,
        help="dataset_stats.json; default: beside checkpoint, beside --config, then data.train.pretrained_norm_stats",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-inference-steps", type=int, default=10)
    p.add_argument("--text-cfg-scale", type=float, default=1.0)
    p.add_argument("--reconstruction", action="store_true")
    p.add_argument("--cached-text-only", action="store_true")
    a = p.parse_args()
    start = time.time()
    policy = load_policy(
        a.config,
        a.checkpoint,
        a.device,
        not a.cached_text_only,
        a.stats,
        text_cfg_scale=a.text_cfg_scale,
        num_inference_steps=a.num_inference_steps,
    )
    with np.load(a.input, allow_pickle=False) as payload:
        result = predict(policy, payload, a.reconstruction)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output, **result)
    report = {
        "passed": True,
        "model_name": policy.model.MODEL_NAME,
        "model_class": type(policy.model).__module__ + "." + type(policy.model).__name__,
        "checkpoint": str(a.checkpoint),
        "shapes": {k: list(v.shape) for k, v in result.items()},
        "elapsed_seconds": time.time() - start,
        "peak_memory_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
    }
    a.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
