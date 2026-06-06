#!/usr/bin/env python3
"""One-click full pipeline: Stage 1 (coarse video) → Stage 2 (identity refinement)."""

import os
import sys
import argparse

# Add project root to path
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)

import yaml
import torch

from pipeline.stage1_animate import Stage1Animator
from pipeline.stage2_identity import Stage2IdentityRefiner
from metrics.tic import TICCalculator


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_configs(*configs: dict) -> dict:
    """Simple merge: later configs override earlier ones."""
    merged = {}
    for c in configs:
        for key, value in c.items():
            if isinstance(value, dict) and key in merged and isinstance(merged[key], dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
    return merged


def main():
    parser = argparse.ArgumentParser(description="VideoIDStylizer: Two-Stage Video Identity Stylization")
    parser.add_argument("--face_image", type=str, required=True, help="Path to identity face image")
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt for generation")
    parser.add_argument("--negative_prompt", type=str, default=None, help="Negative prompt")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--stop_step", type=int, default=None, help="Denoising step to stop Stage 1")
    parser.add_argument("--no_adaptive_loss", action="store_true", help="Disable adaptive face loss in Stage 2")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml", help="Base config path")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory override")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load merged config
    config = load_config(args.config)
    stage1_cfg = load_config("configs/stage1_animate.yaml")
    stage2_cfg = load_config("configs/stage2_identity.yaml")
    config = merge_configs(config, stage1_cfg, stage2_cfg)

    # CLI overrides
    if args.prompt:
        config["stage1"]["prompt"] = args.prompt
    if args.negative_prompt:
        config["stage1"]["negative_prompt"] = args.negative_prompt
    if args.seed is not None:
        config["stage1"]["seed"] = args.seed
    if args.stop_step is not None:
        config["stage1"]["stop_step"] = args.stop_step
    if args.no_adaptive_loss:
        config["stage2"]["use_adaptive_loss"] = False
    if args.output_dir:
        config["stage1"]["output"]["coarse_video_dir"] = os.path.join(args.output_dir, "stage1_coarse/")
        config["stage2"]["output"]["final_video_dir"] = os.path.join(args.output_dir, "stage2_final/")

    print("=" * 60)
    print("VideoIDStylizer - Full Pipeline")
    print("=" * 60)

    # Stage 1
    print("\n[Stage 1] Generating coarse video...")
    stage1 = Stage1Animator(config, device=device)
    result_s1 = stage1.run(seed=config["stage1"].get("seed"))
    print(f"  Coarse video saved to: {result_s1['coarse_video_path']}")
    print(f"  Latents saved to: {result_s1['latents_path']}")

    # Stage 2
    print("\n[Stage 2] Identity refinement...")
    stage2 = Stage2IdentityRefiner(config, device=device)
    latents_dir = os.path.dirname(result_s1["latents_path"])
    result_s2 = stage2.run(
        face_image_path=args.face_image,
        latents_dir=latents_dir,
        seed=config["stage1"].get("seed"),
    )
    print(f"  Final video saved to: {result_s2['final_video_path']}")

    # TIC evaluation
    print("\n[Evaluation] Computing TIC...")
    tic = TICCalculator(device=device)
    tic_result = tic.calculate(result_s2["final_video_path"])
    print(f"  TIC mean: {tic_result['tic_mean']:.4f} ± {tic_result['tic_std']:.4f}")
    print(f"  Valid frames: {tic_result['valid_frames']}/{tic_result['total_frames']}")

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
