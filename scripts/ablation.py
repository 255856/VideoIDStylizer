"""Ablation study runner for VideoIDStylizer.

Runs the two-stage pipeline under different configurations and collects
TIC metrics + timing for a comparison table.  Each test runs with the
same seed and prompt to isolate the effect of the changed parameter.

Usage:
    python scripts/ablation.py --face-image face.jpg --output-dir results/
    python scripts/ablation.py --face-image face.jpg --style-image style.jpg --full
"""

import os
import sys
import json
import time
import argparse
import yaml
import torch
import numpy as np

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)

from pipeline.stage1_animate import Stage1Animator
from pipeline.stage2_identity import Stage2IdentityRefiner
from metrics.tic import TICCalculator


def load_config(*paths):
    merged = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
            for k, v in d.items():
                if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
                    merged[k] = {**merged[k], **v}
                else:
                    merged[k] = v
    return merged


def run_single(config, face_image, style_image, seed, label, device="cuda"):
    """Run one ablation configuration and return metrics."""
    print(f"\n{'='*60}")
    print(f"  Ablation: {label}")
    print(f"{'='*60}")

    t_start = time.time()
    stage1 = Stage1Animator(config, device=device)
    result_s1 = stage1.run(seed=seed)
    latents_dir = os.path.dirname(result_s1["latents_path"])

    stage2 = Stage2IdentityRefiner(config, device=device, pipeline=stage1.pipeline)
    result_s2 = stage2.run(
        face_image_path=face_image,
        latents_dir=latents_dir,
        seed=seed,
        style_image_path=style_image,
    )

    elapsed = time.time() - t_start
    tic_calc = TICCalculator(device=device)
    tic = tic_calc.calculate(result_s2["final_video_path"])

    del stage1, stage2
    torch.cuda.empty_cache()

    return {
        "label": label,
        "tic_mean": round(tic["tic_mean"], 4),
        "tic_std": round(tic["tic_std"], 4),
        "valid_frames": f"{tic['valid_frames']}/{tic['total_frames']}",
        "time_seconds": round(elapsed, 0),
        "video_path": result_s2["final_video_path"],
    }


def build_configs(base_config, faceid_scale=None, use_faceid=None,
                  stop_step=None, interpolation_target=None):
    """Create a config override dict."""
    cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in base_config.items()}
    s2 = cfg.get("stage2", {})
    interp = dict(s2.get("interpolation", {}))
    if use_faceid is not None:
        s2["use_faceid"] = use_faceid
    if faceid_scale is not None:
        s2["faceid_scale"] = faceid_scale
    if interpolation_target is not None:
        interp["target_frames"] = interpolation_target
    s2["interpolation"] = interp
    if stop_step is not None:
        cfg["stage1"]["stop_step"] = stop_step
    cfg["stage2"] = s2
    return cfg


def main():
    parser = argparse.ArgumentParser(description="VideoIDStylizer Ablation Study")
    parser.add_argument("--face-image", required=True, help="Identity face image path")
    parser.add_argument("--style-image", default=None, help="(deprecated) Style reference image path")
    parser.add_argument("--output-dir", default="data/ablation/", help="Output directory for results")
    parser.add_argument("--seed", type=int, default=42, help="Fixed seed for reproducibility")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--full", action="store_true", help="Run full ablation suite (slow)")
    parser.add_argument("--quick", action="store_true", help="Run quick 2-test comparison: FaceID ON vs OFF")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    base = load_config(
        os.path.join(_project_root, "configs", "base_config.yaml"),
        os.path.join(_project_root, "configs", "stage1_animate.yaml"),
        os.path.join(_project_root, "configs", "stage2_identity.yaml"),
    )

    results = []

    # ── Quick mode: FaceID ON vs OFF ──
    if args.quick or not args.full:
        print("\n" + "="*60)
        print("  QUICK ABLATION: FaceID ON vs OFF")
        print("="*60)
        results.append(run_single(
            build_configs(base, use_faceid=False, faceid_scale=0),
            args.face_image, args.style_image, args.seed,
            "A: FaceID OFF (纯文本)", args.device,
        ))
        results.append(run_single(
            build_configs(base, use_faceid=True, faceid_scale=2.0),
            args.face_image, args.style_image, args.seed,
            "B: FaceID ON (scale=2.0)", args.device,
        ))

    # ── Full mode: comprehensive grid ──
    if args.full:
        # 1. FaceID scale sweep
        print("\n" + "="*60)
        print("  FULL ABLATION — Phase 1: FaceID Scale Sweep")
        print("="*60)
        for scale in [1.0, 1.5, 2.0, 2.5, 3.0]:
            results.append(run_single(
                build_configs(base, use_faceid=True, faceid_scale=scale),
                args.face_image, args.style_image, args.seed,
                f"FaceID scale={scale}", args.device,
            ))

        # 2. Stop step sweep
        print("\n" + "="*60)
        print("  FULL ABLATION — Phase 2: Stop Step Sweep")
        print("="*60)
        for ss in [4, 6, 8, 10, 12]:
            results.append(run_single(
                build_configs(base, use_faceid=True, faceid_scale=2.5, stop_step=ss),
                args.face_image, args.style_image, args.seed,
                f"Stop step={ss}", args.device,
            ))

        # 3. Interpolation
        print("\n" + "="*60)
        print("  FULL ABLATION — Phase 4: Interpolation")
        print("="*60)
        results.append(run_single(
            build_configs(base, use_faceid=True, faceid_scale=2.0,
                          interpolation_target=0),
            args.face_image, args.style_image, args.seed,
            "No interpolation (8 frames)", args.device,
        ))

    # ── Print table ──
    print("\n\n" + "="*80)
    print("  ABLATION RESULTS")
    print("="*80)
    header = f"{'Label':<35} {'TIC Mean':>10} {'TIC Std':>10} {'Valid':>8} {'Time(s)':>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['label']:<35} {r['tic_mean']:>10.4f} {r['tic_std']:>10.4f} "
              f"{r['valid_frames']:>8} {r['time_seconds']:>8.0f}")

    # Save JSON
    out_path = os.path.join(args.output_dir, "ablation_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
