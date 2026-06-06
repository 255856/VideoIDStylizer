#!/usr/bin/env python3
"""Standalone TIC calculation script."""

import os
import sys
import argparse

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)

from metrics.tic import TICCalculator


def main():
    parser = argparse.ArgumentParser(description="Calculate TIC for a video")
    parser.add_argument("--video", type=str, required=True, help="Path to video file")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    args = parser.parse_args()

    tic = TICCalculator(device=args.device)
    result = tic.calculate(args.video)

    print(f"Video: {args.video}")
    print(f"TIC mean: {result['tic_mean']:.4f}")
    print(f"TIC std:  {result['tic_std']:.4f}")
    print(f"Frames with face detected: {result['valid_frames']}/{result['total_frames']}")


if __name__ == "__main__":
    main()
