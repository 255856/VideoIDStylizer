"""Frame interpolation for video length extension using RIFE.

Generates intermediate frames between existing ones to extend video duration
without increasing UNet burden.  RIFE provides high-quality motion-aware
interpolation; falls back to bilinear blend if torchrife is not installed.

Usage:
    pip install torchrife   # recommended for quality
    # no install needed for basic blend fallback
"""

import numpy as np
import torch
import torch.nn.functional as F


class FrameInterpolator:
    """RIFE-based frame interpolator with bilinear blend fallback."""

    def __init__(self, device="cuda"):
        self.device = device
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return
        try:
            from torchrife import RIFEModel as RIFE
            self._model = RIFE().to(self.device).eval()
            print("[Interpolate] RIFE model loaded (high-quality motion interpolation)")
        except ImportError:
            print("[Interpolate] torchrife not installed, using bilinear blend fallback")
            print("[Interpolate]   Install for better quality: pip install torchrife")
            self._model = False

    @torch.no_grad()
    def interpolate(self, video: torch.Tensor, target_frames: int,
                    fps: int = 8) -> torch.Tensor:
        """Extend video by interpolating intermediate frames.

        Args:
            video: (1, C, F, H, W) float tensor
            target_frames: desired total frame count
            fps: original fps (used for logging only)

        Returns:
            (1, C, target_frames, H, W) float tensor
        """
        self._ensure_model()
        current = video.shape[2]
        if target_frames <= current:
            return video

        ratio = target_frames / current
        print(f"[Interpolate] {current} frames → {target_frames} frames ({ratio:.1f}x, "
              f"{'RIFE' if self._model and self._model is not False else 'blend'})")

        result = [video[:, :, 0, :, :]]
        for i in range(current - 1):
            a = video[:, :, i, :, :]
            b = video[:, :, i + 1, :, :]
            # how many frames to insert between this pair
            start_frac = i / (current - 1)
            end_frac = (i + 1) / (current - 1)
            start_idx = max(1, int(round(start_frac * (target_frames - 1))))
            end_idx = int(round(end_frac * (target_frames - 1)))
            n = end_idx - start_idx

            for j in range(n):
                t = (j + 1) / (n + 1)
                if self._model and self._model is not False:
                    interp = self._model(a, b, timestep=t)
                else:
                    interp = (1 - t) * a + t * b
                result.append(interp)
            result.append(b if i < current - 2 else video[:, :, -1, :, :])

        return torch.stack(result, dim=2)
