"""LPIPS perceptual quality metric wrapper."""

import torch
import lpips
import cv2
import numpy as np


class LPIPSCalculator:
    def __init__(self, device="cuda", net="alex"):
        self.device = device
        self.loss_fn = lpips.LPIPS(net=net).to(device)

    @torch.no_grad()
    def calculate(self, video1_path: str, video2_path: str) -> dict:
        """Compute LPIPS between corresponding frames of two videos.

        Args:
            video1_path: path to first video
            video2_path: path to second video

        Returns:
            dict with keys: lpips_mean, lpips_std, lpips_per_frame
        """
        frames1 = self._read_video(video1_path)
        frames2 = self._read_video(video2_path)
        n_frames = min(len(frames1), len(frames2))

        per_frame = []
        for i in range(n_frames):
            lpips_val = self._compute_frame_lpips(frames1[i], frames2[i])
            per_frame.append(lpips_val)

        per_frame = np.array(per_frame)
        return {
            "lpips_mean": float(np.mean(per_frame)),
            "lpips_std": float(np.std(per_frame)),
            "lpips_per_frame": per_frame,
        }

    def _compute_frame_lpips(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """Compute LPIPS between two frames."""
        # Convert BGR to RGB, normalize to [-1, 1]
        t1 = torch.from_numpy(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)).float() / 127.5 - 1
        t2 = torch.from_numpy(cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)).float() / 127.5 - 1
        # lpips expects (B, C, H, W)
        t1 = t1.permute(2, 0, 1).unsqueeze(0).to(self.device)
        t2 = t2.permute(2, 0, 1).unsqueeze(0).to(self.device)
        return self.loss_fn(t1, t2).item()

    def _read_video(self, video_path: str) -> list:
        cap = cv2.VideoCapture(video_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames
