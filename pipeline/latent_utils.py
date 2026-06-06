"""Save/load intermediate latents from the denoising loop."""

import os
import torch
import cv2
import numpy as np
from einops import rearrange
import torchvision

# save_videos_grid was replaced by direct cv2 writing in save_video_frames


def save_latents(latents: torch.Tensor, step: int, output_dir: str) -> str:
    """Save latents at a given denoising step.

    Args:
        latents: (B, C, F, H, W) tensor
        step: denoising step index
        output_dir: directory to save to

    Returns:
        path to the saved .pt file
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"latents_step_{step:02d}.pt")
    torch.save(latents.cpu(), path)
    return path


def load_latents(step: int, input_dir: str) -> torch.Tensor:
    """Load latents from a saved .pt file."""
    path = os.path.join(input_dir, f"latents_step_{step:02d}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Latents file not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def save_video_frames(video: torch.Tensor, output_path: str, fps: int = 8):
    """Save video tensor directly to mp4 using OpenCV.

    Args:
        video: (B, C, T, H, W) tensor in [0, 1]
        output_path: path to save .mp4
        fps: frames per second
    """
    import os as _os
    _os.makedirs(_os.path.dirname(output_path) if _os.path.dirname(output_path) else ".", exist_ok=True)

    frames = rearrange(video, "b c t h w -> t b c h w")
    h, w = video.shape[-2], video.shape[-1]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    for frame in frames:
        # frame: (1, C, H, W) → (H, W, C) uint8
        img = frame[0].permute(1, 2, 0).clamp(0, 1)
        img = (img * 255).cpu().numpy().astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        writer.write(img)
    writer.release()


def latents_to_video(latents: torch.Tensor, vae) -> torch.Tensor:
    """Decode latents to pixel-space video frames.

    Args:
        latents: (B, C, F, H, W) tensor
        vae: diffusers AutoencoderKL

    Returns:
        video: (B, C, F, H, W) tensor in [0, 1]
    """
    video_length = latents.shape[2]
    latents = 1 / 0.18215 * latents
    latents = rearrange(latents, "b c f h w -> (b f) c h w")
    video = []
    for frame_idx in range(latents.shape[0]):
        frame = latents[frame_idx:frame_idx + 1].to(vae.dtype)
        video.append(vae.decode(frame).sample)
    video = torch.cat(video)
    video = rearrange(video, "(b f) c h w -> b c f h w", f=video_length)
    video = (video / 2 + 0.5).clamp(0, 1)
    return video
