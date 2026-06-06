"""Adaptive face-region-aware loss for identity refinement."""

import torch
import torch.nn.functional as F
import numpy as np
from einops import rearrange


class AdaptiveFaceLoss:
    """Computes a weighted MSE loss that emphasizes face regions.

    The loss uses SCRFD to detect face regions in decoded latent frames
    and applies higher weight to face pixels during optimization.
    """

    def __init__(self, vae, face_detector, face_weight=5.0, bg_weight=0.1):
        self.vae = vae
        self.face_detector = face_detector
        self.face_weight = face_weight
        self.bg_weight = bg_weight

    @torch.enable_grad()
    def __call__(self, latents: torch.Tensor, target_latents: torch.Tensor) -> torch.Tensor:
        """Compute adaptive face-weighted MSE loss.

        Args:
            latents: (1, C, F, H, W) predicted latents (on GPU, requires_grad)
            target_latents: (1, C, F, H, W) target latents (on GPU)

        Returns:
            scalar loss value
        """
        device = latents.device
        F_len = latents.shape[2]

        # Decode latents to pixel space for face detection
        with torch.no_grad():
            pixel_frames = self._decode_latents_fast(latents)  # (F, H, W, 3) uint8
            pixel_frames_np = pixel_frames.cpu().numpy().astype(np.uint8)

        # Detect faces per frame
        bboxes_list = [self.face_detector.detect_face_bbox(pixel_frames_np[i]) for i in range(F_len)]

        # Generate per-frame face mask in pixel space
        _, H, W, _ = pixel_frames.shape
        pixel_mask = torch.full((F_len, H, W), self.bg_weight, device=device, dtype=latents.dtype)
        for f_idx, faces in enumerate(bboxes_list):
            for face in faces:
                x1, y1, x2, y2 = face["bbox"]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                x1 = max(0, x1); y1 = max(0, y1); x2 = min(W, x2); y2 = min(H, y2)
                pixel_mask[f_idx, y1:y2, x1:x2] = self.face_weight

        # Downsample mask to latent resolution
        H_lat, W_lat = latents.shape[-2], latents.shape[-1]
        latent_mask = F.interpolate(
            pixel_mask.unsqueeze(1), size=(H_lat, W_lat), mode="bilinear"
        )  # (F, 1, H_lat, W_lat)

        # Reshape to match latent shape: (1, C, F, H_lat, W_lat)
        latent_mask = latent_mask.squeeze(1).unsqueeze(0).unsqueeze(1)  # (1, 1, F, H_lat, W_lat)

        # Weighted MSE
        diff = (latents - target_latents) ** 2
        weighted_diff = diff * latent_mask
        return weighted_diff.mean()

    def _decode_latents_fast(self, latents: torch.Tensor) -> torch.Tensor:
        """Fast approximate decode for face detection purposes."""
        lat = latents.detach()
        lat = 1 / 0.18215 * lat
        F_len = lat.shape[2]
        lat = rearrange(lat, "b c f h w -> (b f) c h w").to(self.vae.dtype)
        frames = []
        for i in range(lat.shape[0]):
            frame = self.vae.decode(lat[i:i + 1]).sample
            frames.append(frame)
        video = torch.cat(frames)
        video = rearrange(video, "(b f) c h w -> b c f h w", f=F_len)
        video = (video / 2 + 0.5).clamp(0, 1)
        video = rearrange(video, "b c f h w -> (b f) h w c")
        video = (video * 255).to(torch.uint8)
        return video


def compute_identity_loss(
    latents: torch.Tensor,
    vae,
    face_detector,
    target_embedding: np.ndarray,
    identity_weight: float = 0.1,
) -> torch.Tensor:
    """Optional identity consistency loss using ArcFace embeddings.

    Args:
        latents: (1, C, F, H, W) predicted latents
        vae: AutoencoderKL
        face_detector: FaceDetector instance
        target_embedding: (512,) target ArcFace embedding
        identity_weight: scaling factor

    Returns:
        scalar identity loss (1 - cosine_similarity)
    """
    device = latents.device
    F_len = latents.shape[2]

    # Decode to pixels
    lat = latents.detach()
    lat = 1 / 0.18215 * lat
    lat = rearrange(lat, "b c f h w -> (b f) c h w").to(vae.dtype)
    frames = []
    for i in range(lat.shape[0]):
        frames.append(rearrange(vae.decode(lat[i:i + 1]).sample, "b c h w -> (b) c h w"))
    video = torch.cat(frames)
    video = rearrange(video, "(b f) c h w -> b c f h w", f=F_len)
    video = (video / 2 + 0.5).clamp(0, 1)
    video = rearrange(video, "b c f h w -> (b f) h w c")
    video_np = (video.cpu().numpy() * 255).astype(np.uint8)

    target_tensor = torch.tensor(target_embedding, device=device)

    id_loss = 0.0
    valid_frames = 0
    for i in range(video_np.shape[0]):
        face = face_detector.get_largest_face(video_np[i])
        if face is not None and face.get("embedding") is not None:
            emb = torch.tensor(face["embedding"], device=device)
            cos_sim = F.cosine_similarity(emb.unsqueeze(0), target_tensor.unsqueeze(0))
            id_loss += 1 - cos_sim
            valid_frames += 1

    if valid_frames == 0:
        return torch.tensor(0.0, device=device)

    return identity_weight * (id_loss / valid_frames)
