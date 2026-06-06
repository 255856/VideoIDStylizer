"""SCRFD face detection wrapper using insightface."""

import os
import numpy as np
import torch
import torch.nn.functional as F
from insightface.app import FaceAnalysis

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_insightface_root = os.path.join(_project_root, "third_party", "InstantID", "gradio_demo")


class FaceDetector:
    """Thin wrapper around insightface.app.FaceAnalysis for SCRFD face detection."""

    def __init__(self, device="cuda", det_size=(512, 512)):
        self.app = FaceAnalysis(
            name="antelopev2",
            root=_insightface_root,
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=det_size)

    def detect_face_bbox(self, frame: np.ndarray, min_conf: float = 0.5):
        """Detect faces in a frame.

        Args:
            frame: (H, W, 3) uint8 BGR image
            min_conf: minimum confidence threshold

        Returns:
            list of dicts with keys: bbox, kps, det_score, embedding
        """
        faces = self.app.get(frame)
        if not faces:
            return []
        return [f for f in faces if f.get("det_score", 1.0) >= min_conf]

    def get_largest_face(self, frame: np.ndarray):
        """Get the largest face in the frame."""
        faces = self.detect_face_bbox(frame)
        if not faces:
            return None
        return max(faces, key=lambda x: (x["bbox"][2] - x["bbox"][0]) * (x["bbox"][3] - x["bbox"][1]))


def generate_face_mask(
    frames: torch.Tensor,
    bboxes_list: list,
    face_weight: float = 5.0,
    bg_weight: float = 0.1,
) -> torch.Tensor:
    """Generate a spatial weight mask emphasizing face regions.

    Args:
        frames: (F, H, W, 3) tensor of video frames in [0, 255]
        bboxes_list: list of face detection results per frame
        face_weight: weight for face regions
        bg_weight: weight for background regions

    Returns:
        mask: (F, 1, H_latent, W_latent) tensor for latent-space weighting
    """
    F_frames, H, W, _ = frames.shape
    # Latent spatial dims
    H_lat, W_lat = H // 8, W // 8
    mask = torch.full((F_frames, H_lat, W_lat), bg_weight, dtype=torch.float32)

    for f_idx, faces in enumerate(bboxes_list):
        if not faces:
            continue
        for face in faces:
            x1, y1, x2, y2 = face["bbox"]
            # Map pixel coords to latent coords
            x1_l = max(0, int(x1 / 8))
            y1_l = max(0, int(y1 / 8))
            x2_l = min(W_lat, int(x2 / 8) + 1)
            y2_l = min(H_lat, int(y2 / 8) + 1)
            if x2_l > x1_l and y2_l > y1_l:
                mask[f_idx, y1_l:y2_l, x1_l:x2_l] = face_weight

    return mask.unsqueeze(1)  # (F, 1, H_lat, W_lat)
