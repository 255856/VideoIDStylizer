"""TIC: Temporal Identity Consistency metric.

Measures identity stability across video frames using ArcFace cosine similarity
between adjacent frames.
"""

import os
import numpy as np
import cv2
from insightface.app import FaceAnalysis

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_insightface_root = os.path.join(_project_root, "third_party", "InstantID", "gradio_demo")


class TICCalculator:
    def __init__(self, device="cuda", det_size=(512, 512)):
        self.app = FaceAnalysis(
            name="antelopev2",
            root=_insightface_root,
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=det_size)

    def calculate(self, video_path: str) -> dict:
        """Compute TIC for a video file.

        Args:
            video_path: path to a video file

        Returns:
            dict with keys: tic_mean, tic_std, valid_frames, total_frames
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        if len(frames) < 2:
            return {"tic_mean": 0.0, "tic_std": 0.0, "valid_frames": len(frames), "total_frames": len(frames)}

        return self.calculate_from_frames(frames)

    def calculate_from_frames(self, frames: list) -> dict:
        """Compute TIC from a list of frames (BGR uint8 numpy arrays)."""
        features = []
        for frame in frames:
            faces = self.detect_faces(frame)
            if faces:
                features.append(faces[0].normed_embedding)
            else:
                features.append(None)

        similarities = []
        for i in range(len(features) - 1):
            if features[i] is not None and features[i + 1] is not None:
                sim = np.dot(features[i], features[i + 1])
                similarities.append(sim)

        if not similarities:
            return {"tic_mean": 0.0, "tic_std": 0.0, "valid_frames": sum(1 for f in features if f is not None), "total_frames": len(frames)}

        return {
            "tic_mean": float(np.mean(similarities)),
            "tic_std": float(np.std(similarities)),
            "valid_frames": sum(1 for f in features if f is not None),
            "total_frames": len(frames),
        }

    def detect_faces(self, frame: np.ndarray):
        """Detect faces in a BGR frame."""
        return self.app.get(frame)
