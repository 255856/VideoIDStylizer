"""Utility functions for the Gradio web interface."""

import os
import tempfile
import cv2
import numpy as np
from PIL import Image


def read_video_frames(video_path: str, max_frames: int = 16) -> list:
    """Read frames from a video file.

    Args:
        video_path: path to video file
        max_frames: maximum number of frames to read

    Returns:
        list of (H, W, 3) uint8 BGR frames
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def save_uploaded_file(uploaded_file, target_dir: str) -> str:
    """Save an uploaded file (from Gradio) to a target directory.

    Args:
        uploaded_file: file path from gr.File or gr.Image
        target_dir: destination directory

    Returns:
        saved file path
    """
    os.makedirs(target_dir, exist_ok=True)
    if uploaded_file is None:
        return None

    basename = os.path.basename(uploaded_file)
    target_path = os.path.join(target_dir, basename)

    # If already in target dir, return as-is
    if os.path.abspath(uploaded_file) == os.path.abspath(target_path):
        return target_path

    img = Image.open(uploaded_file)
    img.save(target_path)
    return target_path


def create_comparison_grid(frame1: np.ndarray, frame2: np.ndarray, frame3: np.ndarray) -> np.ndarray:
    """Create a side-by-side comparison of 3 frames.

    Args:
        frame1, frame2, frame3: (H, W, 3) BGR arrays

    Returns:
        (H, 3*W, 3) concatenated image
    """
    # Resize to same height
    h = max(frame1.shape[0], frame2.shape[0], frame3.shape[0])
    frames = []
    for f in [frame1, frame2, frame3]:
        if f is None:
            f = np.zeros((h, h, 3), dtype=np.uint8)
        if f.shape[0] != h:
            ratio = h / f.shape[0]
            w = int(f.shape[1] * ratio)
            f = cv2.resize(f, (w, h))
        frames.append(f)

    return np.hstack(frames)
