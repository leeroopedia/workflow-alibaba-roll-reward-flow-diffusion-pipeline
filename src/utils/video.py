"""Video I/O and processing utilities."""

import logging
import os

import imageio
import numpy as np
import torch
from torchvision.io import write_video

logger = logging.getLogger(__name__)


def save_video(
    video_frames: np.ndarray,
    filename: str,
    output_dir: str,
    fps: int = 16,
) -> str:
    """Save video frames to disk as MP4 or PNG (for single-frame videos).

    Args:
        video_frames: Video data of shape (T, H, W, C) with uint8 values.
        filename: Output filename (with or without extension).
        output_dir: Directory to save the video.
        fps: Frames per second for video output.

    Returns:
        Path to the saved file.
    """
    os.makedirs(output_dir, exist_ok=True)

    if video_frames.shape[0] == 1:
        # Single frame - save as image
        if not filename.endswith(".png"):
            filename = filename.rsplit(".", 1)[0] + ".png"
        output_path = os.path.join(output_dir, filename)
        imageio.imwrite(output_path, video_frames[0])
    else:
        # Multi-frame - save as video
        if not filename.endswith(".mp4"):
            filename = filename.rsplit(".", 1)[0] + ".mp4"
        output_path = os.path.join(output_dir, filename)
        video_tensor = torch.from_numpy(video_frames)
        write_video(output_path, video_tensor, fps=fps, video_codec="libx264")

    logger.debug("Saved video to %s", output_path)
    return output_path
