"""
Frame extractor for Video Deepfake Detection.

Extracts a representative set of frames from a video file so they can be fed
into the existing DeepfakeScanner image-analysis pipeline.

Two strategies are supported:
    1. **Uniform interval** — evenly space samples across the full duration.
    2. **Keyframe-only** — decode only I-frames (fast, may skip content).

The caller chooses the strategy via ``mode``.  The default is uniform.
"""

import os
import logging
from typing import List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class FrameExtractor:
    """
    Extract frames from a video for downstream deepfake analysis.

    Usage::

        extractor = FrameExtractor(output_dir="temp/frames")
        paths = extractor.extract_uniform(
            video_path="uploads/videos/demo.mp4",
            num_frames=15,
        )
    """

    def __init__(self, output_dir: str = "temp/frames"):
        """
        Args:
            output_dir: Directory where extracted frame images will be written.
                        Created automatically if it does not exist.
        """
        self._output_dir = output_dir
        os.makedirs(self._output_dir, exist_ok=True)

    # ── public API ─────────────────────────────────────────────────────────────

    def extract_uniform(self, video_path: str, num_frames: int = 15,
                        prefix: str = "frame") -> List[str]:
        """
        Extract *num_frames* evenly spaced frames across the video duration.

        Args:
            video_path: Path to the input video file.
            num_frames: Number of frames to extract (default 15).
            prefix:     Filename prefix for extracted images (default "frame").

        Returns:
            List of absolute paths to the extracted JPEG frames.
            May return fewer than *num_frames* if the video is very short.
        """
        logger.info("extract_uniform: %s  frames=%d", video_path, num_frames)

        import cv2
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            raise ValueError(f"Video has no readable frames: {video_path}")

        # Compute indices evenly spaced across the timeline
        import numpy as np
        indices = np.linspace(0, total - 1, min(num_frames, total),
                              dtype=int).tolist()

        out_paths: List[str] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue

            out_name = f"{prefix}_{idx:06d}.jpg"
            out_path = os.path.join(self._output_dir, out_name)
            cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            out_paths.append(out_path)

        cap.release()
        logger.info("extract_uniform: extracted %d/%d frames",
                     len(out_paths), len(indices))
        return out_paths

    def extract_keyframes(self, video_path: str,
                          max_frames: int = 30,
                          prefix: str = "keyframe") -> List[str]:
        """
        Extract only keyframes (I-frames) from the video.

        This is faster than uniform extraction but can miss gradual
        manipulations across P/B-frames.

        Args:
            video_path: Path to the input video file.
            max_frames: Upper limit on the number of keyframes to return.
            prefix:     Filename prefix for extracted images (default "keyframe").

        Returns:
            List of absolute paths to extracted JPEG keyframes.
        """
        logger.info("extract_keyframes: %s  max=%d", video_path, max_frames)

        import cv2
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")

        out_paths: List[str] = []
        frame_idx = 0

        while len(out_paths) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            # Check if this frame is a keyframe
            if self._is_keyframe(cap):
                out_name = f"{prefix}_{frame_idx:06d}.jpg"
                out_path = os.path.join(self._output_dir, out_name)
                cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                out_paths.append(out_path)

            frame_idx += 1

        cap.release()
        logger.info("extract_keyframes: extracted %d keyframes", len(out_paths))
        return out_paths

    # ── helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _is_keyframe(cap: "cv2.VideoCapture") -> bool:
        """Return True if the current frame is an I-frame (keyframe)."""
        try:
            # OpenCV exposes the frame type via a private flag on some backends;
            # 0 indicates I-frame.  We fall through gracefully on failure.
            raw_type = cap.get(getattr(cv2, "CAP_PROP_FRAME_TYPE", 0xFF))
            return raw_type == 0
        except Exception:
            pass
        return False

    def cleanup(self, older_than_hours: int = 24) -> int:
        """
        Remove stale extracted frames from the output directory.

        Delegates to ``cleanup_temp_folder`` from the utils module.

        Returns:
            Number of files removed.
        """
        from .utils import cleanup_temp_folder
        return cleanup_temp_folder(self._output_dir,
                                   max_age_hours=older_than_hours)
