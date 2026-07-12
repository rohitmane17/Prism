"""
Utility helpers for the Video Deepfake Detection module.

Provides common operations such as filename sanitisation, extension validation,
temporary folder cleanup, and video metadata extraction.
"""

import os
import re
import uuid
import logging
import shutil
from pathlib import Path
from datetime import timedelta
from typing import Optional

logger = logging.getLogger(__name__)

# ── Supported formats ──────────────────────────────────────────────────────────
SUPPORTED_VIDEO_EXTENSIONS: set = {
    ".mp4", ".avi", ".mov", ".webm", ".mkv", ".flv", ".wmv", ".m4v"
}


def allowed_video_file(filename: str) -> bool:
    """
    Check whether *filename* has a recognised video extension (case-insensitive).

    Args:
        filename: The original uploaded filename.

    Returns:
        True if the extension is in SUPPORTED_VIDEO_EXTENSIONS.
    """
    if not filename or "." not in filename:
        return False
    ext = Path(filename).suffix.lower()
    return ext in SUPPORTED_VIDEO_EXTENSIONS


def safe_filename(original: str, prefix: str = "vid") -> str:
    """
    Generate a safe, unique filename while preserving the original extension.

    Strips path separators and dangerous characters from *original*, then
    prepends a UUID to avoid collisions.

    Args:
        original: The original uploaded filename.
        prefix:   Optional string prepended to the UUID (default "vid").

    Returns:
        A sanitised filename string, e.g. "vid_a1b2c3d4.mp4".
    """
    ext = Path(original).suffix.lower()
    safe_base = re.sub(r"[^a-zA-Z0-9_\-.]", "", Path(original).stem) or "video"
    return f"{prefix}_{safe_base}_{uuid.uuid4().hex[:8]}{ext}"


def cleanup_temp_folder(folder_path: str, max_age_hours: int = 24) -> int:
    """
    Remove files older than *max_age_hours* from *folder_path*.

    This is intended for ``temp/frames/`` and ``temp/faces/`` directories.
    Skips hidden files and non-file entries.

    Args:
        folder_path:    Absolute or relative path to the temp folder.
        max_age_hours:  Age threshold in hours (default 24).

    Returns:
        Number of files deleted.
    """
    if not os.path.isdir(folder_path):
        logger.warning("cleanup_temp_folder: %s does not exist", folder_path)
        return 0

    now = os.path.getmtime(folder_path)
    cutoff_seconds = max_age_hours * 3600
    deleted = 0

    for entry in os.scandir(folder_path):
        if entry.name.startswith(".") or not entry.is_file():
            continue
        try:
            age = now - entry.stat().st_mtime
            if age > cutoff_seconds:
                os.remove(entry.path)
                deleted += 1
        except Exception as exc:
            logger.warning("Could not remove %s: %s", entry.path, exc)

    if deleted:
        logger.info("cleanup_temp_folder: removed %d stale files from %s",
                     deleted, folder_path)
    return deleted


def format_video_metadata(file_path: str) -> dict:
    """
    Return a dictionary of safe, serialisable video metadata.

    Uses OpenCV to read basic properties of the video at *file_path*.
    All values are converted to native Python types for JSON serialisation.

    Args:
        file_path: Path to the video file.

    Returns:
        Metadata dictionary (may be empty on failure).
    """
    try:
        import cv2
    except ImportError:
        logger.warning("cv2 (OpenCV) not available — metadata will be minimal")
        return {}

    try:
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            logger.warning("format_video_metadata: could not open %s", file_path)
            return {}

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = total_frames / fps if fps > 0 else 0.0
        codec = int(cap.get(cv2.CAP_PROP_FOURCC))
        cap.release()

        # Decode FOURCC to a human string
        codec_str = "".join(chr((codec >> 8 * i) & 0xFF) for i in range(4))

        return {
            "filename": Path(file_path).name,
            "file_size_bytes": os.path.getsize(file_path) if os.path.exists(file_path) else 0,
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "duration_sec": round(duration_sec, 2),
            "duration_str": str(timedelta(seconds=int(duration_sec))),
            "codec": codec_str.strip(),
        }
    except Exception as exc:
        logger.error("format_video_metadata error for %s: %s", file_path, exc)
        return {}


def get_video_metadata(file_path: str) -> dict:
    """Alias for ``format_video_metadata`` for readability in service code."""
    return format_video_metadata(file_path)
