"""
PRISM Video Deepfake Detection Package

This package provides the infrastructure for video-based deepfake detection
by reusing the existing image detection pipeline from deepfake_scanner.py.

Each extracted video frame is passed through the existing DeepfakeScanner
to detect AI-generated or manipulated content across the temporal dimension.

Modules:
    routes.py          — Flask Blueprint with placeholder endpoints
    service.py         — VideoDetectionService orchestration layer
    frame_extractor.py — Video frame extraction (keyframe / interval-based)
    face_cropper.py    — Face detection and cropping for per-face analysis
    temporal_analysis.py — Temporal consistency scoring across frames
    utils.py           — Shared helpers (extensions, filename, cleanup, metadata)
"""

from .service import VideoDetectionService
from .frame_extractor import FrameExtractor
from .face_cropper import FaceCropper
from .temporal_analysis import TemporalAnalyzer
from .utils import (
    allowed_video_file,
    safe_filename,
    cleanup_temp_folder,
    format_video_metadata,
    get_video_metadata,
    SUPPORTED_VIDEO_EXTENSIONS,
)

__all__ = [
    "VideoDetectionService",
    "FrameExtractor",
    "FaceCropper",
    "TemporalAnalyzer",
    "allowed_video_file",
    "safe_filename",
    "cleanup_temp_folder",
    "format_video_metadata",
    "get_video_metadata",
    "SUPPORTED_VIDEO_EXTENSIONS",
]
