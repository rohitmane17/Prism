"""
Video Detection Service — orchestrates the video deepfake analysis pipeline.

This service acts as the single entry-point for video processing.  It:

    - Validates and persists uploaded video files.
    - Delegates frame extraction to ``FrameExtractor``.
    - Feeds each frame (and optional face crops) into the existing
      ``DeepfakeScanner`` image-analysis pipeline.
    - Aggregates per-frame results via ``TemporalAnalyzer``.
    - Returns a structured result dict compatible with the PRISM API.

**No AI model lives here.**  The service reuses ``deepfake_scanner.analyze_image``
for every extracted frame.
"""

import os
import uuid
import logging
import shutil
from typing import Optional, Dict, Any
from datetime import datetime
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .frame_extractor import FrameExtractor
from .face_cropper import FaceCropper
from .temporal_analysis import TemporalAnalyzer, FrameScore, TemporalResult
from .utils import (
    allowed_video_file,
    safe_filename,
    format_video_metadata,
)

logger = logging.getLogger(__name__)


# ── Default configuration (overridable via Flask app config) ───────────────────
DEFAULT_UPLOAD_FOLDER = "uploads/videos"
DEFAULT_PROCESSED_FOLDER = "processed/videos"
DEFAULT_FRAME_FOLDER = "temp/frames"
DEFAULT_FACE_FOLDER = "temp/faces"
DEFAULT_MAX_VIDEO_SIZE_MB = 500
DEFAULT_FRAME_INTERVAL = 15


@dataclass
class VideoDetectionResult:
    """Standardised result returned by ``VideoDetectionService.process_video``."""

    success: bool
    video_id: str
    filename: str
    metadata: dict
    temporal: Optional[dict] = None
    error: Optional[str] = None
    processing_time_sec: Optional[float] = None
    frames_analyzed: int = 0


class VideoDetectionService:
    """
    Orchestrate the end-to-end video deepfake detection workflow.

    Usage::

        service = VideoDetectionService()
        result = service.process_video("uploads/videos/demo.mp4")
    """

    def __init__(self, app: Optional["Flask"] = None):
        """
        Args:
            app: Optional Flask application instance.  When provided,
                 configuration values are read from ``app.config``;
                 otherwise defaults are used.
        """
        self._load_config(app)

        # Ensure all working directories exist
        for folder in (self.upload_folder, self.processed_folder,
                       self.frame_folder, self.face_folder):
            os.makedirs(folder, exist_ok=True)

        self._frame_extractor = FrameExtractor(output_dir=self.frame_folder)
        self._face_cropper = FaceCropper(output_dir=self.face_folder)
        self._temporal_analyzer = TemporalAnalyzer()

    # ── public API ─────────────────────────────────────────────────────────────

    def validate_upload(self, file_storage: "FileStorage") -> Optional[str]:
        """
        Validate an uploaded video file before saving.

        Checks:
            - Filename has an allowed video extension.
            - File size does not exceed ``MAX_VIDEO_SIZE``.

        Args:
            file_storage: A Flask ``FileStorage`` object from ``request.files``.

        Returns:
            An error message string on failure, or ``None`` if validation passes.
        """
        if not file_storage or not file_storage.filename:
            return "No file provided."

        if not allowed_video_file(file_storage.filename):
            return (
                f"Unsupported video format. Allowed: "
                f"{', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}"
            )

        # Check size — we can only approximate by reading the stream length
        file_storage.seek(0, os.SEEK_END)
        size = file_storage.tell()
        file_storage.seek(0)
        max_bytes = self.max_video_size_mb * 1024 * 1024
        if size > max_bytes:
            return (
                f"File exceeds the maximum allowed size of "
                f"{self.max_video_size_mb} MB ({size / 1024 / 1024:.1f} MB)."
            )

        return None

    def save_upload(self, file_storage: "FileStorage") -> str:
        """
        Persist an uploaded video to ``UPLOAD_FOLDER`` with a safe filename.

        Args:
            file_storage: A Flask ``FileStorage`` object.

        Returns:
            Absolute path to the saved file.
        """
        safe_name = safe_filename(file_storage.filename)
        dest = os.path.join(self.upload_folder, safe_name)
        file_storage.save(dest)
        logger.info("save_upload: %s -> %s", file_storage.filename, dest)
        return dest

    def process_video(self, video_path: str,
                      num_frames: Optional[int] = None) -> VideoDetectionResult:
        """
        Run the full video detection pipeline.

        Steps:
            1. Extract metadata from the video file.
            2. Extract uniformly spaced frames (via ``FrameExtractor``).
            3. [Future] Optionally detect and crop faces from each frame.
            4. Pass each frame through the existing ``DeepfakeScanner``.
            5. Aggregate per-frame scores via ``TemporalAnalyzer``.
            6. Return a structured result.

        Args:
            video_path: Absolute or relative path to the saved video file.
            num_frames: Number of frames to sample (defaults to
                        ``FRAME_EXTRACTION_INTERVAL``).

        Returns:
            A ``VideoDetectionResult`` dataclass instance.
        """
        import time
        start_time = time.time()

        video_id = uuid.uuid4().hex[:12]

        if not os.path.isfile(video_path):
            return VideoDetectionResult(
                success=False,
                video_id=video_id,
                filename=Path(video_path).name,
                metadata={},
                error=f"Video file not found: {video_path}",
            )

        # 1. Metadata
        metadata = format_video_metadata(video_path)

        # 2. Extract frames
        frame_count = num_frames or self.frame_extraction_interval
        frame_paths = self._frame_extractor.extract_uniform(
            video_path, num_frames=frame_count
        )

        if not frame_paths:
            return VideoDetectionResult(
                success=False,
                video_id=video_id,
                filename=Path(video_path).name,
                metadata=metadata,
                error="No frames could be extracted from the video.",
            )

        # 3. Run deepfake detection on each frame
        #    (Reuses the existing DeepfakeScanner singleton)
        frame_scores = self._analyze_frames(frame_paths)

        # 4. Temporal aggregation
        temporal_result = self._temporal_analyzer.analyze(frame_scores)

        elapsed = time.time() - start_time
        logger.info(
            "process_video[%s]: %d frames in %.2f sec",
            video_id, len(frame_paths), elapsed,
        )

        return VideoDetectionResult(
            success=True,
            video_id=video_id,
            filename=Path(video_path).name,
            metadata=metadata,
            temporal=asdict(temporal_result),
            processing_time_sec=round(elapsed, 2),
            frames_analyzed=len(frame_paths),
        )

    # ── internal helpers ───────────────────────────────────────────────────────

    def _analyze_frames(self, frame_paths) -> list:
        """
        Feed extracted frames through the existing DeepfakeScanner.

        Each frame JPEG is read as bytes and passed to
        ``deepfake_scanner.analyze_image()``.  Returns a list of
        ``FrameScore`` objects.
        """
        from ..deepfake_scanner import get_deepfake_scanner
        scanner = get_deepfake_scanner()

        frame_scores = []
        for idx, path in enumerate(frame_paths):
            try:
                with open(path, "rb") as fh:
                    image_data = fh.read()
                result = scanner.analyze_image(image_data)
            except Exception as exc:
                logger.warning("Frame %d (%s) analysis failed: %s",
                               idx, path, exc)
                continue

            if not result.get("success", False):
                logger.warning("Frame %d returned error: %s",
                               idx, result.get("error", "unknown"))
                continue

            confidence = result.get("confidence", {})
            frame_scores.append(FrameScore(
                frame_index=idx,
                frame_path=path,
                ai_score=confidence.get("ai_score", 0.0) / 100.0,
                face_score=confidence.get("face_score", 0.0) / 100.0,
                label=result.get("label", "Unknown"),
            ))

        return frame_scores

    def _load_config(self, app: Optional["Flask"]):
        """Read configuration from Flask app config or fall back to defaults."""
        if app is None:
            cfg: Dict[str, Any] = {}
        else:
            cfg = app.config

        self.upload_folder = cfg.get("VIDEO_UPLOAD_FOLDER",
                                     DEFAULT_UPLOAD_FOLDER)
        self.processed_folder = cfg.get("VIDEO_PROCESSED_FOLDER",
                                        DEFAULT_PROCESSED_FOLDER)
        self.frame_folder = cfg.get("VIDEO_FRAME_FOLDER",
                                    DEFAULT_FRAME_FOLDER)
        self.face_folder = cfg.get("VIDEO_FACE_FOLDER",
                                   DEFAULT_FACE_FOLDER)
        self.max_video_size_mb = cfg.get("MAX_VIDEO_SIZE",
                                         DEFAULT_MAX_VIDEO_SIZE_MB)
        self.frame_extraction_interval = cfg.get("FRAME_EXTRACTION_INTERVAL",
                                                  DEFAULT_FRAME_INTERVAL)
        self.temp_cleanup_enabled = cfg.get("TEMP_CLEANUP_ENABLED", True)

    def cleanup_temp(self, older_than_hours: int = 24):
        """Remove stale temporary files from frame and face folders."""
        self._frame_extractor.cleanup(older_than_hours)
        self._face_cropper.cleanup(older_than_hours)
