"""
Face cropper for Video Deepfake Detection.

Detects faces in video frames and crops them into individual images
so the existing DeepfakeScanner can perform per-face AI/deepfake analysis.

Uses OpenCV's DNN-based face detector (Caffe model) as the primary detector
and falls back to Haar cascades if the DNN model is unavailable.
"""

import os
import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Minimum face size (width or height in pixels) to consider valid.
MIN_FACE_SIZE: int = 32

# Padding ratio added around each detected face bounding box.
PADDING_RATIO: float = 0.15


@dataclass
class FaceCropResult:
    """Represents a single detected-and-cropped face from a video frame."""

    face_image_path: str          # Path to the saved face crop JPEG
    bounding_box: Tuple[int, int, int, int]  # (x, y, w, h) in original frame
    confidence: float              # Detection confidence (0.0 — 1.0)
    frame_index: int               # Source frame index within the video


class FaceCropper:
    """
    Detect and crop faces from video frames.

    Usage::

        cropper = FaceCropper(output_dir="temp/faces")
        results = cropper.crop_faces_from_frame(
            frame_path="temp/frames/frame_000000.jpg",
            frame_index=0,
        )
    """

    def __init__(self, output_dir: str = "temp/faces"):
        """
        Args:
            output_dir: Directory where cropped face images will be saved.
                        Created automatically if it does not exist.
        """
        self._output_dir = output_dir
        os.makedirs(self._output_dir, exist_ok=True)

        # Attempt to load DNN-based face detector
        self._dnn_net = self._load_dnn_detector()
        self._haar_cascade = self._load_haar_fallback()

    # ── public API ─────────────────────────────────────────────────────────────

    def crop_faces_from_frame(self, frame_path: str,
                              frame_index: int,
                              min_confidence: float = 0.5) -> List[FaceCropResult]:
        """
        Detect faces in a single video frame and save each as a separate JPEG.

        Args:
            frame_path:    Path to the source frame image.
            frame_index:   The index of this frame in the video timeline.
            min_confidence: Minimum detection confidence threshold (default 0.5).

        Returns:
            A list of ``FaceCropResult`` objects, one per detected face.
            Returns an empty list if no faces are found or the frame cannot be read.
        """
        frame = cv2.imread(frame_path)
        if frame is None:
            logger.warning("crop_faces_from_frame: cannot read %s", frame_path)
            return []

        results: List[FaceCropResult] = []

        if self._dnn_net is not None:
            boxes = self._detect_faces_dnn(frame, min_confidence)
        elif self._haar_cascade is not None:
            boxes = self._detect_faces_haar(frame)
        else:
            logger.warning("No face detector available — skipping frame %d",
                           frame_index)
            return []

        for idx, (x, y, w, h, conf) in enumerate(boxes):
            # Clamp coordinates to frame boundaries
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)

            if x2 - x1 < MIN_FACE_SIZE or y2 - y1 < MIN_FACE_SIZE:
                continue

            face_crop = frame[y1:y2, x1:x2]
            out_name = f"face_f{frame_index:06d}_c{idx:02d}.jpg"
            out_path = os.path.join(self._output_dir, out_name)
            cv2.imwrite(out_path, face_crop, [cv2.IMWRITE_JPEG_QUALITY, 92])

            results.append(FaceCropResult(
                face_image_path=out_path,
                bounding_box=(x1, y1, x2 - x1, y2 - y1),
                confidence=conf,
                frame_index=frame_index,
            ))

        logger.debug("crop_faces_from_frame[%d]: %d faces found",
                     frame_index, len(results))
        return results

    def batch_crop(self, frame_paths: List[Tuple[str, int]],
                   min_confidence: float = 0.5) -> List[List[FaceCropResult]]:
        """
        Crop faces from a batch of frames in one call.

        Args:
            frame_paths: List of ``(frame_path, frame_index)`` tuples.
            min_confidence: Minimum detection confidence.

        Returns:
            A list parallel to *frame_paths*, each entry being the list of
            ``FaceCropResult`` for that frame.
        """
        return [
            self.crop_faces_from_frame(path, idx, min_confidence)
            for path, idx in frame_paths
        ]

    def cleanup(self, older_than_hours: int = 24) -> int:
        """
        Remove stale face crop images from the output directory.

        Delegates to ``cleanup_temp_folder`` from the utils module.

        Returns:
            Number of files removed.
        """
        from .utils import cleanup_temp_folder
        return cleanup_temp_folder(self._output_dir,
                                   max_age_hours=older_than_hours)

    # ── internal detection helpers ─────────────────────────────────────────────

    def _load_dnn_detector(self):
        """Load OpenCV DNN face detector (Caffe model)."""
        try:
            # Check for the prototxt / caffemodel shipped with OpenCV
            import cv2.dnn
            proto = cv2.data.haarcascades + "deploy.prototxt"
            model = cv2.data.haarcascades + "res10_300x300_ssd_iter_140000.caffemodel"
            if os.path.exists(proto) and os.path.exists(model):
                return cv2.dnn.readNetFromCaffe(proto, model)
            # Try known OpenCV package paths
            alt_proto = os.path.join(os.path.dirname(cv2.__file__),
                                     "data", "deploy.prototxt")
            alt_model = os.path.join(os.path.dirname(cv2.__file__),
                                     "data",
                                     "res10_300x300_ssd_iter_140000.caffemodel")
            if os.path.exists(alt_proto) and os.path.exists(alt_model):
                return cv2.dnn.readNetFromCaffe(alt_proto, alt_model)
        except Exception as exc:
            logger.debug("Could not load DNN face detector: %s", exc)
        return None

    def _load_haar_fallback(self):
        """Load Haar cascade classifier as fallback."""
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if os.path.exists(cascade_path):
                return cv2.CascadeClassifier(cascade_path)
        except Exception as exc:
            logger.debug("Could not load Haar cascade: %s", exc)
        return None

    def _detect_faces_dnn(self, frame, min_confidence: float
                          ) -> List[Tuple[int, int, int, int, float]]:
        """Run DNN-based face detection."""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                     (104.0, 177.0, 123.0))
        self._dnn_net.setInput(blob)
        detections = self._dnn_net.forward()

        results: List[Tuple[int, int, int, int, float]] = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < min_confidence:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            # Apply padding
            pad_x = int((x2 - x1) * PADDING_RATIO)
            pad_y = int((y2 - y1) * PADDING_RATIO)
            results.append(
                (x1 - pad_x, y1 - pad_y,
                 x2 - x1 + 2 * pad_x, y2 - y1 + 2 * pad_y,
                 conf)
            )
        return results

    def _detect_faces_haar(self, frame
                           ) -> List[Tuple[int, int, int, int, float]]:
        """Run Haar cascade face detection."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._haar_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE)
        )
        return [(x, y, w, h, 1.0) for (x, y, w, h) in faces]



