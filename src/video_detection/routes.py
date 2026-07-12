"""
Flask Blueprint for Video Deepfake Detection endpoints.

All routes return JSON placeholders.  Inference will be wired in a future step
by calling ``VideoDetectionService.process_video()`` from the existing
``DeepfakeScanner`` singleton.

Blueprint name: ``video_bp``
URL prefix:     ``/video``
"""

import logging
from flask import Blueprint, request, jsonify, current_app
from .service import VideoDetectionService
from .utils import SUPPORTED_VIDEO_EXTENSIONS

logger = logging.getLogger(__name__)

video_bp = Blueprint("video_bp", __name__, url_prefix="/video")


def _get_service() -> VideoDetectionService:
    """Return (or create) a ``VideoDetectionService`` bound to the current app."""
    if not hasattr(current_app, "_video_detection_service"):
        current_app._video_detection_service = VideoDetectionService(
            app=current_app._get_current_object()
        )
    return current_app._video_detection_service


# ── Routes ─────────────────────────────────────────────────────────────────────


@video_bp.route("", methods=["GET"])
def video_index():
    """
    GET /video

    Return a status summary of the video detection module.
    This is a placeholder — no inference is performed.
    """
    return jsonify({
        "module": "Video Deepfake Detection",
        "status": "active",
        "version": "1.0.0",
        "supported_formats": sorted(SUPPORTED_VIDEO_EXTENSIONS),
        "endpoints": {
            "upload": "/video/upload",
            "status": "/video/status",
            "result": "/video/result/<id>",
        },
    }), 200


@video_bp.route("/upload", methods=["POST"])
def video_upload():
    """
    POST /video/upload

    Accept a video file upload, validate it, and return a placeholder response.

    Expected form-data:
        - ``video``: The video file.

    Returns a JSON placeholder.  Actual frame extraction and deepfake analysis
    will be added in a future implementation.
    """
    service = _get_service()

    # ── Validate ───────────────────────────────────────────────────────────────
    if "video" not in request.files:
        return jsonify({"error": "No video file provided. Use form field 'video'."}), 400

    file_storage = request.files["video"]
    error = service.validate_upload(file_storage)
    if error:
        return jsonify({"error": error}), 400

    # ── Save ──────────────────────────────────────────────────────────────────
    saved_path = service.save_upload(file_storage)

    # ── Placeholder response ───────────────────────────────────────────────────
    import uuid
    video_id = uuid.uuid4().hex[:12]

    return jsonify({
        "success": True,
        "video_id": video_id,
        "filename": file_storage.filename,
        "saved_path": saved_path,
        "message": (
            "Video uploaded successfully. "
            "Deepfake analysis is not yet implemented — "
            "this is a placeholder response."
        ),
        "next_steps": {
            "check_status": f"/video/status?id={video_id}&path={saved_path}",
            "get_result": f"/video/result/{video_id}",
        },
    }), 201


@video_bp.route("/status", methods=["GET"])
def video_status():
    """
    GET /video/status

    Return the current status of a video analysis job.

    Query parameters:
        - ``id``   (optional): Video job identifier.
        - ``path`` (optional): Path to the saved video file.

    Returns a JSON placeholder.  Job tracking will be added in a future
    implementation.
    """
    job_id = request.args.get("id", "unknown")
    video_path = request.args.get("path", "")

    metadata = {}
    if video_path:
        from .utils import format_video_metadata
        metadata = format_video_metadata(video_path)

    return jsonify({
        "video_id": job_id,
        "status": "pending",
        "progress_percent": 0,
        "metadata": metadata,
        "message": "Analysis not started — placeholder endpoint.",
    }), 200


@video_bp.route("/result/<video_id>", methods=["GET"])
def video_result(video_id: str):
    """
    GET /video/result/<video_id>

    Retrieve the analysis result for a previously uploaded video.

    Args:
        video_id: Unique identifier returned by the upload endpoint.

    Returns a JSON placeholder.  Result caching and retrieval will be added
    in a future implementation.
    """
    return jsonify({
        "success": False,
        "video_id": video_id,
        "error": "Video analysis not yet implemented.",
        "message": (
            "This endpoint is a placeholder. "
            "Once video deepfake detection is wired in, "
            "results will be returned here."
        ),
    }), 200
