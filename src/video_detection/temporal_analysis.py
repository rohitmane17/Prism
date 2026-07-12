"""
Temporal analysis for Video Deepfake Detection.

Analyses per-frame deepfake scores across the video timeline to produce
an overall verdict.  Pure statistical aggregation — no AI model here.

Key operations:
    - Aggregate per-frame scores into a single video-level score.
    - Detect temporal consistency anomalies (frames that flip real ↔ fake).
    - Identify the most suspicious window in the video.
"""

import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from statistics import mean, stdev

logger = logging.getLogger(__name__)


@dataclass
class FrameScore:
    """Holds the deepfake score for a single video frame."""

    frame_index: int
    frame_path: str
    ai_score: float         # Probability that the frame is AI-generated (0–1)
    face_score: float       # Probability of facial manipulation (0–1)
    label: str              # Per-frame classification label


@dataclass
class TemporalResult:
    """Aggregated temporal analysis result for an entire video."""

    video_level_score: float          # Weighted score across all frames (0–1)
    video_level_label: str            # Final classification label
    mean_ai_score: float              # Mean AI score across frames
    std_ai_score: float               # Standard deviation of AI scores
    mean_face_score: float            # Mean face-manipulation score
    anomaly_frame_count: int          # Number of frames with inconsistent scores
    most_suspicious_window: Tuple[int, int]  # (start_idx, end_idx) of highest-scoring segment
    per_frame_scores: List[FrameScore] = field(default_factory=list)


class TemporalAnalyzer:
    """
    Aggregate per-frame deepfake scores into a temporal verdict.

    Usage::

        analyzer = TemporalAnalyzer()
        result = analyzer.analyze(frame_scores)
    """

    # A frame is considered "anomalous" if its score deviates > 2 std from
    # the running mean of adjacent frames.
    ANOMALY_Z_SCORE: float = 2.0

    # Minimum number of consecutive frames to qualify as a "suspicious window".
    MIN_WINDOW_SIZE: int = 3

    def analyze(self, frame_scores: List[FrameScore]) -> TemporalResult:
        """
        Run temporal analysis on a list of per-frame scores.

        Args:
            frame_scores: Ordered list of ``FrameScore`` objects, one per frame.

        Returns:
            A ``TemporalResult`` with aggregated metrics.
        """
        if not frame_scores:
            return TemporalResult(
                video_level_score=0.0,
                video_level_label="No frames analyzed",
                mean_ai_score=0.0,
                std_ai_score=0.0,
                mean_face_score=0.0,
                anomaly_frame_count=0,
                most_suspicious_window=(0, 0),
                per_frame_scores=[],
            )

        ai_scores = [fs.ai_score for fs in frame_scores]
        face_scores = [fs.face_score for fs in frame_scores]

        mean_ai = mean(ai_scores)
        std_ai = stdev(ai_scores) if len(ai_scores) > 1 else 0.0
        mean_face = mean(face_scores)

        # Combined score: weighted average (same 60/40 split as deepfake_scanner)
        combined = [0.60 * a + 0.40 * f for a, f in zip(ai_scores, face_scores)]
        video_score = mean(combined)

        # Detect anomalous frames
        anomaly_count = self._count_anomalies(combined, mean(combined),
                                              stdev(combined) if len(combined) > 1 else 0.0)

        # Find the most suspicious contiguous window
        suspicious_window = self._find_suspicious_window(combined)

        # Assign a label based on the aggregated score
        label = self._classify(video_score)

        logger.info(
            "TemporalAnalyzer: score=%.3f  label=%s  anomalies=%d  window=%s",
            video_score, label, anomaly_count, suspicious_window,
        )

        return TemporalResult(
            video_level_score=video_score,
            video_level_label=label,
            mean_ai_score=mean_ai,
            std_ai_score=std_ai,
            mean_face_score=mean_face,
            anomaly_frame_count=anomaly_count,
            most_suspicious_window=suspicious_window,
            per_frame_scores=frame_scores,
        )

    # ── internal helpers ───────────────────────────────────────────────────────

    def _count_anomalies(self, scores: List[float],
                         mean_s: float, std_s: float) -> int:
        """Count frames whose score deviates more than ``ANOMALY_Z_SCORE`` std."""
        if std_s == 0.0:
            return 0
        return sum(
            1 for s in scores if abs(s - mean_s) > self.ANOMALY_Z_SCORE * std_s
        )

    def _find_suspicious_window(self, scores: List[float]) -> Tuple[int, int]:
        """
        Locate the contiguous window of >= ``MIN_WINDOW_SIZE`` frames with the
        highest average score.

        Returns:
            ``(start_idx, end_idx)`` — inclusive indices, or ``(0, 0)`` if the
            video has fewer than ``MIN_WINDOW_SIZE`` frames.
        """
        n = len(scores)
        if n < self.MIN_WINDOW_SIZE:
            return (0, 0)

        best_start, best_end, best_avg = 0, 0, 0.0
        for start in range(n - self.MIN_WINDOW_SIZE + 1):
            for end in range(start + self.MIN_WINDOW_SIZE - 1, n):
                window = scores[start:end + 1]
                avg = mean(window)
                if avg > best_avg:
                    best_avg = avg
                    best_start, best_end = start, end
        return (best_start, best_end)

    @staticmethod
    def _classify(score: float) -> str:
        """
        Map a combined video-level score to a label.

        Thresholds mirror the existing ``get_risk_level`` in utils.py
        and the logic in deepfake_scanner.py.
        """
        if score >= 0.60:
            return "Deepfake (Manipulated Video)"
        elif score >= 0.50:
            return "AI-Generated Video"
        elif score >= 0.30:
            return "Suspicious Content"
        else:
            return "Authentic Video"
