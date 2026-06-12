"""Video pipeline: read → detect → match → track/decide → blur → write."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .blurring import DEFAULT_MARGIN, blur_region
from .decision import DecisionConfig
from .detection import FaceDetector
from .matching import Matcher
from .tracking import FaceTracker, TrackerConfig
from .types import MatchResult


@dataclass
class FrameStats:
    faces_detected: int = 0
    faces_blurred: int = 0
    faces_cleared: int = 0
    best_similarity: float = 0.0  # highest match similarity among this frame's faces


@dataclass
class PipelineStats:
    frames: int = 0
    per_frame: list[FrameStats] = field(default_factory=list)

    @property
    def total_blurred(self) -> int:
        return sum(f.faces_blurred for f in self.per_frame)

    @property
    def total_cleared(self) -> int:
        return sum(f.faces_cleared for f in self.per_frame)

    @property
    def max_similarity(self) -> float:
        return max((f.best_similarity for f in self.per_frame), default=0.0)

    def similarity_summary(self) -> str:
        sims = sorted(f.best_similarity for f in self.per_frame if f.faces_detected)
        if not sims:
            return "no faces detected"
        mid = sims[len(sims) // 2]
        return f"best-match similarity per frame: max={sims[-1]:.3f} median={mid:.3f} min={sims[0]:.3f}"


class BlurPipeline:
    def __init__(
        self,
        detector: FaceDetector,
        matcher: Matcher,
        decision_config: DecisionConfig | None = None,
        tracker_config: TrackerConfig | None = None,
        blur_margin: float = DEFAULT_MARGIN,
        debug: bool = False,
    ) -> None:
        self.detector = detector
        self.matcher = matcher
        self.decision_config = decision_config or DecisionConfig()
        self.tracker_config = tracker_config or TrackerConfig()
        self.blur_margin = blur_margin
        self.debug = debug

    def process_frame(
        self, frame: np.ndarray, tracker: FaceTracker
    ) -> tuple[np.ndarray, FrameStats]:
        """Process one BGR frame in place. Returns (frame, stats)."""
        detections = self.detector.detect(frame)
        matches: list[MatchResult | None] = [
            self.matcher.best_match(d.embedding) if d.embedding is not None else None
            for d in detections
        ]
        tracks = tracker.update(detections, matches)

        stats = FrameStats(
            faces_detected=len(detections),
            best_similarity=max((m.similarity for m in matches if m), default=0.0),
        )
        for track in tracks:
            if track.state.should_blur:
                blur_region(frame, track.bbox, self.blur_margin)
                stats.faces_blurred += 1
            else:
                stats.faces_cleared += 1
            if self.debug:
                self._draw_debug(frame, track)
        return frame, stats

    def process_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        progress: bool = False,
        on_progress=None,  # optional callback(frame_idx, total_frames)
    ) -> PipelineStats:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {input_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise IOError(f"cannot open video writer: {output_path}")

        tracker = FaceTracker(self.tracker_config, self.decision_config)
        stats = PipelineStats()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame, frame_stats = self.process_frame(frame, tracker)
                writer.write(frame)
                stats.frames += 1
                stats.per_frame.append(frame_stats)
                if progress and stats.frames % 30 == 0:
                    pct = f" ({100 * stats.frames // total}%)" if total > 0 else ""
                    print(f"  frame {stats.frames}/{total or '?'}{pct}")
                if on_progress is not None and stats.frames % 5 == 0:
                    on_progress(stats.frames, total)
        finally:
            cap.release()
            writer.release()
        return stats

    @staticmethod
    def _draw_debug(frame: np.ndarray, track) -> None:
        b = track.bbox
        blurred = track.state.should_blur
        color = (0, 0, 255) if blurred else (0, 255, 0)  # red=blurred, green=clear
        cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), color, 2)
        label = (
            f"#{track.track_id} BLUR"
            if blurred
            else f"#{track.track_id} {track.state.streak_user}"
        )
        cv2.putText(
            frame, label, (b.x1, max(12, b.y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )
