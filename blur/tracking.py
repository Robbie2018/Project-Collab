"""Greedy IoU-based face tracking across frames. Pure, ML-free.

Tracks carry the blur decision state so it persists across frames; recognition
flicker on one frame can't unblur a face (decision logic handles streaks).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .decision import DecisionConfig, TrackDecisionState, update_track_decision
from .types import BBox, DetectedFace, MatchResult


@dataclass
class Track:
    track_id: int
    bbox: BBox
    state: TrackDecisionState = field(default_factory=TrackDecisionState)
    misses: int = 0  # consecutive frames without a detection


@dataclass
class TrackerConfig:
    iou_threshold: float = 0.3
    # Frames a track survives without a detection. While alive-but-unseen, its
    # last bbox keeps being blurred (fail closed against detector flicker).
    max_misses: int = 5


class FaceTracker:
    def __init__(
        self,
        tracker_config: TrackerConfig | None = None,
        decision_config: DecisionConfig | None = None,
    ) -> None:
        self.tracker_config = tracker_config or TrackerConfig()
        self.decision_config = decision_config or DecisionConfig()
        self._tracks: list[Track] = []
        self._next_id = 0

    def update(
        self,
        detections: list[DetectedFace],
        matches: list[MatchResult | None],
    ) -> list[Track]:
        """Advance one frame. `matches[i]` is the match result for `detections[i]`
        (None if no embedding was available).

        Returns all live tracks; caller blurs every track whose
        state.should_blur is True, at its current bbox.
        """
        if len(detections) != len(matches):
            raise ValueError("detections and matches must be the same length")

        # Greedy assignment: highest-IoU (track, detection) pairs first.
        candidates: list[tuple[float, int, int]] = []
        for ti, track in enumerate(self._tracks):
            for di, det in enumerate(detections):
                iou = track.bbox.iou(det.bbox)
                if iou >= self.tracker_config.iou_threshold:
                    candidates.append((iou, ti, di))
        candidates.sort(reverse=True)

        assigned_tracks: set[int] = set()
        assigned_dets: set[int] = set()
        for iou, ti, di in candidates:
            if ti in assigned_tracks or di in assigned_dets:
                continue
            assigned_tracks.add(ti)
            assigned_dets.add(di)
            track = self._tracks[ti]
            track.bbox = detections[di].bbox
            track.misses = 0
            track.state = update_track_decision(
                track.state, matches[di], self.decision_config
            )

        # Unmatched existing tracks: age them; keep blurring last known bbox.
        survivors: list[Track] = []
        for ti, track in enumerate(self._tracks):
            if ti in assigned_tracks:
                survivors.append(track)
                continue
            track.misses += 1
            # An unseen track loses its cleared status: fail closed.
            if track.state.cleared:
                track.state = TrackDecisionState()
            if track.misses <= self.tracker_config.max_misses:
                survivors.append(track)

        # Unmatched detections: new tracks, born blurred.
        for di, det in enumerate(detections):
            if di in assigned_dets:
                continue
            track = Track(track_id=self._next_id, bbox=det.bbox)
            self._next_id += 1
            track.state = update_track_decision(
                track.state, matches[di], self.decision_config
            )
            survivors.append(track)

        self._tracks = survivors
        return self._tracks
