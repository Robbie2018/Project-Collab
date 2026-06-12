"""Shared dataclasses used across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box in pixel coordinates (x1, y1) top-left inclusive."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def iou(self, other: "BBox") -> float:
        """Intersection-over-union with another box."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def expanded(self, margin_frac: float, frame_w: int, frame_h: int) -> "BBox":
        """Box grown by margin_frac on each side, clamped to frame bounds."""
        mx = int(self.width * margin_frac)
        my = int(self.height * margin_frac)
        return BBox(
            x1=max(0, self.x1 - mx),
            y1=max(0, self.y1 - my),
            x2=min(frame_w, self.x2 + mx),
            y2=min(frame_h, self.y2 + my),
        )


@dataclass
class DetectedFace:
    """One face found in one frame."""

    bbox: BBox
    embedding: np.ndarray | None  # L2-normalized, or None if embedding failed
    detection_score: float = 1.0


@dataclass
class MatchResult:
    """Best match of an embedding against the enrolled, opted-in set."""

    user_id: str | None  # None = no match above threshold
    similarity: float  # cosine similarity of best candidate (0.0 if no candidates)


@dataclass
class EnrolledUser:
    user_id: str
    opted_in: bool
    embeddings: list[np.ndarray] = field(default_factory=list)
