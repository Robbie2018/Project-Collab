"""Synthetic test-fixture generator.

Builds videos with procedurally drawn "faces" whose positions and identities
are known by construction — ground truth for free, no real faces needed, fully
regenerable in CI. Also provides FakeDetector, which "detects" using the ground
truth plus identity-keyed synthetic embeddings, so the full pipeline (tracking,
decision, blurring, video I/O) can be integration-tested without any ML.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .types import BBox, DetectedFace

EMBED_DIM = 512


def identity_embedding(identity: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Deterministic unit vector for an identity (seeded by name)."""
    seed = abs(hash(identity)) % (2**32)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def observed_embedding(
    identity: str, noise: float = 0.3, rng: np.random.Generator | None = None
) -> np.ndarray:
    """A noisy observation of an identity's embedding (simulates per-frame
    variation). `noise` is the norm of the perturbation relative to the unit
    base vector: noise=0.3 keeps same-identity cosine similarity ~0.96; two
    different identities sit near 0 (random 512-d vectors are ~orthogonal)."""
    rng = rng or np.random.default_rng()
    base = identity_embedding(identity)
    g = rng.standard_normal(base.shape).astype(np.float32)
    v = base + noise * g / np.linalg.norm(g)
    return v / np.linalg.norm(v)


@dataclass
class ActorSpec:
    """One synthetic person moving linearly through the video."""

    identity: str
    start_xy: tuple[int, int]
    velocity_xy: tuple[float, float] = (0.0, 0.0)
    size: int = 90  # face box edge length, px
    color: tuple[int, int, int] = (80, 120, 200)  # BGR skin-ish tone


@dataclass
class GroundTruthFace:
    identity: str
    bbox: BBox


@dataclass
class SyntheticVideo:
    path: Path
    width: int
    height: int
    n_frames: int
    # ground_truth[frame_idx] -> faces present in that frame
    ground_truth: list[list[GroundTruthFace]] = field(default_factory=list)


def _draw_face(frame: np.ndarray, bbox: BBox, color: tuple[int, int, int]) -> None:
    """Draw a high-detail cartoon face: enough texture that blurring is
    measurable via Laplacian variance."""
    cx = (bbox.x1 + bbox.x2) // 2
    cy = (bbox.y1 + bbox.y2) // 2
    rx = bbox.width // 2
    ry = bbox.height // 2
    cv2.ellipse(frame, (cx, cy), (rx, ry), 0, 0, 360, color, -1)
    eye_r = max(2, rx // 6)
    cv2.circle(frame, (cx - rx // 3, cy - ry // 4), eye_r, (255, 255, 255), -1)
    cv2.circle(frame, (cx + rx // 3, cy - ry // 4), eye_r, (255, 255, 255), -1)
    cv2.circle(frame, (cx - rx // 3, cy - ry // 4), eye_r // 2, (20, 20, 20), -1)
    cv2.circle(frame, (cx + rx // 3, cy - ry // 4), eye_r // 2, (20, 20, 20), -1)
    cv2.ellipse(frame, (cx, cy + ry // 3), (rx // 2, ry // 5), 0, 0, 180, (20, 20, 20), 2)
    # High-frequency texture so the un-blurred face has strong Laplacian variance.
    rng = np.random.default_rng(0)
    pts = rng.integers(0, [bbox.width or 1, bbox.height or 1], size=(60, 2))
    for px, py in pts:
        x, y = bbox.x1 + int(px), bbox.y1 + int(py)
        if 0 <= y < frame.shape[0] and 0 <= x < frame.shape[1]:
            cv2.circle(frame, (x, y), 1, (0, 0, 0), -1)


def generate_video(
    out_path: str | Path,
    actors: list[ActorSpec],
    n_frames: int = 60,
    width: int = 640,
    height: int = 480,
    fps: float = 30.0,
) -> SyntheticVideo:
    out_path = Path(out_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise IOError(f"cannot open video writer: {out_path}")

    video = SyntheticVideo(path=out_path, width=width, height=height, n_frames=n_frames)
    try:
        for i in range(n_frames):
            frame = np.full((height, width, 3), 235, dtype=np.uint8)
            # Background texture so writer doesn't degenerate.
            cv2.line(frame, (0, height // 2), (width, height // 2), (210, 210, 210), 3)
            faces: list[GroundTruthFace] = []
            for actor in actors:
                x = int(actor.start_xy[0] + actor.velocity_xy[0] * i)
                y = int(actor.start_xy[1] + actor.velocity_xy[1] * i)
                half = actor.size // 2
                bbox = BBox(x1=x - half, y1=y - half, x2=x + half, y2=y + half)
                # Skip if fully outside the frame.
                if bbox.x2 <= 0 or bbox.y2 <= 0 or bbox.x1 >= width or bbox.y1 >= height:
                    continue
                clamped = BBox(
                    x1=max(0, bbox.x1), y1=max(0, bbox.y1),
                    x2=min(width, bbox.x2), y2=min(height, bbox.y2),
                )
                _draw_face(frame, clamped, actor.color)
                faces.append(GroundTruthFace(identity=actor.identity, bbox=clamped))
            video.ground_truth.append(faces)
            writer.write(frame)
    finally:
        writer.release()
    return video


class FakeDetector:
    """Implements the FaceDetector protocol from ground truth.

    Replays a SyntheticVideo's ground truth frame by frame, emitting noisy
    identity-keyed embeddings. Supports fault injection:
      - miss_frames: {frame_idx: {identity}} detections to drop (detector miss)
      - no_embedding_frames: {frame_idx: {identity}} faces detected but with
        embedding=None (embedding failure)
    """

    def __init__(
        self,
        video: SyntheticVideo,
        noise: float = 0.05,
        seed: int = 42,
        miss_frames: dict[int, set[str]] | None = None,
        no_embedding_frames: dict[int, set[str]] | None = None,
    ) -> None:
        self._video = video
        self._noise = noise
        self._rng = np.random.default_rng(seed)
        self._miss = miss_frames or {}
        self._no_emb = no_embedding_frames or {}
        self._frame_idx = 0

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        idx = self._frame_idx
        self._frame_idx += 1
        if idx >= len(self._video.ground_truth):
            return []
        out: list[DetectedFace] = []
        for gt in self._video.ground_truth[idx]:
            if gt.identity in self._miss.get(idx, set()):
                continue
            if gt.identity in self._no_emb.get(idx, set()):
                emb = None
            else:
                emb = observed_embedding(gt.identity, self._noise, self._rng)
            out.append(DetectedFace(bbox=gt.bbox, embedding=emb))
        return out
