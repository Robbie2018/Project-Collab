"""Face detection + embedding. The ONLY module that touches ML.

`FaceDetector` is a Protocol so tests inject fakes; `InsightFaceDetector` is the
real implementation (RetinaFace detection + ArcFace 512-d embeddings via the
buffalo_l model pack). insightface is imported lazily so the rest of the
package works without the ml extra installed.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .types import BBox, DetectedFace


class FaceDetector(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        """Find all faces in a BGR frame, with embeddings where possible."""
        ...


class InsightFaceDetector:
    def __init__(self, det_size: tuple[int, int] = (640, 640)) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as e:
            raise ImportError(
                "insightface is required for real detection. "
                "Install with: pip install 'blur[ml]'"
            ) from e
        self._app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=-1, det_size=det_size)

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        faces = self._app.get(frame_bgr)
        out: list[DetectedFace] = []
        h, w = frame_bgr.shape[:2]
        for f in faces:
            x1, y1, x2, y2 = (int(round(v)) for v in f.bbox)
            bbox = BBox(
                x1=max(0, x1), y1=max(0, y1), x2=min(w, x2), y2=min(h, y2)
            )
            emb = getattr(f, "normed_embedding", None)
            out.append(
                DetectedFace(
                    bbox=bbox,
                    embedding=np.asarray(emb, dtype=np.float32)
                    if emb is not None
                    else None,
                    detection_score=float(f.det_score),
                )
            )
        return out


def embed_image(detector: FaceDetector, image_bgr: np.ndarray) -> np.ndarray:
    """Enrollment helper: expect exactly one face in the image, return its embedding."""
    faces = detector.detect(image_bgr)
    faces = [f for f in faces if f.embedding is not None]
    if len(faces) == 0:
        raise ValueError("no face found in enrollment image")
    if len(faces) > 1:
        # Ambiguous enrollment is a safety risk (could enroll a bystander).
        raise ValueError(f"expected exactly 1 face, found {len(faces)}")
    assert faces[0].embedding is not None
    return faces[0].embedding
