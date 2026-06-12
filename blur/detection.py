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


class OpenCVHaarDetector:
    """Detection-only fallback using OpenCV's bundled Haar cascade.

    No extra installs, no model downloads — but NO embeddings, so every face
    is treated as unmatched and blurred (fail closed). Useful for
    blur-everyone mode and for environments where insightface isn't available.
    Haar is frontal-face only and misses profiles; do not rely on it for the
    real product path.
    """

    def __init__(self, min_size_frac: float = 0.05) -> None:
        import cv2

        self._cv2 = cv2
        path = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
        self._cascade = cv2.CascadeClassifier(path)
        if self._cascade.empty():
            raise RuntimeError(f"failed to load Haar cascade from {path}")
        self._min_size_frac = min_size_frac

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        cv2 = self._cv2
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        min_dim = int(min(h, w) * self._min_size_frac)
        rects = self._cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=4, minSize=(min_dim, min_dim)
        )
        return [
            DetectedFace(
                bbox=BBox(x1=int(x), y1=int(y), x2=int(x + bw), y2=int(y + bh)),
                embedding=None,  # no recognition -> always blurred
                detection_score=1.0,
            )
            for (x, y, bw, bh) in rects
        ]


def make_detector(kind: str = "insightface") -> FaceDetector:
    if kind == "insightface":
        return InsightFaceDetector()
    if kind == "opencv":
        return OpenCVHaarDetector()
    raise ValueError(f"unknown detector: {kind!r} (use 'insightface' or 'opencv')")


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
