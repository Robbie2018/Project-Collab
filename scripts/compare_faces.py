"""Print the cosine similarity between the faces in two images, vs the threshold.

Usage:
    uv run python scripts/compare_faces.py testdata/mikey1.jpg testdata/dad1.jpg

Interpreting (default threshold 0.45):
    similarity >= threshold  -> the system would treat these as the SAME person
                                (a false accept if they're different people!)
    similarity <  threshold  -> correctly distinguished
Same person across two photos typically lands 0.6-0.8; unrelated strangers
near 0.0-0.2; lookalike relatives are the interesting middle ground.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from blur.decision import DecisionConfig
from blur.detection import InsightFaceDetector, embed_image
from blur.matching import cosine_similarity


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    print("loading face models...")
    detector = InsightFaceDetector()
    embs = []
    for path in sys.argv[1:3]:
        img = cv2.imread(path)
        if img is None:
            print(f"cannot read {path}", file=sys.stderr)
            return 1
        try:
            embs.append(embed_image(detector, img))
        except ValueError as e:
            print(f"{path}: {e}", file=sys.stderr)
            return 1
    sim = cosine_similarity(embs[0], embs[1])
    threshold = DecisionConfig().match_threshold
    print(f"\ncosine similarity: {sim:.4f}   (match threshold: {threshold})")
    if sim >= threshold:
        print("=> WOULD MATCH — if these are different people, that's a false")
        print("   accept: raise the threshold (blur process --threshold) until not.")
    else:
        margin = threshold - sim
        print(f"=> correctly distinguished, with {margin:.3f} margin below threshold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
