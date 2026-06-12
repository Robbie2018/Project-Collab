"""Pick the match threshold empirically from a labeled face dataset (LFW).

Usage:
    python scripts/eval_threshold.py /path/to/lfw [--pairs 500]

Expects the LFW directory layout: lfw/<Person_Name>/<Person_Name>_0001.jpg
Download: https://vis-www.cs.umass.edu/lfw/lfw.tgz  (or via sklearn/kaggle)

For each person with >=2 images, computes same-person (genuine) similarities;
across persons, computes different-person (impostor) similarities. Then prints,
for a sweep of thresholds:

  FAR  (false accept rate)  — impostor pairs above threshold.
        In blur terms: a STRANGER clearing the blur. Privacy-critical; want ~0.
  TAR  (true accept rate)   — genuine pairs above threshold.
        In blur terms: an opted-in user staying visible. UX; higher is better.

Pick the lowest threshold whose FAR is 0 on your sample, with margin.
"""

from __future__ import annotations

import argparse
import itertools
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from blur.detection import InsightFaceDetector
from blur.matching import cosine_similarity


def collect_embeddings(
    lfw_dir: Path, detector: InsightFaceDetector, max_people: int, per_person: int
) -> dict[str, list[np.ndarray]]:
    people = {}
    dirs = sorted(d for d in lfw_dir.iterdir() if d.is_dir())
    random.Random(0).shuffle(dirs)
    for person_dir in dirs:
        images = sorted(person_dir.glob("*.jpg"))[:per_person]
        if len(images) < 2:
            continue
        embs = []
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            faces = [f for f in detector.detect(img) if f.embedding is not None]
            if len(faces) != 1:
                continue  # ambiguous images skew the eval
            embs.append(faces[0].embedding)
        if len(embs) >= 2:
            people[person_dir.name] = embs
            print(f"  {person_dir.name}: {len(embs)} embeddings ({len(people)}/{max_people})")
        if len(people) >= max_people:
            break
    return people


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("lfw_dir", type=Path)
    ap.add_argument("--max-people", type=int, default=100)
    ap.add_argument("--per-person", type=int, default=4)
    ap.add_argument("--impostor-pairs", type=int, default=2000)
    args = ap.parse_args()

    print("loading detector...")
    detector = InsightFaceDetector()
    print("embedding faces...")
    people = collect_embeddings(args.lfw_dir, detector, args.max_people, args.per_person)
    if len(people) < 10:
        print("not enough usable identities", file=sys.stderr)
        return 1

    genuine = [
        cosine_similarity(a, b)
        for embs in people.values()
        for a, b in itertools.combinations(embs, 2)
    ]
    rng = random.Random(1)
    names = list(people)
    impostor = []
    for _ in range(args.impostor_pairs):
        p1, p2 = rng.sample(names, 2)
        impostor.append(
            cosine_similarity(rng.choice(people[p1]), rng.choice(people[p2]))
        )

    genuine_arr, impostor_arr = np.array(genuine), np.array(impostor)
    print(f"\n{len(genuine)} genuine pairs   mean={genuine_arr.mean():.3f}  min={genuine_arr.min():.3f}")
    print(f"{len(impostor)} impostor pairs  mean={impostor_arr.mean():.3f}  max={impostor_arr.max():.3f}")
    print(f"\n{'threshold':>9}  {'FAR (stranger clears blur)':>27}  {'TAR (opted-in visible)':>23}")
    for t in np.arange(0.20, 0.71, 0.05):
        far = float((impostor_arr >= t).mean())
        tar = float((genuine_arr >= t).mean())
        marker = "  <-- candidate" if far == 0.0 else ""
        print(f"{t:9.2f}  {far:27.4f}  {tar:23.4f}{marker}")
    print("\nPick the lowest threshold with FAR=0, plus safety margin.")
    print("Set it via: blur process --threshold <value>, or DecisionConfig.match_threshold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
