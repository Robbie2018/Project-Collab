"""Generate a synthetic demo video (no real faces) for trying the pipeline.

Usage:
    python scripts/make_demo_video.py demo_in.mp4
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from blur.synthetic import ActorSpec, generate_video


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "demo_in.mp4"
    video = generate_video(
        out,
        actors=[
            ActorSpec("alice", start_xy=(120, 150), velocity_xy=(2.5, 0.5)),
            ActorSpec("bob", start_xy=(500, 130), velocity_xy=(-2, 1),
                      color=(120, 90, 200)),
            ActorSpec("stranger", start_xy=(320, 360), velocity_xy=(0.5, -1.5),
                      color=(90, 160, 120)),
        ],
        n_frames=120,
    )
    print(f"wrote {video.path} ({video.n_frames} frames, {video.width}x{video.height})")
    print("note: synthetic cartoon faces won't trigger the real InsightFace "
          "detector — this fixture is for the FakeDetector integration path. "
          "For a real demo, record a short clip of yourself.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
