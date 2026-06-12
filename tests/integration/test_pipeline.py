"""Full-pipeline integration tests on synthetic videos with a FakeDetector.

No ML. Exercises video I/O, tracking, decision, blurring end to end, and
computes the privacy metrics that matter:

  LEAK RATE  — ground-truth non-opted-in face regions left unblurred (must be 0)
  OVER-BLUR  — opted-in face regions blurred (tolerated, reported)
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from blur.blurring import is_region_blurred
from blur.decision import DecisionConfig
from blur.matching import Matcher
from blur.pipeline import BlurPipeline
from blur.storage import InMemoryUserStore
from blur.synthetic import ActorSpec, FakeDetector, generate_video, identity_embedding

CLEAR_STREAK = 3


def enrolled_store(*user_ids: str) -> InMemoryUserStore:
    store = InMemoryUserStore()
    for uid in user_ids:
        store.upsert_user(uid, opted_in=True)
        store.add_embedding(uid, identity_embedding(uid))
    return store


def read_frames(path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def run_pipeline(tmp_path, video, store, detector, name="out.mp4"):
    pipeline = BlurPipeline(
        detector=detector,
        matcher=Matcher(store),
        decision_config=DecisionConfig(clear_streak=CLEAR_STREAK),
    )
    out_path = tmp_path / name
    stats = pipeline.process_video(video.path, out_path)
    return out_path, stats


def privacy_report(video, in_frames, out_frames, opted_in: set[str]):
    """Per ground-truth face region: was it blurred in the output?"""
    leaks = 0  # non-opted-in face visible (privacy failure)
    over_blurs = 0  # opted-in face blurred (UX cost)
    stranger_regions = 0
    optin_regions = 0
    for idx, gt_faces in enumerate(video.ground_truth):
        for gt in gt_faces:
            blurred = is_region_blurred(in_frames[idx], out_frames[idx], gt.bbox)
            if gt.identity in opted_in:
                optin_regions += 1
                if blurred:
                    over_blurs += 1
            else:
                stranger_regions += 1
                if not blurred:
                    leaks += 1
    return leaks, over_blurs, stranger_regions, optin_regions


@pytest.fixture
def two_person_video(tmp_path):
    """alice (opted in) and a stranger crossing the frame."""
    return generate_video(
        tmp_path / "in.mp4",
        actors=[
            ActorSpec("alice", start_xy=(120, 150), velocity_xy=(2, 0)),
            ActorSpec("stranger", start_xy=(450, 320), velocity_xy=(-2, 0),
                      color=(90, 160, 120)),
        ],
        n_frames=60,
    )


def test_stranger_never_leaks(tmp_path, two_person_video):
    """THE privacy guarantee: zero detected-stranger leaks across all frames."""
    video = two_person_video
    store = enrolled_store("alice")
    out_path, _ = run_pipeline(tmp_path, video, store, FakeDetector(video))
    in_frames = read_frames(video.path)
    out_frames = read_frames(out_path)
    assert len(out_frames) == video.n_frames

    leaks, over_blurs, stranger_regions, optin_regions = privacy_report(
        video, in_frames, out_frames, opted_in={"alice"}
    )
    assert stranger_regions > 0
    assert leaks == 0, f"PRIVACY FAILURE: {leaks}/{stranger_regions} stranger regions leaked"


def test_opted_in_user_visible_after_warmup(tmp_path, two_person_video):
    """Alice should be cleared once her streak builds (first frames may blur)."""
    video = two_person_video
    store = enrolled_store("alice")
    out_path, _ = run_pipeline(tmp_path, video, store, FakeDetector(video))
    in_frames = read_frames(video.path)
    out_frames = read_frames(out_path)

    alice_blurred_after_warmup = 0
    alice_regions = 0
    for idx in range(CLEAR_STREAK, video.n_frames):
        for gt in video.ground_truth[idx]:
            if gt.identity == "alice":
                alice_regions += 1
                if is_region_blurred(in_frames[idx], out_frames[idx], gt.bbox):
                    alice_blurred_after_warmup += 1
    assert alice_regions > 0
    # Allow a small over-blur rate (fail-closed bias) but alice must be
    # mostly visible or the product is useless.
    assert alice_blurred_after_warmup / alice_regions < 0.2


def test_nobody_enrolled_blurs_everyone(tmp_path, two_person_video):
    video = two_person_video
    store = InMemoryUserStore()
    out_path, stats = run_pipeline(tmp_path, video, store, FakeDetector(video))
    in_frames = read_frames(video.path)
    out_frames = read_frames(out_path)
    leaks, _, regions, _ = privacy_report(video, in_frames, out_frames, opted_in=set())
    assert regions > 0
    assert leaks == 0
    assert stats.total_cleared == 0


def test_enrolled_but_opted_out_user_is_blurred(tmp_path, two_person_video):
    """Privacy-critical: enrollment without opt-in must still blur."""
    video = two_person_video
    store = enrolled_store("alice")
    store.upsert_user("alice", opted_in=False)
    out_path, stats = run_pipeline(tmp_path, video, store, FakeDetector(video))
    in_frames = read_frames(video.path)
    out_frames = read_frames(out_path)
    leaks, _, regions, _ = privacy_report(video, in_frames, out_frames, opted_in=set())
    assert leaks == 0
    assert stats.total_cleared == 0


def test_embedding_failure_reblurs_alice(tmp_path, two_person_video):
    """Frames where alice's embedding fails: she must be blurred again."""
    video = two_person_video
    store = enrolled_store("alice")
    fail_frames = {30: {"alice"}, 31: {"alice"}}
    detector = FakeDetector(video, no_embedding_frames=fail_frames)
    out_path, _ = run_pipeline(tmp_path, video, store, detector)
    in_frames = read_frames(video.path)
    out_frames = read_frames(out_path)
    for idx in (30, 31):
        for gt in video.ground_truth[idx]:
            if gt.identity == "alice":
                assert is_region_blurred(in_frames[idx], out_frames[idx], gt.bbox), (
                    f"frame {idx}: alice not re-blurred after embedding failure"
                )


def test_detector_miss_still_blurs_last_position(tmp_path):
    """Stationary stranger missed by the detector for a few frames: the track's
    last bbox must keep being blurred (fail closed against detector flicker)."""
    video = generate_video(
        tmp_path / "in.mp4",
        actors=[ActorSpec("stranger", start_xy=(300, 240), velocity_xy=(0, 0))],
        n_frames=30,
    )
    store = enrolled_store("alice")
    miss = {15: {"stranger"}, 16: {"stranger"}}
    detector = FakeDetector(video, miss_frames=miss)
    out_path, _ = run_pipeline(tmp_path, video, store, detector)
    in_frames = read_frames(video.path)
    out_frames = read_frames(out_path)
    for idx in (15, 16):
        gt = video.ground_truth[idx][0]
        assert is_region_blurred(in_frames[idx], out_frames[idx], gt.bbox), (
            f"frame {idx}: missed stranger leaked"
        )
