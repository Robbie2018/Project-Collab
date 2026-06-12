import numpy as np

from blur.decision import DecisionConfig
from blur.tracking import FaceTracker, TrackerConfig
from blur.types import BBox, DetectedFace, MatchResult

CFG = DecisionConfig(match_threshold=0.45, clear_streak=3)


def det(x1, y1, x2, y2):
    return DetectedFace(bbox=BBox(x1, y1, x2, y2), embedding=np.ones(4, np.float32))


def match(user="alice", sim=0.9):
    return MatchResult(user_id=user, similarity=sim)


def make_tracker(max_misses=5):
    return FaceTracker(TrackerConfig(max_misses=max_misses), CFG)


def test_new_detection_creates_blurred_track():
    tracker = make_tracker()
    tracks = tracker.update([det(10, 10, 50, 50)], [match()])
    assert len(tracks) == 1
    assert tracks[0].state.should_blur is True


def test_same_face_keeps_track_id():
    tracker = make_tracker()
    t1 = tracker.update([det(10, 10, 50, 50)], [match()])
    t2 = tracker.update([det(12, 12, 52, 52)], [match()])
    assert t2[0].track_id == t1[0].track_id


def test_track_clears_after_streak():
    tracker = make_tracker()
    for i in range(CFG.clear_streak):
        tracks = tracker.update([det(10 + i, 10, 50 + i, 50)], [match()])
    assert tracks[0].state.should_blur is False


def test_distant_faces_get_separate_tracks():
    tracker = make_tracker()
    tracks = tracker.update(
        [det(0, 0, 40, 40), det(200, 200, 240, 240)], [match("alice"), match("bob")]
    )
    assert len(tracks) == 2
    assert tracks[0].track_id != tracks[1].track_id


def test_missed_track_persists_and_keeps_blurring():
    """Detector flicker: track survives max_misses frames, still blurred at
    its last bbox."""
    tracker = make_tracker(max_misses=3)
    tracker.update([det(10, 10, 50, 50)], [match()])
    tracks = tracker.update([], [])
    assert len(tracks) == 1
    assert tracks[0].state.should_blur is True
    assert tracks[0].bbox == BBox(10, 10, 50, 50)


def test_track_dies_after_max_misses():
    tracker = make_tracker(max_misses=2)
    tracker.update([det(10, 10, 50, 50)], [match()])
    tracker.update([], [])
    tracker.update([], [])
    tracks = tracker.update([], [])
    assert tracks == []


def test_cleared_track_reblurs_when_unseen():
    """Privacy-critical: a cleared track that vanishes must NOT come back
    cleared — the reappearing face could be someone else."""
    tracker = make_tracker(max_misses=5)
    for i in range(CFG.clear_streak):
        tracks = tracker.update([det(10, 10, 50, 50)], [match()])
    assert tracks[0].state.should_blur is False
    tracks = tracker.update([], [])  # face disappears
    assert tracks[0].state.should_blur is True  # re-blurred
    # Face reappears at same spot: must re-earn its streak.
    tracks = tracker.update([det(10, 10, 50, 50)], [match()])
    assert tracks[0].state.should_blur is True


def test_swap_resistance_two_adjacent_faces():
    """Two overlapping faces with different identities: neither identity's
    streak may be built from mixed matches."""
    tracker = make_tracker()
    a, b = det(10, 10, 60, 60), det(40, 10, 90, 60)
    for _ in range(10):
        tracks = tracker.update([a, b], [match("alice"), match("stranger", sim=0.1)])
    by_id = sorted(tracks, key=lambda t: t.bbox.x1)
    assert by_id[0].state.should_blur is False  # alice cleared
    assert by_id[1].state.should_blur is True  # stranger stays blurred


def test_mismatched_lengths_raise():
    tracker = make_tracker()
    try:
        tracker.update([det(0, 0, 10, 10)], [])
    except ValueError:
        return
    raise AssertionError("expected ValueError")
