"""Exhaustive tests of the fail-closed decision state machine."""

from blur.decision import DecisionConfig, TrackDecisionState, update_track_decision
from blur.types import MatchResult

CFG = DecisionConfig(match_threshold=0.45, clear_streak=3)


def confident(user="alice", sim=0.9):
    return MatchResult(user_id=user, similarity=sim)


def test_new_track_starts_blurred():
    assert TrackDecisionState().should_blur is True


def test_single_confident_match_does_not_clear():
    s = update_track_decision(TrackDecisionState(), confident(), CFG)
    assert s.should_blur is True
    assert s.streak_len == 1


def test_streak_clears_after_k_matches():
    s = TrackDecisionState()
    for i in range(CFG.clear_streak):
        s = update_track_decision(s, confident(), CFG)
    assert s.should_blur is False


def test_streak_stays_cleared_with_continued_matches():
    s = TrackDecisionState()
    for _ in range(CFG.clear_streak + 5):
        s = update_track_decision(s, confident(), CFG)
    assert s.should_blur is False


def test_below_threshold_match_resets_streak():
    s = TrackDecisionState()
    s = update_track_decision(s, confident(sim=0.9), CFG)
    s = update_track_decision(s, confident(sim=0.9), CFG)
    s = update_track_decision(s, confident(sim=0.44), CFG)  # just below threshold
    assert s.streak_len == 0
    assert s.should_blur is True


def test_exactly_at_threshold_counts_as_match():
    s = update_track_decision(TrackDecisionState(), confident(sim=0.45), CFG)
    assert s.streak_len == 1


def test_no_match_result_resets_streak():
    """Embedding failure (match=None) must re-blur — fail closed."""
    s = TrackDecisionState()
    for _ in range(CFG.clear_streak):
        s = update_track_decision(s, confident(), CFG)
    assert s.should_blur is False
    s = update_track_decision(s, None, CFG)
    assert s.should_blur is True
    assert s.streak_len == 0


def test_no_user_match_resets_streak():
    s = TrackDecisionState()
    for _ in range(CFG.clear_streak):
        s = update_track_decision(s, confident(), CFG)
    s = update_track_decision(s, MatchResult(user_id=None, similarity=0.2), CFG)
    assert s.should_blur is True


def test_identity_flip_restarts_streak_and_reblurs():
    """Cleared as alice, then matches bob: must re-blur immediately."""
    s = TrackDecisionState()
    for _ in range(CFG.clear_streak):
        s = update_track_decision(s, confident("alice"), CFG)
    assert s.should_blur is False
    s = update_track_decision(s, confident("bob"), CFG)
    assert s.should_blur is True
    assert s.streak_user == "bob"
    assert s.streak_len == 1


def test_alternating_identities_never_clear():
    s = TrackDecisionState()
    for i in range(20):
        s = update_track_decision(s, confident("alice" if i % 2 else "bob"), CFG)
        assert s.should_blur is True


def test_recovery_after_reset():
    """After a reset, a fresh full streak clears again."""
    s = TrackDecisionState()
    for _ in range(CFG.clear_streak):
        s = update_track_decision(s, confident(), CFG)
    s = update_track_decision(s, None, CFG)  # reset
    for _ in range(CFG.clear_streak):
        s = update_track_decision(s, confident(), CFG)
    assert s.should_blur is False


def test_clear_streak_one_clears_immediately():
    cfg = DecisionConfig(match_threshold=0.45, clear_streak=1)
    s = update_track_decision(TrackDecisionState(), confident(), cfg)
    assert s.should_blur is False


def test_input_state_not_mutated():
    s0 = TrackDecisionState()
    update_track_decision(s0, confident(), CFG)
    assert s0.streak_len == 0 and s0.cleared is False
