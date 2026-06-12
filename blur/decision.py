"""Blur decision logic. Pure, ML-free, exhaustively unit-testable.

Policy: FAIL CLOSED. Every face is blurred unless its track has accumulated
`clear_streak` consecutive confident matches to the SAME opted-in user. A single
non-match or low-confidence frame resets the streak and re-blurs the track.

False positives (blurring an opted-in user) are acceptable.
False negatives (a non-opted-in face leaking through) are not.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import MatchResult


@dataclass
class DecisionConfig:
    # Cosine similarity required to count a frame as a confident match.
    # 0.45 is a conservative starting point for ArcFace embeddings; tune with
    # scripts/eval_threshold.py so the false-accept rate is ~0.
    match_threshold: float = 0.45
    # Consecutive confident matches (same user) required before unblurring.
    clear_streak: int = 3


@dataclass
class TrackDecisionState:
    """Per-track state. Starts blurred (fail closed)."""

    streak_user: str | None = None
    streak_len: int = 0
    cleared: bool = False

    @property
    def should_blur(self) -> bool:
        return not self.cleared


def update_track_decision(
    state: TrackDecisionState,
    match: MatchResult | None,
    config: DecisionConfig,
) -> TrackDecisionState:
    """Advance a track's decision state by one frame's match result.

    match=None means no usable embedding this frame (e.g. embedding failed):
    treated as a non-match — streak resets and the track re-blurs.
    Returns a new state (input is not mutated).
    """
    confident = (
        match is not None
        and match.user_id is not None
        and match.similarity >= config.match_threshold
    )

    if not confident:
        return TrackDecisionState(streak_user=None, streak_len=0, cleared=False)

    assert match is not None  # for type-checkers
    if match.user_id == state.streak_user:
        streak_len = state.streak_len + 1
    else:
        # Different user matched — restart the streak; clearing requires
        # consistency, and an identity flip also re-blurs immediately.
        streak_len = 1

    return TrackDecisionState(
        streak_user=match.user_id,
        streak_len=streak_len,
        cleared=streak_len >= config.clear_streak,
    )
