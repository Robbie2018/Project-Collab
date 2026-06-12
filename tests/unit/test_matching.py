import numpy as np

from blur.matching import Matcher, cosine_similarity
from blur.storage import InMemoryUserStore
from blur.synthetic import identity_embedding, observed_embedding


def test_cosine_similarity_basics():
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0], dtype=np.float32)
    assert cosine_similarity(a, a) == 1.0
    assert cosine_similarity(a, b) == 0.0
    assert cosine_similarity(a, np.zeros(2, dtype=np.float32)) == 0.0


def _enrolled_store() -> InMemoryUserStore:
    store = InMemoryUserStore()
    store.upsert_user("alice", opted_in=True)
    store.add_embedding("alice", identity_embedding("alice"))
    store.upsert_user("bob", opted_in=True)
    store.add_embedding("bob", identity_embedding("bob"))
    store.upsert_user("carol", opted_in=False)  # enrolled but opted out
    store.add_embedding("carol", identity_embedding("carol"))
    return store


def test_matches_correct_user():
    matcher = Matcher(_enrolled_store())
    rng = np.random.default_rng(0)
    result = matcher.best_match(observed_embedding("alice", 0.3, rng))
    assert result.user_id == "alice"
    assert result.similarity > 0.8


def test_stranger_has_low_similarity():
    matcher = Matcher(_enrolled_store())
    rng = np.random.default_rng(0)
    result = matcher.best_match(observed_embedding("stranger", 0.3, rng))
    # Random 512-d unit vectors are near-orthogonal.
    assert result.similarity < 0.3


def test_opted_out_user_never_matchable():
    """Privacy-critical: carol opted out; even her exact embedding must not
    return her id (she is not in the opted-in set)."""
    matcher = Matcher(_enrolled_store())
    result = matcher.best_match(identity_embedding("carol"))
    assert result.user_id != "carol"
    assert result.similarity < 0.3


def test_empty_store_returns_no_match():
    matcher = Matcher(InMemoryUserStore())
    result = matcher.best_match(identity_embedding("anyone"))
    assert result.user_id is None
    assert result.similarity == 0.0


def test_zero_embedding_returns_no_match():
    matcher = Matcher(_enrolled_store())
    result = matcher.best_match(np.zeros(512, dtype=np.float32))
    assert result.user_id is None


def test_refresh_picks_up_opt_out():
    store = _enrolled_store()
    matcher = Matcher(store)
    assert matcher.best_match(identity_embedding("alice")).user_id == "alice"
    store.upsert_user("alice", opted_in=False)
    matcher.refresh()
    result = matcher.best_match(identity_embedding("alice"))
    assert result.user_id != "alice"
