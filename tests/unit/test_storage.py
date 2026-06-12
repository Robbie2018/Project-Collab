import numpy as np
import pytest

from blur.storage import InMemoryUserStore, SQLiteUserStore, UserStore


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path) -> UserStore:
    if request.param == "memory":
        return InMemoryUserStore()
    return SQLiteUserStore(tmp_path / "test.db")


def _vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


class TestUserStore:
    def test_upsert_and_get(self, store):
        store.upsert_user("alice", opted_in=True)
        user = store.get_user("alice")
        assert user is not None
        assert user.user_id == "alice"
        assert user.opted_in is True
        assert user.embeddings == []

    def test_get_unknown_returns_none(self, store):
        assert store.get_user("nobody") is None

    def test_upsert_updates_opt_in_flag(self, store):
        store.upsert_user("alice", opted_in=True)
        store.upsert_user("alice", opted_in=False)
        assert store.get_user("alice").opted_in is False

    def test_add_embedding(self, store):
        store.upsert_user("alice", opted_in=True)
        emb = _vec(1)
        store.add_embedding("alice", emb)
        user = store.get_user("alice")
        assert len(user.embeddings) == 1
        np.testing.assert_allclose(user.embeddings[0], emb, rtol=1e-6)

    def test_add_embedding_unknown_user_raises(self, store):
        with pytest.raises(KeyError):
            store.add_embedding("nobody", _vec(1))

    def test_opted_in_users_excludes_opted_out(self, store):
        store.upsert_user("alice", opted_in=True)
        store.add_embedding("alice", _vec(1))
        store.upsert_user("bob", opted_in=False)
        store.add_embedding("bob", _vec(2))
        ids = [u.user_id for u in store.opted_in_users()]
        assert ids == ["alice"]

    def test_opted_in_users_excludes_users_without_embeddings(self, store):
        store.upsert_user("alice", opted_in=True)  # no embeddings
        assert store.opted_in_users() == []

    def test_opt_out_after_enrollment(self, store):
        """Privacy-critical: opting out must remove a user from matching."""
        store.upsert_user("alice", opted_in=True)
        store.add_embedding("alice", _vec(1))
        assert len(store.opted_in_users()) == 1
        store.upsert_user("alice", opted_in=False)
        assert store.opted_in_users() == []

    def test_delete_user_removes_embeddings(self, store):
        store.upsert_user("alice", opted_in=True)
        store.add_embedding("alice", _vec(1))
        store.delete_user("alice")
        assert store.get_user("alice") is None
        assert store.opted_in_users() == []

    def test_delete_unknown_user_is_noop(self, store):
        store.delete_user("nobody")  # must not raise


def test_sqlite_persists_across_connections(tmp_path):
    db = tmp_path / "persist.db"
    store1 = SQLiteUserStore(db)
    store1.upsert_user("alice", opted_in=True)
    store1.add_embedding("alice", _vec(1))
    store1.close()

    store2 = SQLiteUserStore(db)
    user = store2.get_user("alice")
    assert user is not None and user.opted_in and len(user.embeddings) == 1
