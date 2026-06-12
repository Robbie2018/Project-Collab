"""Match a face embedding against the enrolled, opted-in set.

Linear scan with cosine similarity — fine at MVP scale. The Matcher interface
leaves room for an ANN index later.
"""

from __future__ import annotations

import numpy as np

from .storage import UserStore
from .types import MatchResult


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class Matcher:
    """Snapshots opted-in embeddings from the store; call refresh() after enrollment."""

    def __init__(self, store: UserStore) -> None:
        self._store = store
        self._user_ids: list[str] = []
        self._matrix: np.ndarray | None = None  # (n, d) L2-normalized rows
        self.refresh()

    def refresh(self) -> None:
        ids: list[str] = []
        rows: list[np.ndarray] = []
        for user in self._store.opted_in_users():
            for emb in user.embeddings:
                v = np.asarray(emb, dtype=np.float32)
                norm = np.linalg.norm(v)
                if norm == 0:
                    continue
                ids.append(user.user_id)
                rows.append(v / norm)
        self._user_ids = ids
        self._matrix = np.stack(rows) if rows else None

    def best_match(self, embedding: np.ndarray) -> MatchResult:
        """Best cosine similarity against any opted-in embedding."""
        if self._matrix is None:
            return MatchResult(user_id=None, similarity=0.0)
        v = np.asarray(embedding, dtype=np.float32)
        norm = np.linalg.norm(v)
        if norm == 0:
            return MatchResult(user_id=None, similarity=0.0)
        sims = self._matrix @ (v / norm)
        idx = int(np.argmax(sims))
        return MatchResult(user_id=self._user_ids[idx], similarity=float(sims[idx]))
