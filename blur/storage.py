"""User store: enrolled users keyed by id, each with embeddings and an opt-in flag.

Abstracted so SQLite can be swapped for DynamoDB (or an on-device store) later.
"""

from __future__ import annotations

import io
import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .types import EnrolledUser


class UserStore(ABC):
    """Storage interface for enrolled users."""

    @abstractmethod
    def upsert_user(self, user_id: str, opted_in: bool) -> None: ...

    @abstractmethod
    def add_embedding(self, user_id: str, embedding: np.ndarray) -> None:
        """Add an embedding for an existing user. Raises KeyError if unknown."""

    @abstractmethod
    def get_user(self, user_id: str) -> EnrolledUser | None: ...

    @abstractmethod
    def opted_in_users(self) -> list[EnrolledUser]:
        """All users with opted_in=True and at least one embedding."""

    @abstractmethod
    def delete_user(self, user_id: str) -> None: ...


class InMemoryUserStore(UserStore):
    def __init__(self) -> None:
        self._users: dict[str, EnrolledUser] = {}

    def upsert_user(self, user_id: str, opted_in: bool) -> None:
        existing = self._users.get(user_id)
        if existing:
            existing.opted_in = opted_in
        else:
            self._users[user_id] = EnrolledUser(user_id=user_id, opted_in=opted_in)

    def add_embedding(self, user_id: str, embedding: np.ndarray) -> None:
        if user_id not in self._users:
            raise KeyError(user_id)
        self._users[user_id].embeddings.append(np.asarray(embedding, dtype=np.float32))

    def get_user(self, user_id: str) -> EnrolledUser | None:
        return self._users.get(user_id)

    def opted_in_users(self) -> list[EnrolledUser]:
        return [u for u in self._users.values() if u.opted_in and u.embeddings]

    def delete_user(self, user_id: str) -> None:
        self._users.pop(user_id, None)


def _embedding_to_blob(emb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(emb, dtype=np.float32), allow_pickle=False)
    return buf.getvalue()


def _blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.load(io.BytesIO(blob), allow_pickle=False)


class SQLiteUserStore(UserStore):
    def __init__(self, db_path: str | Path) -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                opted_in INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                vector BLOB NOT NULL
            );
            """
        )
        self._conn.commit()

    def upsert_user(self, user_id: str, opted_in: bool) -> None:
        self._conn.execute(
            "INSERT INTO users (user_id, opted_in) VALUES (?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET opted_in = excluded.opted_in",
            (user_id, int(opted_in)),
        )
        self._conn.commit()

    def add_embedding(self, user_id: str, embedding: np.ndarray) -> None:
        row = self._conn.execute(
            "SELECT 1 FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        if row is None:
            raise KeyError(user_id)
        self._conn.execute(
            "INSERT INTO embeddings (user_id, vector) VALUES (?, ?)",
            (user_id, _embedding_to_blob(embedding)),
        )
        self._conn.commit()

    def get_user(self, user_id: str) -> EnrolledUser | None:
        row = self._conn.execute(
            "SELECT user_id, opted_in FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        if row is None:
            return None
        embs = [
            _blob_to_embedding(r[0])
            for r in self._conn.execute(
                "SELECT vector FROM embeddings WHERE user_id = ?", (user_id,)
            )
        ]
        return EnrolledUser(user_id=row[0], opted_in=bool(row[1]), embeddings=embs)

    def opted_in_users(self) -> list[EnrolledUser]:
        users = []
        for row in self._conn.execute(
            "SELECT user_id FROM users WHERE opted_in = 1"
        ).fetchall():
            user = self.get_user(row[0])
            if user and user.embeddings:
                users.append(user)
        return users

    def delete_user(self, user_id: str) -> None:
        self._conn.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
