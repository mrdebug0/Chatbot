"""In-memory TTL-bounded conversation memory for multi-turn follow-ups."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class Turn:
    """Single conversational turn."""

    role: str  # "user" or "assistant"
    content: str
    resolved_intent: str | None = None
    sql_used: str | None = None


@dataclass
class _SessionBucket:
    turns: list[Turn] = field(default_factory=list)
    updated_at: float = field(default_factory=time.monotonic)


class ConversationMemory:
    """Stores recent turns keyed by (session_id, db_fingerprint)."""

    def __init__(self, ttl_seconds: int = 3600, max_turns: int = 10) -> None:
        self._ttl = ttl_seconds
        self._max_turns = max_turns
        self._sessions: dict[tuple[str, str], _SessionBucket] = {}
        self._lock = asyncio.Lock()

    def _prune_expired(self, now: float) -> None:
        expired = [
            key
            for key, bucket in self._sessions.items()
            if (now - bucket.updated_at) > self._ttl
        ]
        for key in expired:
            del self._sessions[key]

    async def get_history(self, session_id: str | None, db_fp: str) -> list[Turn]:
        """Return recent turns for this session and database."""
        if not session_id:
            return []
        now = time.monotonic()
        async with self._lock:
            self._prune_expired(now)
            bucket = self._sessions.get((session_id, db_fp))
            if bucket is None:
                return []
            bucket.updated_at = now
            return list(bucket.turns)

    async def append_exchange(
        self,
        session_id: str | None,
        db_fp: str,
        user_message: str,
        assistant_message: str,
        *,
        resolved_intent: str | None = None,
        sql_used: str | None = None,
    ) -> None:
        """Append a user/assistant exchange to session history."""
        if not session_id:
            return
        now = time.monotonic()
        async with self._lock:
            self._prune_expired(now)
            key = (session_id, db_fp)
            bucket = self._sessions.get(key)
            if bucket is None:
                bucket = _SessionBucket()
                self._sessions[key] = bucket
            bucket.turns.append(
                Turn(role="user", content=user_message, resolved_intent=resolved_intent)
            )
            bucket.turns.append(
                Turn(role="assistant", content=assistant_message, sql_used=sql_used)
            )
            max_items = self._max_turns * 2
            if len(bucket.turns) > max_items:
                bucket.turns = bucket.turns[-max_items:]
            bucket.updated_at = now

    async def clear_session(self, session_id: str, db_fp: str | None = None) -> None:
        """Clear a session (optionally scoped to one DB fingerprint)."""
        async with self._lock:
            if db_fp is not None:
                self._sessions.pop((session_id, db_fp), None)
            else:
                for key in [k for k in self._sessions if k[0] == session_id]:
                    del self._sessions[key]
