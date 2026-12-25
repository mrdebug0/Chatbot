"""PostgreSQL connection management and safe read-only query execution."""

from __future__ import annotations

import asyncio
import datetime
import decimal
import hashlib
import logging
import threading
import uuid
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

logger = logging.getLogger(__name__)


class DatabaseExecutionError(Exception):
    """Raised when connecting to PostgreSQL or executing a query fails."""


@dataclass
class QueryResult:
    """Normalized result returned from executing a read-only SQL query."""

    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool


def normalize_dsn(dsn: str) -> str:
    """Normalize PostgreSQL connection strings for psycopg."""
    cleaned = dsn.strip()
    if cleaned.startswith("postgres://"):
        cleaned = "postgresql://" + cleaned[len("postgres://") :]
    return cleaned


def dsn_fingerprint(dsn: str) -> str:
    """Return a non-reversible fingerprint for caching/logging without leaking credentials."""
    return hashlib.sha256(normalize_dsn(dsn).encode("utf-8")).hexdigest()[:16]


def serialize_value(val: Any) -> Any:
    """Convert PostgreSQL Python values into JSON-safe primitives."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, decimal.Decimal):
        if val == val.to_integral_value():
            return int(val)
        return float(val)
    if isinstance(val, (datetime.datetime, datetime.date, datetime.time)):
        return val.isoformat()
    if isinstance(val, datetime.timedelta):
        return str(val)
    if isinstance(val, uuid.UUID):
        return str(val)
    if isinstance(val, (bytes, bytearray, memoryview)):
        raw = bytes(val)
        return f"<bytes:{len(raw)}>"
    if isinstance(val, list):
        return [serialize_value(item) for item in val]
    if isinstance(val, dict):
        return {str(k): serialize_value(v) for k, v in val.items()}
    return str(val)


class DatabaseManager:
    """Manages per-DSN thread-safe PostgreSQL pools and executes read-only queries."""

    def __init__(self, connect_timeout: int = 8) -> None:
        self._connect_timeout = connect_timeout
        self._pools: dict[str, ConnectionPool] = {}
        self._lock = threading.Lock()

    def _get_pool_sync(self, dsn: str) -> ConnectionPool:
        normalized = normalize_dsn(dsn)
        key = dsn_fingerprint(normalized)
        with self._lock:
            pool = self._pools.get(key)
            if pool is None or pool.closed:
                pool = ConnectionPool(
                    conninfo=normalized,
                    min_size=1,
                    max_size=8,
                    open=False,
                    kwargs={
                        "connect_timeout": self._connect_timeout,
                        "row_factory": dict_row,
                    },
                )
                pool.open(wait=True, timeout=float(self._connect_timeout))
                self._pools[key] = pool
            return pool

    def _execute_readonly_sync(
        self,
        dsn: str,
        sql: str,
        *,
        timeout_ms: int,
        max_rows: int,
    ) -> QueryResult:
        try:
            pool = self._get_pool_sync(dsn)
        except Exception as exc:
            raise DatabaseExecutionError(f"Connection failed: {exc}") from exc

        try:
            with pool.connection() as conn:
                with conn.transaction():
                    conn.execute("SET LOCAL TRANSACTION READ ONLY")
                    conn.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
                    with conn.cursor() as cur:
                        cur.execute(sql)
                        if cur.description is None:
                            return QueryResult(columns=[], rows=[], row_count=0, truncated=False)
                        columns = [desc.name for desc in cur.description]
                        fetched = cur.fetchmany(max_rows + 1)
                        truncated = len(fetched) > max_rows
                        sliced = fetched[:max_rows]
                        rows = [
                            {col: serialize_value(row[col]) for col in columns}
                            for row in sliced
                        ]
                        return QueryResult(
                            columns=columns,
                            rows=rows,
                            row_count=len(rows),
                            truncated=truncated,
                        )
        except psycopg.Error as exc:
            raise DatabaseExecutionError(str(exc).strip()) from exc
        except Exception as exc:
            raise DatabaseExecutionError(f"Query execution error: {exc}") from exc

    async def execute_readonly(
        self,
        dsn: str,
        sql: str,
        *,
        timeout_ms: int = 5000,
        max_rows: int = 200,
    ) -> QueryResult:
        """Execute a validated SQL query inside a READ ONLY transaction with timeout."""
        return await asyncio.to_thread(
            self._execute_readonly_sync,
            dsn,
            sql,
            timeout_ms=timeout_ms,
            max_rows=max_rows,
        )

    def _close_all_sync(self) -> None:
        with self._lock:
            pools = list(self._pools.values())
            self._pools.clear()
        for pool in pools:
            try:
                pool.close()
            except Exception as exc:
                logger.warning("Error closing DB pool: %s", exc)

    async def close_all(self) -> None:
        """Close all cached connection pools."""
        await asyncio.to_thread(self._close_all_sync)


_db_manager: DatabaseManager | None = None


def get_db_manager() -> DatabaseManager:
    """Return the singleton DatabaseManager."""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager
