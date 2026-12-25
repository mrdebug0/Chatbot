"""Automatic PostgreSQL schema, relationship, and sample-value introspector."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from app.db import DatabaseManager, dsn_fingerprint

logger = logging.getLogger(__name__)

_SENSITIVE_COL_RE = re.compile(
    r"(password|passwd|secret|token|api_key|apikey|salt|hash|ssn|cvv|card_number|pin|"
    r"phone|mobile|email|address|dob|birth|aadhaar|pan_no|full_name|customer_name|first_name|last_name)",
    re.IGNORECASE,
)

_PII_TABLE_RE = re.compile(
    r"(customer|user|account|member|patient|employee|staff|lead|contact)",
    re.IGNORECASE,
)

_TEXT_TYPES = {
    "text",
    "character varying",
    "character",
    "varchar",
    "char",
    "citext",
    "user-defined",
    "boolean",
}


def _quote_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _truncate_sample(val: Any, limit: int = 80) -> str:
    s = str(val)
    if len(s) > limit:
        return s[: limit - 3] + "..."
    return s


@dataclass
class ColumnInfo:
    """Metadata and optional representative values for a database column."""

    name: str
    data_type: str
    udt_name: str
    is_nullable: bool
    is_primary_key: bool = False
    foreign_key_target: str | None = None
    distinct_values: list[str] = field(default_factory=list)


@dataclass
class TableInfo:
    """Metadata and sample rows for a database table or view."""

    schema_name: str
    table_name: str
    table_type: str
    approx_rows: int
    columns: list[ColumnInfo] = field(default_factory=list)
    sample_rows: list[dict[str, Any]] = field(default_factory=list)
    is_small_reference: bool = False

    @property
    def qualified_name(self) -> str:
        return self.table_name if self.schema_name == "public" else f"{self.schema_name}.{self.table_name}"


@dataclass
class ForeignKeyInfo:
    """Directed foreign-key relationship between two tables."""

    source_table: str
    source_column: str
    target_table: str
    target_column: str


@dataclass
class DatabaseSchema:
    """Complete introspected schema snapshot for a database."""

    fingerprint: str
    tables: list[TableInfo]
    foreign_keys: list[ForeignKeyInfo]
    introspected_at: float

    def infer_relationships(self) -> list[str]:
        """Infer likely join keys when explicit foreign keys are missing (e.g. imported sheets)."""
        explicit = {
            (fk.source_table, fk.source_column) for fk in self.foreign_keys
        }
        table_names = {t.table_name.lower(): t for t in self.tables}
        pk_cols_by_table = {
            t.table_name.lower(): {c.name.lower() for c in t.columns if c.is_primary_key}
            for t in self.tables
        }
        all_cols_by_table = {
            t.table_name.lower(): {c.name.lower(): c.name for c in t.columns}
            for t in self.tables
        }

        inferred: list[str] = []
        seen: set[tuple[str, str, str, str]] = set()
        for table in self.tables:
            for col in table.columns:
                if (table.qualified_name, col.name) in explicit:
                    continue
                cname = col.name.lower()
                if not cname.endswith("_id") or cname == "id":
                    continue
                stem = cname[:-3]
                candidates = [stem, f"{stem}s", f"{stem}es"]
                if stem.endswith("y"):
                    candidates.append(f"{stem[:-1]}ies")
                for cand in candidates:
                    target = table_names.get(cand)
                    if target and target.qualified_name != table.qualified_name:
                        target_cols = all_cols_by_table[cand]
                        target_col = target_cols.get("id") or target_cols.get(cname)
                        if not target_col and pk_cols_by_table[cand]:
                            first_pk = next(iter(pk_cols_by_table[cand]))
                            target_col = target_cols.get(first_pk)
                        if target_col:
                            edge = (table.qualified_name, col.name, target.qualified_name, target_col)
                            if edge not in seen:
                                seen.add(edge)
                                inferred.append(
                                    f"{table.qualified_name}.{col.name} ~= {target.qualified_name}.{target_col}"
                                )
                            break
        return inferred[:30]

    def to_prompt_text(self, max_tables: int = 40) -> str:
        """Render a concise, LLM-friendly schema summary with types, FKs, and sample values."""
        lines: list[str] = []
        if not self.tables:
            return "No user tables found in this database."

        schemas_present = sorted({t.schema_name for t in self.tables})
        lines.append(f"Schemas: {', '.join(schemas_present)}")
        lines.append(f"Total tables/views: {len(self.tables)}")

        if self.foreign_keys:
            lines.append("\nRelationships (Foreign Keys):")
            for fk in self.foreign_keys:
                lines.append(
                    f"- {fk.source_table}.{fk.source_column} -> {fk.target_table}.{fk.target_column}"
                )
        inferred = self.infer_relationships()
        if inferred:
            lines.append("\nLikely Join Keys (inferred from column names):")
            for rel in inferred:
                lines.append(f"- {rel}")

        lines.append("\nTables:")
        for table in self.tables[:max_tables]:
            kind = "VIEW" if "VIEW" in table.table_type.upper() else "TABLE"
            if table.approx_rows > 0:
                row_label = f"~{table.approx_rows} rows"
            elif table.sample_rows:
                row_label = "populated"
            else:
                row_label = "empty or stats unavailable"
            lines.append(f"\n[{kind}] {table.qualified_name} ({row_label})")
            for col in table.columns:
                flags: list[str] = []
                if col.is_primary_key:
                    flags.append("PK")
                if col.foreign_key_target:
                    flags.append(f"FK->{col.foreign_key_target}")
                if not col.is_nullable:
                    flags.append("NOT NULL")
                flag_str = f" [{', '.join(flags)}]" if flags else ""
                type_str = col.udt_name if col.data_type == "USER-DEFINED" else col.data_type
                line = f"  - {col.name}: {type_str}{flag_str}"
                if col.distinct_values:
                    vals = ", ".join(repr(v) for v in col.distinct_values[:15])
                    line += f" | values: {vals}"
                lines.append(line)

            if table.sample_rows:
                if table.is_small_reference:
                    lines.append("  Reference rows:")
                    for row in table.sample_rows[:12]:
                        compact = {
                            k: _truncate_sample(v, 240) if v is not None else None
                            for k, v in row.items()
                        }
                        lines.append(f"    {compact}")
                else:
                    lines.append("  Sample rows:")
                    for row in table.sample_rows[:2]:
                        compact = {
                            k: _truncate_sample(v, 60) if v is not None else None
                            for k, v in row.items()
                        }
                        lines.append(f"    {compact}")

        if len(self.tables) > max_tables:
            remaining = [t.qualified_name for t in self.tables[max_tables:]]
            lines.append(f"\nAdditional tables omitted for brevity: {', '.join(remaining)}")

        return "\n".join(lines)


class SchemaIntrospector:
    """Introspects and TTL-caches PostgreSQL database schemas."""

    def __init__(self, db_manager: DatabaseManager, ttl_seconds: int = 600) -> None:
        self._db = db_manager
        self._ttl = ttl_seconds
        self._cache: dict[str, DatabaseSchema] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def get_schema(self, dsn: str, *, force_refresh: bool = False) -> DatabaseSchema:
        """Return cached or freshly introspected DatabaseSchema for a DSN."""
        fp = dsn_fingerprint(dsn)
        now = time.monotonic()
        cached = self._cache.get(fp)
        if not force_refresh and cached is not None and (now - cached.introspected_at) < self._ttl:
            return cached

        lock = self._locks.setdefault(fp, asyncio.Lock())
        async with lock:
            cached = self._cache.get(fp)
            if not force_refresh and cached is not None and (time.monotonic() - cached.introspected_at) < self._ttl:
                return cached
            schema = await self._introspect(dsn, fp)
            self._cache[fp] = schema
            return schema

    async def _introspect(self, dsn: str, fp: str) -> DatabaseSchema:
        tables_res = await self._db.execute_readonly(
            dsn,
            """
            SELECT
                t.table_schema,
                t.table_name,
                t.table_type,
                COALESCE(c.reltuples::bigint, 0) AS approx_rows
            FROM information_schema.tables t
            LEFT JOIN pg_namespace n ON n.nspname = t.table_schema
            LEFT JOIN pg_class c ON c.relnamespace = n.oid AND c.relname = t.table_name
            WHERE t.table_schema NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
            ORDER BY (t.table_schema = 'public') DESC, t.table_schema, t.table_name
            LIMIT 100
            """,
            timeout_ms=5000,
            max_rows=100,
        )

        cols_res = await self._db.execute_readonly(
            dsn,
            """
            SELECT
                table_schema,
                table_name,
                column_name,
                data_type,
                udt_name,
                is_nullable
            FROM information_schema.columns
            WHERE table_schema NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
            ORDER BY table_schema, table_name, ordinal_position
            LIMIT 2000
            """,
            timeout_ms=5000,
            max_rows=2000,
        )

        pk_res = await self._db.execute_readonly(
            dsn,
            """
            SELECT
                tc.table_schema,
                tc.table_name,
                kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
                ON tc.constraint_name = kcu.constraint_name
                AND tc.constraint_schema = kcu.constraint_schema
            WHERE tc.constraint_type = 'PRIMARY KEY'
              AND tc.table_schema NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
            LIMIT 1000
            """,
            timeout_ms=5000,
            max_rows=1000,
        )

        fk_res = await self._db.execute_readonly(
            dsn,
            """
            SELECT
                tc.table_schema AS source_schema,
                tc.table_name AS source_table,
                kcu.column_name AS source_column,
                ccu.table_schema AS target_schema,
                ccu.table_name AS target_table,
                ccu.column_name AS target_column
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
                ON tc.constraint_name = kcu.constraint_name
                AND tc.constraint_schema = kcu.constraint_schema
            JOIN information_schema.constraint_column_usage ccu
                ON ccu.constraint_name = tc.constraint_name
                AND ccu.constraint_schema = tc.constraint_schema
            WHERE tc.constraint_type = 'FOREIGN KEY'
              AND tc.table_schema NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
            LIMIT 1000
            """,
            timeout_ms=5000,
            max_rows=1000,
        )

        pk_set: set[tuple[str, str, str]] = {
            (r["table_schema"], r["table_name"], r["column_name"]) for r in pk_res.rows
        }

        fk_map: dict[tuple[str, str, str], str] = {}
        foreign_keys: list[ForeignKeyInfo] = []
        for r in fk_res.rows:
            src_name = r["source_table"] if r["source_schema"] == "public" else f"{r['source_schema']}.{r['source_table']}"
            tgt_name = r["target_table"] if r["target_schema"] == "public" else f"{r['target_schema']}.{r['target_table']}"
            fk_map[(r["source_schema"], r["source_table"], r["source_column"])] = f"{tgt_name}.{r['target_column']}"
            foreign_keys.append(
                ForeignKeyInfo(
                    source_table=src_name,
                    source_column=r["source_column"],
                    target_table=tgt_name,
                    target_column=r["target_column"],
                )
            )

        cols_by_table: dict[tuple[str, str], list[ColumnInfo]] = {}
        for r in cols_res.rows:
            key = (r["table_schema"], r["table_name"])
            col_name = r["column_name"]
            cols_by_table.setdefault(key, []).append(
                ColumnInfo(
                    name=col_name,
                    data_type=r["data_type"],
                    udt_name=r["udt_name"],
                    is_nullable=(r["is_nullable"] == "YES"),
                    is_primary_key=(r["table_schema"], r["table_name"], col_name) in pk_set,
                    foreign_key_target=fk_map.get((r["table_schema"], r["table_name"], col_name)),
                )
            )

        tables: list[TableInfo] = []
        for r in tables_res.rows:
            key = (r["table_schema"], r["table_name"])
            tables.append(
                TableInfo(
                    schema_name=r["table_schema"],
                    table_name=r["table_name"],
                    table_type=r["table_type"],
                    approx_rows=int(r["approx_rows"] or 0),
                    columns=cols_by_table.get(key, []),
                )
            )

        await self._enrich_samples(dsn, tables)

        return DatabaseSchema(
            fingerprint=fp,
            tables=tables,
            foreign_keys=foreign_keys,
            introspected_at=time.monotonic(),
        )

    async def _enrich_samples(self, dsn: str, tables: list[TableInfo]) -> None:
        sem = asyncio.Semaphore(4)

        async def enrich_table(table: TableInfo) -> None:
            async with sem:
                q_table = f"{_quote_ident(table.schema_name)}.{_quote_ident(table.table_name)}"
                safe_cols = [c for c in table.columns if not _SENSITIVE_COL_RE.search(c.name)]
                if not safe_cols:
                    return

                is_pii_table = bool(_PII_TABLE_RE.search(table.table_name))
                select_list = ", ".join(_quote_ident(c.name) for c in safe_cols[:25])
                try:
                    # Fetch up to 13 rows to detect tiny non-PII reference/policy/config tables
                    probe_limit = 2 if is_pii_table else 13
                    sample_res = await self._db.execute_readonly(
                        dsn,
                        f"SELECT {select_list} FROM {q_table} LIMIT {probe_limit}",
                        timeout_ms=2000,
                        max_rows=probe_limit,
                    )
                    if not is_pii_table and 1 <= len(sample_res.rows) <= 12:
                        table.is_small_reference = True
                        table.approx_rows = len(sample_res.rows)
                        table.sample_rows = sample_res.rows
                    elif not is_pii_table:
                        table.sample_rows = sample_res.rows[:2]
                except Exception as exc:
                    logger.debug("Sample rows skipped for %s: %s", table.qualified_name, type(exc).__name__)

                candidate_cols = [
                    c
                    for c in safe_cols
                    if (c.data_type.lower() in _TEXT_TYPES) and not c.is_primary_key
                ][:8]
                for col in candidate_cols:
                    q_col = _quote_ident(col.name)
                    try:
                        dist_res = await self._db.execute_readonly(
                            dsn,
                            (
                                f"SELECT DISTINCT sub.val FROM ("
                                f"SELECT {q_col}::text AS val FROM {q_table} "
                                f"WHERE {q_col} IS NOT NULL LIMIT 400"
                                f") sub WHERE length(sub.val) <= 60 LIMIT 18"
                            ),
                            timeout_ms=1500,
                            max_rows=18,
                        )
                        vals = [str(r["val"]) for r in dist_res.rows if r.get("val") is not None]
                        if 1 <= len(vals) <= 16:
                            col.distinct_values = vals
                    except Exception as exc:
                        logger.debug(
                            "Distinct values skipped for %s.%s: %s",
                            table.qualified_name,
                            col.name,
                            type(exc).__name__,
                        )

        await asyncio.gather(*(enrich_table(t) for t in tables[:30]))
