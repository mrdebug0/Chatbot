"""Load a multi-sheet Excel workbook into PostgreSQL (one table per sheet)."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg

_CREATE_TABLE_RE = re.compile(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([^\s(]+)", re.IGNORECASE)


def _sanitize_ident(name: str, preserve_case: bool = False) -> str:
    cleaned = name.strip()
    if not preserve_case:
        cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", cleaned).strip("_").lower()
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


def _quote_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _pg_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(series):
        return "BIGINT"
    if pd.api.types.is_float_dtype(series):
        non_null = series.dropna()
        if not non_null.empty and (non_null % 1 == 0).all():
            return "BIGINT"
        return "DOUBLE PRECISION"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "TIMESTAMP"
    return "TEXT"


def _clean_cell(val: Any) -> Any:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(val, "to_pydatetime"):
        return val.to_pydatetime()
    if hasattr(val, "item"):
        val = val.item()
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        if val.is_integer():
            return int(val)
    return val


def load_excel_to_postgres(
    excel_path: Path,
    db_url: str,
    *,
    schema: str = "public",
    schema_sql_path: Path | None = None,
    skip_sheets: set[str] | None = None,
    preserve_names: bool = False,
) -> dict[str, int]:
    """Load data sheets in `excel_path` into PostgreSQL tables."""
    if db_url.startswith("postgres://"):
        db_url = "postgresql://" + db_url[len("postgres://") :]

    skip = {s.lower() for s in (skip_sheets or {"readme"})}
    sheets: dict[str, pd.DataFrame] = pd.read_excel(excel_path, sheet_name=None)
    counts: dict[str, int] = {}

    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {_quote_ident(schema)}")
            cur.execute(f"SET search_path TO {_quote_ident(schema)}")

            ddl_tables: list[str] = []
            if schema_sql_path is not None:
                ddl_text = schema_sql_path.read_text(encoding="utf-8")
                ddl_tables = [m.group(1).strip('"') for m in _CREATE_TABLE_RE.finditer(ddl_text)]
                for tbl in reversed(ddl_tables):
                    cur.execute(f"DROP TABLE IF EXISTS {_quote_ident(tbl)} CASCADE")
                cur.execute(ddl_text)

            for sheet_name, df in sheets.items():
                if sheet_name.strip().lower() in skip:
                    continue

                table_name = _sanitize_ident(str(sheet_name), preserve_case=preserve_names)
                if ddl_tables and table_name not in ddl_tables:
                    continue

                df = df.copy()
                df.columns = [
                    _sanitize_ident(str(col), preserve_case=preserve_names)
                    for col in df.columns
                ]

                fq_table = f"{_quote_ident(schema)}.{_quote_ident(table_name)}"
                if not ddl_tables:
                    col_defs = [
                        f"{_quote_ident(col)} {_pg_type(df[col])}"
                        for col in df.columns
                    ]
                    cur.execute(f"DROP TABLE IF EXISTS {fq_table} CASCADE")
                    cur.execute(f"CREATE TABLE {fq_table} ({', '.join(col_defs)})")

                if not df.empty:
                    col_list = ", ".join(_quote_ident(c) for c in df.columns)
                    placeholders = ", ".join(["%s"] * len(df.columns))
                    insert_sql = f"INSERT INTO {fq_table} ({col_list}) VALUES ({placeholders})"

                    rows = [
                        tuple(_clean_cell(v) for v in row)
                        for row in df.itertuples(index=False, name=None)
                    ]
                    cur.executemany(insert_sql, rows)

                counts[table_name] = len(df)
            cur.execute("ANALYZE")
        conn.commit()

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Excel workbook sheets into PostgreSQL.")
    parser.add_argument("excel_path", type=Path, help="Path to the .xlsx file.")
    parser.add_argument("--db-url", required=True, help="PostgreSQL connection string.")
    parser.add_argument("--schema", default="public", help="Target schema (default: public).")
    parser.add_argument(
        "--schema-sql",
        type=Path,
        default=None,
        help="Optional CREATE TABLE .sql script to enforce exact PKs/FKs/types.",
    )
    parser.add_argument(
        "--preserve-names",
        action="store_true",
        help="Preserve original sheet and column names instead of snake_case normalization.",
    )
    args = parser.parse_args()

    loaded = load_excel_to_postgres(
        args.excel_path,
        args.db_url,
        schema=args.schema,
        schema_sql_path=args.schema_sql,
        preserve_names=args.preserve_names,
    )
    for table, row_count in loaded.items():
        print(f"Loaded {table}: {row_count} rows")


if __name__ == "__main__":
    main()
