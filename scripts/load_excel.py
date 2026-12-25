"""Load a multi-sheet Excel workbook into PostgreSQL (one table per sheet)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import psycopg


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
        # Check if all non-null floats are actually whole numbers
        non_null = series.dropna()
        if not non_null.empty and (non_null % 1 == 0).all():
            return "BIGINT"
        return "DOUBLE PRECISION"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "TIMESTAMP"
    return "TEXT"


def load_excel_to_postgres(
    excel_path: Path,
    db_url: str,
    *,
    schema: str = "public",
    preserve_names: bool = False,
) -> dict[str, int]:
    """Load all sheets in `excel_path` into PostgreSQL tables."""
    if db_url.startswith("postgres://"):
        db_url = "postgresql://" + db_url[len("postgres://") :]

    sheets: dict[str, pd.DataFrame] = pd.read_excel(excel_path, sheet_name=None)
    counts: dict[str, int] = {}

    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {_quote_ident(schema)}")
            for sheet_name, df in sheets.items():
                table_name = _sanitize_ident(str(sheet_name), preserve_case=preserve_names)
                df = df.copy()
                df.columns = [
                    _sanitize_ident(str(col), preserve_case=preserve_names)
                    for col in df.columns
                ]

                col_defs = [
                    f"{_quote_ident(col)} {_pg_type(df[col])}"
                    for col in df.columns
                ]
                fq_table = f"{_quote_ident(schema)}.{_quote_ident(table_name)}"
                cur.execute(f"DROP TABLE IF EXISTS {fq_table} CASCADE")
                cur.execute(f"CREATE TABLE {fq_table} ({', '.join(col_defs)})")

                if not df.empty:
                    col_list = ", ".join(_quote_ident(c) for c in df.columns)
                    placeholders = ", ".join(["%s"] * len(df.columns))
                    insert_sql = f"INSERT INTO {fq_table} ({col_list}) VALUES ({placeholders})"

                    rows = []
                    for row in df.itertuples(index=False, name=None):
                        cleaned_row = tuple(
                            None
                            if pd.isna(v)
                            else (int(v) if isinstance(v, float) and v.is_integer() and _pg_type(df[df.columns[idx]]) == "BIGINT" else v.item() if hasattr(v, "item") else v)
                            for idx, v in enumerate(row)
                        )
                        rows.append(cleaned_row)
                    cur.executemany(insert_sql, rows)

                counts[table_name] = len(df)
        conn.commit()

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Excel workbook sheets into PostgreSQL.")
    parser.add_argument("excel_path", type=Path, help="Path to the .xlsx file.")
    parser.add_argument("--db-url", required=True, help="PostgreSQL connection string.")
    parser.add_argument("--schema", default="public", help="Target schema (default: public).")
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
        preserve_names=args.preserve_names,
    )
    for table, row_count in loaded.items():
        print(f"Loaded {table}: {row_count} rows")


if __name__ == "__main__":
    main()
