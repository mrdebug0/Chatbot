"""AST-based PostgreSQL query validation and safety enforcement using sqlglot."""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

_CODE_FENCE_RE = re.compile(r"^```(?:sql)?\s*|\s*```$", re.IGNORECASE)

_FORBIDDEN_EXPRESSIONS = tuple(
    cls
    for cls_name in (
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Create",
        "Alter",
        "TruncateTable",
        "Merge",
        "Copy",
        "Command",
        "Set",
        "Transaction",
        "Commit",
        "Rollback",
        "Grant",
        "Revoke",
        "Into",
        "Use",
        "Execute",
        "Explain",
        "Analyze",
    )
    if (cls := getattr(exp, cls_name, None)) is not None
)

_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "lo_import",
        "lo_export",
        "lo_get",
        "lo_put",
        "dblink",
        "dblink_connect",
        "dblink_exec",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "set_config",
        "query_to_xml",
    }
)

_FORBIDDEN_SCHEMAS = frozenset({"pg_catalog", "information_schema", "pg_toast"})


class SQLValidationError(Exception):
    """Raised when a generated SQL statement fails safety or syntax checks."""


def _strip_fences(raw_sql: str) -> str:
    text = raw_sql.strip()
    if text.startswith("```"):
        text = _CODE_FENCE_RE.sub("", text).strip()
    return text.rstrip(";").strip()


def _check_node_safety(root: exp.Expression) -> None:
    if not isinstance(root, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise SQLValidationError(
            f"Only SELECT queries are permitted, got {type(root).__name__}."
        )

    for node in root.walk():
        if isinstance(node, _FORBIDDEN_EXPRESSIONS):
            raise SQLValidationError(
                f"Forbidden SQL operation: {type(node).__name__}."
            )
        if isinstance(node, exp.Select):
            if node.args.get("into") is not None:
                raise SQLValidationError("SELECT INTO is not permitted.")
            if node.args.get("locks"):
                raise SQLValidationError("Row-level locking clauses are not permitted.")
        if isinstance(node, exp.Func):
            func_name = (
                node.name.lower()
                if isinstance(node, exp.Anonymous)
                else node.sql_name().lower()
            )
            if func_name in _FORBIDDEN_FUNCTIONS:
                raise SQLValidationError(f"Forbidden SQL function: {func_name}.")
        if isinstance(node, exp.Table):
            schema_name = (node.db or "").lower()
            table_name = (node.name or "").lower()
            if schema_name in _FORBIDDEN_SCHEMAS or table_name.startswith("pg_"):
                raise SQLValidationError(
                    f"Access to system table or schema '{schema_name or table_name}' is blocked."
                )


def _enforce_limit(root: exp.Expression, default_limit: int, max_limit: int) -> exp.Expression:
    limit_expr = root.args.get("limit")
    if limit_expr is None:
        return root.limit(default_limit)

    limit_val_expr = limit_expr.expression
    if isinstance(limit_val_expr, exp.Literal) and limit_val_expr.is_int:
        try:
            requested = int(limit_val_expr.this)
        except ValueError:
            requested = max_limit
        if requested <= 0:
            return root.limit(default_limit)
        if requested > max_limit:
            return root.limit(max_limit)
        return root

    return root.limit(max_limit)


def validate_and_prepare_sql(
    raw_sql: str,
    *,
    default_limit: int = 50,
    max_limit: int = 200,
) -> str:
    """Validate an LLM-generated SQL string and enforce read-only + LIMIT invariants."""
    cleaned = _strip_fences(raw_sql)
    if not cleaned:
        raise SQLValidationError("Empty SQL query.")

    try:
        statements = sqlglot.parse(cleaned, read="postgres")
    except sqlglot.errors.ParseError as exc:
        raise SQLValidationError(f"SQL syntax error: {exc}") from exc

    statements = [stmt for stmt in statements if stmt is not None]
    if len(statements) != 1:
        raise SQLValidationError(
            f"Expected exactly 1 SQL statement, got {len(statements)}."
        )

    stmt = statements[0]
    _check_node_safety(stmt)
    stmt = _enforce_limit(stmt, default_limit=default_limit, max_limit=max_limit)
    return stmt.sql(dialect="postgres")
