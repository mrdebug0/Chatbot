"""Unit tests for sqlglot AST validation and safety rules."""

import pytest

from app.sql_safety import SQLValidationError, validate_and_prepare_sql


def test_allows_simple_select_and_injects_limit():
    out = validate_and_prepare_sql("SELECT name, price FROM products WHERE color = 'blue'")
    assert "SELECT" in out.upper()
    assert "LIMIT 50" in out.upper()


def test_caps_oversized_limit():
    out = validate_and_prepare_sql("SELECT * FROM products LIMIT 99999", max_limit=200)
    assert "LIMIT 200" in out.upper()


def test_allows_with_cte():
    sql = """
    WITH cheap AS (
        SELECT id, name, price FROM products ORDER BY price ASC LIMIT 5
    )
    SELECT * FROM cheap
    """
    out = validate_and_prepare_sql(sql)
    assert "WITH cheap AS" in out
    assert "LIMIT 50" in out.upper()


def test_strips_markdown_fences_and_semicolon():
    out = validate_and_prepare_sql("```sql\nSELECT COUNT(*) FROM orders;\n```")
    assert out.upper().startswith("SELECT COUNT(*)")
    assert ";" not in out


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   ",
        "DROP TABLE products",
        "DELETE FROM orders WHERE id = 1",
        "UPDATE products SET price = 0",
        "INSERT INTO products (name) VALUES ('hack')",
        "ALTER TABLE products ADD COLUMN x INT",
        "TRUNCATE TABLE orders",
        "SELECT 1; DROP TABLE products",
        "SELECT * INTO temp_copy FROM products",
        "SELECT * FROM products FOR UPDATE",
        "SELECT pg_sleep(10)",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM pg_stat_activity",
    ],
)
def test_blocks_unsafe_or_mutating_queries(bad_sql: str):
    with pytest.raises(SQLValidationError):
        validate_and_prepare_sql(bad_sql)
