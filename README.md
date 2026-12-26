# Universal Database Customer Support Chatbot

An AI customer-support API that connects to any unseen PostgreSQL database, introspects its schema at `/connect`, and answers customer questions accurately at `/chat` without hallucinating facts.

## Approach

1. **Automatic Schema Discovery (`/connect`)**: Reads `information_schema` and `pg_catalog` to map tables, columns, primary/foreign keys, inferred `*_id` join keys, and low-cardinality distinct values. Non-PII reference tables (such as store rules or policies) are summarized compactly, while customer PII columns are masked from prompt samples.
2. **Multi-Turn Memory**: Stores recent turns per `(source_id, session_id)` so short follow-ups (e.g., `"and in blue?"`, `"can I still cancel it?"`), typos, and Hinglish queries resolve cleanly.
3. **Multi-Step SQL Investigation**: The agent runs up to 4 read-only PostgreSQL queries per turn—checking transactional records, business rule/policy tables, and alternative stores or variants when an item is out of stock or discontinued—and automatically repairs SQL errors or overly narrow filters.
4. **SQL Guardrails**: Every generated query is AST-validated with `sqlglot` (single `SELECT`/`WITH` statement only, dangerous functions and system catalogs blocked, `LIMIT` enforced) and executed inside a PostgreSQL `READ ONLY` transaction with `statement_timeout`.
5. **Zero-Hallucination Grounding & Human Handoff**: Answers are plain text (under 1,000 characters) grounded strictly in SQL results. Requests requiring refunds, disputes, other customers' private data, or missing information trigger `handoff: true`.

## Run Locally

```bash
pip install -r requirements.txt
cp .env.example .env  # set GEMINI_API_KEY (or OPENROUTER_API_KEY)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Load Practice Data & Evaluate

```bash
python scripts/load_excel.py case_files/grihasta_practice_data.xlsx --db-url "$DATABASE_URL" --schema-sql case_files/practice_schema.sql
python scripts/eval_examples.py --db-url "$DATABASE_URL" --in-process --judge
```
# Chatbot
