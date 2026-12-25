# Universal Database Customer Support Chatbot

An AI customer-support chatbot that connects to any unseen PostgreSQL database, automatically introspects tables, columns, relationships, and representative values, and answers customer queries safely without hallucination.

## Architecture

1. **Schema Introspector (`app/schema.py`)**: Reads `information_schema` and `pg_catalog` metadata (tables, primary/foreign keys, types, approximate row counts, low-cardinality distinct values, and safe sample rows) and caches per database connection string.
2. **Conversation Memory (`app/memory.py`)**: Maintains per-session turns so short follow-ups (e.g. `"and in blue?"`) resolve against prior context.
3. **LLM SQL & Grounding Pipeline (`app/llm.py`, `app/agent.py`)**:
   - Rewrites follow-up/Hinglish/typo-laden customer messages into clear query intent.
   - Generates read-only PostgreSQL `SELECT` queries grounded in the discovered schema.
   - Retries with DB/validator feedback if a query fails.
   - Produces strictly grounded customer answers—or triggers human handoff when the answer is not in the database.
4. **SQL Safety Layer (`app/sql_safety.py`, `app/db.py`)**:
   - Parses SQL via `sqlglot` AST to enforce single-statement `SELECT`/`WITH` queries only.
   - Blocks DML/DDL, admin functions, and system tables.
   - Injects/caps `LIMIT` and executes inside a `READ ONLY` transaction with `statement_timeout`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```
