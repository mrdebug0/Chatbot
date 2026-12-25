"""Database-agnostic customer support agent with NL-to-SQL, retry, and strict grounding."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.config import Settings
from app.db import DatabaseExecutionError, DatabaseManager, QueryResult, dsn_fingerprint
from app.llm import LLMClient, LLMError
from app.memory import ConversationMemory, Turn
from app.schema import DatabaseSchema, SchemaIntrospector
from app.sql_safety import SQLValidationError, validate_and_prepare_sql

logger = logging.getLogger(__name__)


class SQLPlan(BaseModel):
    """Structured output for initial intent resolution and SQL planning."""

    standalone_question: str = Field(
        description="Customer question rewritten with full context from conversation history."
    )
    action: Literal["query_db", "handoff", "clarify"] = Field(
        description=(
            "'query_db' if the database can potentially answer, "
            "'handoff' if the question asks for info/policies/actions absent from the database, "
            "'clarify' only for greetings or completely ambiguous messages with no search target."
        )
    )
    sql: str = Field(
        default="",
        description="Single PostgreSQL SELECT/WITH query when action='query_db', else empty string.",
    )
    reason: str = Field(
        default="",
        description="Brief rationale for the chosen action or SQL strategy.",
    )
    reply_if_no_query: str = Field(
        default="",
        description="Polite customer-facing message if action is 'handoff' or 'clarify'.",
    )


class SQLRepair(BaseModel):
    """Structured output for repairing a failed or empty SQL query."""

    can_retry: bool = Field(
        description="True if a corrected/broadened SELECT query can be tried, False to hand off."
    )
    sql: str = Field(
        default="",
        description="Corrected PostgreSQL SELECT/WITH query when can_retry=True.",
    )
    reason: str = Field(default="", description="Why this change was made or why retry is skipped.")


class GroundedAnswer(BaseModel):
    """Structured output for final customer-facing response synthesis."""

    needs_human_handoff: bool = Field(
        description=(
            "True when the answer is NOT reliably present in the SQL result, "
            "requires human action/policy knowledge, or the query failed/returned insufficient proof."
        )
    )
    answer: str = Field(
        description=(
            "Concise, helpful, customer-facing reply strictly grounded in the SQL rows. "
            "Must NEVER invent prices, dates, quantities, records, or policies."
        )
    )


@dataclass
class AgentResponse:
    """Result returned by the support agent for one customer turn."""

    answer: str
    handoff: bool
    sql_queries: list[str] = field(default_factory=list)
    row_counts: list[int] = field(default_factory=list)
    standalone_question: str = ""
    error: str | None = None


_SQL_PLAN_SYSTEM = """You are an expert PostgreSQL customer-support analyst.
You connect to an unfamiliar business database and must plan how to answer a customer's message accurately.

Rules:
1. First resolve any follow-up references (e.g., "and in blue?", "what about the cheapest one?", "how many left?") using the conversation history.
2. Customers may write short fragments, typos, or Hinglish (e.g., "kitne ka hai", "blue mein milega?", "soffa", "kab tak aayega"). Understand their intent carefully.
3. Decide the action:
   - "query_db": Whenever any table/column might hold the requested facts (products, prices, stock, orders, bookings, stores, staff, branches, schedules, services, etc.).
   - "handoff": When the question asks about policies, rules, warranties, refunds, external facts, or actions that clearly have NO table or column in the schema, OR the user explicitly asks for a human agent. Never guess or make up a policy!
   - "clarify": Only for pure greetings ("hi", "hello") or messages with zero actionable query even after checking history.
4. When writing PostgreSQL SQL:
   - Output ONLY a single SELECT or WITH ... SELECT statement. Never use INSERT, UPDATE, DELETE, DROP, ALTER, or pg_catalog.
   - Use ONLY exact table and column names from the provided schema. Double-quote identifiers that have uppercase letters or special characters.
   - Join tables explicitly using the documented foreign keys or inferred join keys.
   - For text searches (names, colors, categories, cities, statuses), ALWAYS use case-insensitive ILIKE with '%' wildcards (e.g., col ILIKE '%blue%') and match against the sample/distinct values shown in the schema!
   - Include all helpful columns in SELECT (e.g., item name, variant/color, price, stock/quantity, store/branch, status) so the final responder has complete facts.
   - For "cheapest", "most expensive", "top", "how many left", "total", compute the exact ORDER BY / MIN / MAX / COUNT / SUM in SQL.
   - Keep LIMIT <= 50 unless aggregating."""

_SQL_REPAIR_SYSTEM = """You are repairing a PostgreSQL SELECT query for a customer-support bot.
Given the database schema, the customer's question, the previous SQL query, and either an error message or an empty (0-row) result:
- If there was a SQL/column/type error, fix the query using exact table/column names and valid PostgreSQL syntax.
- If the query returned 0 rows because filters were too strict (e.g. exact '=' match instead of ILIKE '%...%', wrong status string vs sample distinct values, minor spelling typo, or joining an optional table with INNER JOIN instead of LEFT JOIN), write ONE broader, fuzzier SELECT query to verify what actually exists.
- If there is genuinely no reasonable alternative query to try, set can_retry=False."""

_ANSWER_SYSTEM = """You are a truthful, polite customer-support assistant.
Your #1 rule is ZERO HALLUCINATION:
- You may ONLY state facts (prices, counts, dates, availability, names, locations, statuses, policies) that appear verbatim or are directly computed in the SQL query result provided to you.
- NEVER invent, guess, or assume any price, date, stock count, product detail, discount, warranty, or policy not in the SQL result.
- If the SQL result does not contain the information needed to answer the customer's question (for example, missing columns/tables, ambiguous match that cannot be verified, or the query returned 0 rows when the user asked about something that may exist under another record or policy), set needs_human_handoff=True and politely inform the customer that you are connecting them to a human support agent who can help.
- Exception for 0 rows: ONLY state that an item/option is unavailable (with needs_human_handoff=False) if the SQL result or schema clearly confirms the catalog/inventory was searched on the exact matching category and zero matching stock exists—otherwise, when in doubt, prefer needs_human_handoff=True rather than risking a wrong claim.
- Keep the answer clear, concise, and friendly in plain English."""


def _format_history(turns: list[Turn]) -> str:
    if not turns:
        return "(no prior conversation)"
    lines: list[str] = []
    for turn in turns[-8:]:
        label = "Customer" if turn.role == "user" else "Assistant"
        line = f"{label}: {turn.content}"
        if turn.resolved_intent and turn.role == "user":
            line += f" [intent: {turn.resolved_intent}]"
        lines.append(line)
    return "\n".join(lines)


class SupportAgent:
    """Orchestrates schema introspection, SQL generation/repair, safe execution, and grounded answers."""

    def __init__(
        self,
        settings: Settings,
        db_manager: DatabaseManager,
        introspector: SchemaIntrospector,
        llm_client: LLMClient,
        memory: ConversationMemory,
    ) -> None:
        self._settings = settings
        self._db = db_manager
        self._introspector = introspector
        self._llm = llm_client
        self._memory = memory

    async def answer_message(
        self,
        *,
        db_url: str,
        message: str,
        session_id: str | None = None,
    ) -> AgentResponse:
        """Process one customer message against `db_url` and return a grounded response."""
        db_fp = dsn_fingerprint(db_url)
        history = await self._memory.get_history(session_id, db_fp)

        try:
            schema: DatabaseSchema = await self._introspector.get_schema(db_url)
        except Exception as exc:
            logger.exception("Schema introspection failed for db=%s", db_fp)
            return AgentResponse(
                answer="I'm unable to access the business database right now. Let me connect you with a human support agent.",
                handoff=True,
                error=str(exc),
            )

        schema_text = schema.to_prompt_text()
        history_text = _format_history(history)

        plan_prompt = (
            f"Database Schema:\n{schema_text}\n\n"
            f"Conversation History:\n{history_text}\n\n"
            f"Current Customer Message:\n{message}"
        )

        try:
            plan = await self._llm.generate_structured(
                system_instruction=_SQL_PLAN_SYSTEM,
                prompt=plan_prompt,
                response_model=SQLPlan,
                model_override=self._settings.gemini_sql_model if self._settings.llm_provider == "gemini" else None,
                thinking_level="low",
            )
        except LLMError as exc:
            logger.exception("SQL planning LLM failed")
            return AgentResponse(
                answer="Let me connect you with a human support agent to assist with your request.",
                handoff=True,
                error=str(exc),
            )

        if plan.action == "handoff":
            reply = plan.reply_if_no_query.strip() or (
                "I don't have that information in our records. Let me hand you over to a human support agent who can help."
            )
            await self._memory.append_exchange(
                session_id,
                db_fp,
                message,
                reply,
                resolved_intent=plan.standalone_question,
            )
            return AgentResponse(
                answer=reply,
                handoff=True,
                standalone_question=plan.standalone_question,
            )

        if plan.action == "clarify":
            reply = plan.reply_if_no_query.strip() or (
                "Hi! How can I help you today? Feel free to ask about products, prices, availability, or orders."
            )
            await self._memory.append_exchange(
                session_id,
                db_fp,
                message,
                reply,
                resolved_intent=plan.standalone_question,
            )
            return AgentResponse(
                answer=reply,
                handoff=False,
                standalone_question=plan.standalone_question,
            )

        executed_sqls: list[str] = []
        row_counts: list[int] = []
        current_sql = plan.sql
        query_result: QueryResult | None = None
        last_error: str | None = None
        empty_retried = False

        max_attempts = 1 + max(0, self._settings.max_sql_retries)
        for attempt in range(max_attempts):
            try:
                safe_sql = validate_and_prepare_sql(
                    current_sql,
                    default_limit=self._settings.sql_default_limit,
                    max_limit=self._settings.sql_max_limit,
                )
            except SQLValidationError as exc:
                last_error = f"SQL validation error: {exc}"
                safe_sql = ""

            if safe_sql:
                try:
                    executed_sqls.append(safe_sql)
                    query_result = await self._db.execute_readonly(
                        db_url,
                        safe_sql,
                        timeout_ms=self._settings.sql_timeout_ms,
                        max_rows=self._settings.sql_max_limit,
                    )
                    row_counts.append(query_result.row_count)
                    last_error = None

                    if query_result.row_count > 0:
                        break

                    # Allow at most one broadening retry on 0 rows if retries remain
                    if empty_retried or attempt >= max_attempts - 1:
                        break
                    empty_retried = True
                    repair_reason = (
                        "The query succeeded but returned 0 rows. "
                        "Check whether filters were too narrow (casing, exact '=', inner join, typo) "
                        "and try a broader ILIKE/LEFT JOIN query if appropriate."
                    )
                except DatabaseExecutionError as exc:
                    last_error = f"PostgreSQL execution error: {exc}"
                    repair_reason = last_error
            else:
                repair_reason = last_error or "Invalid SQL."

            if attempt >= max_attempts - 1:
                break

            repair_prompt = (
                f"Database Schema:\n{schema_text}\n\n"
                f"Customer Question: {plan.standalone_question}\n"
                f"Previous SQL:\n{current_sql}\n\n"
                f"Feedback:\n{repair_reason}"
            )
            try:
                repair = await self._llm.generate_structured(
                    system_instruction=_SQL_REPAIR_SYSTEM,
                    prompt=repair_prompt,
                    response_model=SQLRepair,
                    model_override=self._settings.gemini_sql_model if self._settings.llm_provider == "gemini" else None,
                    thinking_level="low",
                )
            except LLMError as exc:
                last_error = str(exc)
                break

            if not repair.can_retry or not repair.sql.strip():
                break
            current_sql = repair.sql

        if query_result is None:
            reply = (
                "I couldn't retrieve the exact details from the database right now. "
                "Let me connect you with a human support agent to assist you."
            )
            await self._memory.append_exchange(
                session_id,
                db_fp,
                message,
                reply,
                resolved_intent=plan.standalone_question,
            )
            return AgentResponse(
                answer=reply,
                handoff=True,
                sql_queries=executed_sqls,
                row_counts=row_counts,
                standalone_question=plan.standalone_question,
                error=last_error,
            )

        result_payload = {
            "sql": executed_sqls[-1] if executed_sqls else "",
            "columns": query_result.columns,
            "row_count": query_result.row_count,
            "truncated": query_result.truncated,
            "rows": query_result.rows[:50],
        }
        answer_prompt = (
            f"Conversation History:\n{history_text}\n\n"
            f"Original Customer Message: {message}\n"
            f"Resolved Question: {plan.standalone_question}\n\n"
            f"Database Query Result (JSON):\n{json.dumps(result_payload, ensure_ascii=False)}"
        )

        try:
            decision = await self._llm.generate_structured(
                system_instruction=_ANSWER_SYSTEM,
                prompt=answer_prompt,
                response_model=GroundedAnswer,
                thinking_level="minimal",
            )
        except LLMError as exc:
            logger.exception("Answer synthesis LLM failed")
            return AgentResponse(
                answer="Let me connect you with a human support agent to assist with your request.",
                handoff=True,
                sql_queries=executed_sqls,
                row_counts=row_counts,
                standalone_question=plan.standalone_question,
                error=str(exc),
            )

        final_sql = executed_sqls[-1] if executed_sqls else None
        await self._memory.append_exchange(
            session_id,
            db_fp,
            message,
            decision.answer,
            resolved_intent=plan.standalone_question,
            sql_used=final_sql,
        )
        return AgentResponse(
            answer=decision.answer,
            handoff=decision.needs_human_handoff,
            sql_queries=executed_sqls,
            row_counts=row_counts,
            standalone_question=plan.standalone_question,
        )
