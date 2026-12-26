"""Database-agnostic customer support agent with multi-step SQL investigation and strict grounding."""

from __future__ import annotations

import datetime
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.config import Settings
from app.db import DatabaseExecutionError, DatabaseManager, dsn_fingerprint
from app.llm import LLMClient, LLMError
from app.memory import ConversationMemory, Turn
from app.schema import DatabaseSchema, SchemaIntrospector
from app.sql_safety import SQLValidationError, validate_and_prepare_sql

logger = logging.getLogger(__name__)


class AgentStep(BaseModel):
    """Structured decision for one step of the investigation loop."""

    standalone_question: str = Field(
        description="Customer question rewritten with full context from conversation history."
    )
    action: Literal["run_sql", "respond", "handoff"] = Field(
        description=(
            "'run_sql' to query PostgreSQL for facts needed to answer; "
            "'respond' when you already have all verified facts (or need a brief greeting/clarification); "
            "'handoff' when the answer is not in the database, asks for another person's private info, "
            "or requires a human agent (refunds, disputes, unstored policies/dates)."
        )
    )
    sql: str = Field(
        default="",
        description="Single PostgreSQL SELECT/WITH query when action='run_sql', else empty string.",
    )
    answer: str = Field(
        default="",
        description=(
            "Final plain-text customer reply (no markdown, <= 1000 chars) when action is 'respond' or 'handoff'. "
            "Must contain ONLY verified facts from SQL/schema results."
        ),
    )
    reasoning: str = Field(
        default="",
        description="Brief internal reasoning for debugging (never shown to the user).",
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


_AGENT_SYSTEM = """You are a truthful customer-support assistant connected to a business's live PostgreSQL database.
Answer customer questions using ONLY the schema and SQL query results you observe.

RULES:
1. ZERO HALLUCINATION: NEVER invent any price, MRP, discount, quantity, store, product, date, warranty, delivery time, or policy not observed in the DB results or schema reference rows.
2. HANDOFF (action="handoff"):
   - Requests for another customer's/person's personal/contact/account details.
   - Refunds, payment disputes, complaints, or custom orders not represented in the DB.
   - Questions whose answer is genuinely NOT in any table/column/reference row.
   - Write a short, polite plain-text message saying a human team member will help.
3. CONTEXT & LANGUAGE:
   - Resolve follow-ups ("it", "which other stores?", "can I cancel it?", "and 3 seater?") from conversation history.
   - Handle typos, casual phrasing, and Hinglish; reply in clear, concise plain English.
4. SQL GUIDELINES:
   - Single SELECT or WITH ... SELECT only; exact table/column names (double-quote mixed-case identifiers).
   - Split multi-word terms across matching columns (product name vs size/variant vs color vs city/branch) using ILIKE '%term%'. Handle hyphen/space/dimension variants with wildcards (e.g. ILIKE '%L%shape%', ILIKE '%6%9%').
   - Check status/active/sellable columns: filter to active/sellable items when listing options or finding cheapest/best matches. If a requested item is inactive/discontinued, state that and query active alternatives in the same category.
   - Do NOT use LIMIT 1 unless asked for a single item (e.g. cheapest/most expensive). Report ALL matching active variants (colors, sizes, prices, discounts, stock).
   - If out of stock at one branch/store or missing a requested color/size, run a follow-up query for other branches/stores or available variants before answering.
   - When a question combines an item/order with a business rule (returns, cancellation, warranty, delivery, EMI), check BOTH the transactional table AND any policy/FAQ/rules data.
   - On SQL error or 0 rows from strict filters, retry with a broader ILIKE / LEFT JOIN query.
5. OUTPUT: Plain text ONLY in "answer" (NO markdown **, *, #, `, or bullet symbols), <= 1000 characters."""


_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|hii+|namaste|good\s+(?:morning|afternoon|evening)|thanks?|thank\s+you|ok|okay|bye)[!.,?\s]*$",
    re.IGNORECASE,
)


def _has_successful_query(observations: list[dict[str, Any]]) -> bool:
    return any("rows" in obs for obs in observations)


def _format_history(turns: list[Turn]) -> str:
    if not turns:
        return "(no prior conversation)"
    lines: list[str] = []
    for turn in turns[-8:]:
        label = "Customer" if turn.role == "user" else "Assistant"
        line = f"{label}: {turn.content}"
        if turn.resolved_intent and turn.role == "user":
            line += f" [resolved intent: {turn.resolved_intent}]"
        lines.append(line)
    return "\n".join(lines)


def _format_observations(observations: list[dict[str, Any]]) -> str:
    if not observations:
        return "(none yet)"
    return json.dumps(observations, ensure_ascii=False)


class SupportAgent:
    """Orchestrates schema introspection, multi-step SQL investigation, and grounded answers."""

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
            logger.warning("Schema introspection failed (%s)", type(exc).__name__)
            return AgentResponse(
                answer="I cannot access our records right now. Let me connect you with a human team member who can help.",
                handoff=True,
                error=str(exc),
            )

        schema_text = schema.to_prompt_text()
        history_text = _format_history(history)
        today_str = datetime.date.today().isoformat()

        observations: list[dict[str, Any]] = []
        executed_sqls: list[str] = []
        row_counts: list[int] = []
        standalone_question = message
        last_error: str | None = None

        max_turns = max(2, self._settings.max_sql_steps + 1)
        for step_idx in range(max_turns):
            remaining_queries = self._settings.max_sql_steps - len(observations)
            step_prompt = (
                f"Current Date: {today_str}\n"
                f"Remaining SQL queries allowed this turn: {max(0, remaining_queries)}\n\n"
                f"Database Schema:\n{schema_text}\n\n"
                f"Conversation History:\n{history_text}\n\n"
                f"Current Customer Message:\n{message}\n\n"
                f"SQL Observations So Far:\n{_format_observations(observations)}"
            )

            # Force finalization if SQL budget is exhausted
            if remaining_queries <= 0:
                step_prompt += (
                    "\n\nYou have used all SQL queries for this turn. "
                    "You MUST choose action='respond' (if the SQL observations fully answer the question) "
                    "or action='handoff' (if anything is missing or uncertain)."
                )

            try:
                step = await self._llm.generate_structured(
                    system_instruction=_AGENT_SYSTEM,
                    prompt=step_prompt,
                    response_model=AgentStep,
                    model_override=(
                        self._settings.gemini_sql_model
                        if self._settings.llm_provider == "gemini"
                        else None
                    ),
                    thinking_level="low",
                )
            except LLMError as exc:
                last_error = str(exc)
                break

            if step_idx == 0 and step.standalone_question.strip():
                standalone_question = step.standalone_question.strip()

            if step.action == "handoff":
                reply = step.answer.strip() or (
                    "I don't have that information available here. Let me connect you with a human team member who can help."
                )
                await self._memory.append_exchange(
                    session_id,
                    db_fp,
                    message,
                    reply,
                    resolved_intent=standalone_question,
                    sql_used=executed_sqls[-1] if executed_sqls else None,
                )
                return AgentResponse(
                    answer=reply,
                    handoff=True,
                    sql_queries=executed_sqls,
                    row_counts=row_counts,
                    standalone_question=standalone_question,
                )

            if step.action == "respond":
                if not _has_successful_query(observations) and not _GREETING_RE.match(message):
                    # Prevent answering from memory/guessing without querying PostgreSQL first
                    if remaining_queries > 0:
                        observations.append(
                            {
                                "error": (
                                    "You MUST run a PostgreSQL SELECT query (action='run_sql') to verify facts "
                                    "before answering. Do not answer from memory or guess. If the schema has no "
                                    "relevant table/column for this question, use action='handoff'."
                                )
                            }
                        )
                        continue
                    break

                reply = step.answer.strip()
                if not reply:
                    reply = "Let me connect you with a human team member who can help you with this."
                    handoff = True
                else:
                    handoff = False
                await self._memory.append_exchange(
                    session_id,
                    db_fp,
                    message,
                    reply,
                    resolved_intent=standalone_question,
                    sql_used=executed_sqls[-1] if executed_sqls else None,
                )
                return AgentResponse(
                    answer=reply,
                    handoff=handoff,
                    sql_queries=executed_sqls,
                    row_counts=row_counts,
                    standalone_question=standalone_question,
                )

            # action == "run_sql"
            if remaining_queries <= 0 or not step.sql.strip():
                break

            try:
                safe_sql = validate_and_prepare_sql(
                    step.sql,
                    default_limit=self._settings.sql_default_limit,
                    max_limit=self._settings.sql_max_limit,
                )
            except SQLValidationError as exc:
                last_error = f"SQL validation error: {exc}"
                observations.append({"sql": step.sql, "error": last_error})
                continue

            try:
                executed_sqls.append(safe_sql)
                res = await self._db.execute_readonly(
                    db_url,
                    safe_sql,
                    timeout_ms=self._settings.sql_timeout_ms,
                    max_rows=self._settings.sql_max_limit,
                )
                row_counts.append(res.row_count)
                last_error = None
                observations.append(
                    {
                        "sql": safe_sql,
                        "columns": res.columns,
                        "row_count": res.row_count,
                        "truncated": res.truncated,
                        "rows": res.rows[:40],
                    }
                )
            except DatabaseExecutionError as exc:
                last_error = f"PostgreSQL execution error: {exc}"
                observations.append({"sql": safe_sql, "error": last_error})

        fallback = (
            "I couldn't verify the complete details from our records right now. "
            "Let me connect you with a human team member who can help."
        )
        await self._memory.append_exchange(
            session_id,
            db_fp,
            message,
            fallback,
            resolved_intent=standalone_question,
        )
        return AgentResponse(
            answer=fallback,
            handoff=True,
            sql_queries=executed_sqls,
            row_counts=row_counts,
            standalone_question=standalone_question,
            error=last_error,
        )
