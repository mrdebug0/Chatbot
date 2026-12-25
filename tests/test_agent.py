"""Unit tests for SupportAgent orchestration, retries, memory, and handoff."""

import asyncio
import time
from typing import TypeVar

from pydantic import BaseModel

from app.agent import GroundedAnswer, SQLPlan, SQLRepair, SupportAgent
from app.config import Settings
from app.db import DatabaseExecutionError, QueryResult, dsn_fingerprint
from app.memory import ConversationMemory
from app.schema import ColumnInfo, DatabaseSchema, TableInfo

T = TypeVar("T", bound=BaseModel)


class FakeDBManager:
    def __init__(self, responses):
        self.responses = list(responses)
        self.executed_sqls: list[str] = []

    async def execute_readonly(self, dsn: str, sql: str, *, timeout_ms: int = 5000, max_rows: int = 200):
        del dsn, timeout_ms, max_rows
        self.executed_sqls.append(sql)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeIntrospector:
    def __init__(self, schema: DatabaseSchema):
        self.schema = schema

    async def get_schema(self, dsn: str, *, force_refresh: bool = False):
        del dsn, force_refresh
        return self.schema


class FakeLLMClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts: list[str] = []

    async def generate_structured(
        self,
        *,
        system_instruction: str,
        prompt: str,
        response_model: type[T],
        model_override: str | None = None,
        thinking_level: str = "low",
    ) -> T:
        del system_instruction, response_model, model_override, thinking_level
        self.prompts.append(prompt)
        return self.outputs.pop(0)


def _sample_schema() -> DatabaseSchema:
    return DatabaseSchema(
        fingerprint=dsn_fingerprint("postgresql://localhost/test"),
        tables=[
            TableInfo(
                schema_name="public",
                table_name="products",
                table_type="BASE TABLE",
                approx_rows=10,
                columns=[
                    ColumnInfo(name="id", data_type="integer", udt_name="int4", is_nullable=False, is_primary_key=True),
                    ColumnInfo(name="name", data_type="text", udt_name="text", is_nullable=False),
                    ColumnInfo(name="color", data_type="text", udt_name="text", is_nullable=True, distinct_values=["blue", "walnut"]),
                    ColumnInfo(name="price", data_type="integer", udt_name="int4", is_nullable=False),
                    ColumnInfo(name="stock", data_type="integer", udt_name="int4", is_nullable=False),
                ],
            )
        ],
        foreign_keys=[],
        introspected_at=time.monotonic(),
    )


def test_agent_retries_failed_sql_and_answers_from_db():
    settings = Settings(gemini_api_key="test-key", max_sql_retries=2)
    db = FakeDBManager(
        [
            DatabaseExecutionError('column "cost" does not exist'),
            QueryResult(
                columns=["name", "price", "stock"],
                rows=[{"name": "Cloud Sofa", "price": 19999, "stock": 4}],
                row_count=1,
                truncated=False,
            ),
        ]
    )
    llm = FakeLLMClient(
        [
            SQLPlan(
                standalone_question="What is the price of the blue sofa?",
                action="query_db",
                sql="SELECT name, cost FROM products WHERE color ILIKE '%blue%'",
            ),
            SQLRepair(
                can_retry=True,
                sql="SELECT name, price, stock FROM products WHERE color ILIKE '%blue%'",
            ),
            GroundedAnswer(
                needs_human_handoff=False,
                answer="The Cloud Sofa in blue is priced at 19999 and 4 are in stock.",
            ),
        ]
    )
    memory = ConversationMemory()
    agent = SupportAgent(settings, db, FakeIntrospector(_sample_schema()), llm, memory)

    res = asyncio.run(
        agent.answer_message(
            db_url="postgresql://localhost/test",
            message="blue sofa kitne ka hai?",
            session_id="s1",
        )
    )

    assert res.handoff is False
    assert "19999" in res.answer
    assert len(res.sql_queries) == 2


def test_agent_handoff_when_not_in_schema():
    settings = Settings(gemini_api_key="test-key")
    db = FakeDBManager([])
    llm = FakeLLMClient(
        [
            SQLPlan(
                standalone_question="What is your return policy?",
                action="handoff",
                reply_if_no_query="I don't have store policy details in our records. Connecting you to a human agent.",
            )
        ]
    )
    agent = SupportAgent(settings, db, FakeIntrospector(_sample_schema()), llm, ConversationMemory())

    res = asyncio.run(
        agent.answer_message(
            db_url="postgresql://localhost/test",
            message="What is your 30-day return policy?",
            session_id="s2",
        )
    )

    assert res.handoff is True
    assert db.executed_sqls == []


def test_agent_passes_conversation_history_for_followup():
    settings = Settings(gemini_api_key="test-key")
    db = FakeDBManager(
        [
            QueryResult(
                columns=["name", "color", "price"],
                rows=[{"name": "Cloud Sofa", "color": "walnut", "price": 18500}],
                row_count=1,
                truncated=False,
            ),
            QueryResult(
                columns=["name", "color", "price"],
                rows=[{"name": "Cloud Sofa", "color": "blue", "price": 19999}],
                row_count=1,
                truncated=False,
            ),
        ]
    )
    llm = FakeLLMClient(
        [
            SQLPlan(
                standalone_question="Do you have sofas?",
                action="query_db",
                sql="SELECT name, color, price FROM products WHERE name ILIKE '%sofa%'",
            ),
            GroundedAnswer(needs_human_handoff=False, answer="Yes, Cloud Sofa in walnut is 18500."),
            SQLPlan(
                standalone_question="Do you have the sofa in blue?",
                action="query_db",
                sql="SELECT name, color, price FROM products WHERE name ILIKE '%sofa%' AND color ILIKE '%blue%'",
            ),
            GroundedAnswer(needs_human_handoff=False, answer="Yes, Cloud Sofa in blue is 19999."),
        ]
    )
    memory = ConversationMemory()
    agent = SupportAgent(settings, db, FakeIntrospector(_sample_schema()), llm, memory)

    asyncio.run(agent.answer_message(db_url="postgresql://localhost/test", message="sofas?", session_id="s3"))
    res2 = asyncio.run(agent.answer_message(db_url="postgresql://localhost/test", message="and in blue?", session_id="s3"))

    assert res2.handoff is False
    assert "19999" in res2.answer
    assert "sofas?" in llm.prompts[2]
