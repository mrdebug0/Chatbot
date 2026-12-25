"""FastAPI entrypoint for the universal database customer-support chatbot."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.agent import SupportAgent
from app.config import Settings, get_settings
from app.db import DatabaseManager, get_db_manager
from app.llm import LLMClient, build_llm_client
from app.memory import ConversationMemory
from app.schema import SchemaIntrospector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    """Flexible chat request payload (to be aligned with Kickoff Brief API spec)."""

    message: str = Field(..., min_length=1, description="Customer message text.")
    db_url: str | None = Field(
        default=None,
        description="PostgreSQL connection string for the target business database.",
    )
    session_id: str | None = Field(
        default=None,
        description="Optional conversation/session identifier for multi-turn follow-ups.",
    )


class ChatResponse(BaseModel):
    """Chat response payload."""

    answer: str
    handoff: bool
    session_id: str | None = None
    debug: dict[str, Any] | None = None


class AppState:
    """Holds shared application singletons."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db_manager: DatabaseManager = get_db_manager()
        self.introspector = SchemaIntrospector(
            self.db_manager,
            ttl_seconds=settings.schema_cache_ttl_seconds,
        )
        self.memory = ConversationMemory(
            ttl_seconds=settings.session_ttl_seconds,
            max_turns=settings.session_max_turns,
        )
        self._llm_client: LLMClient | None = None
        self._agent: SupportAgent | None = None

    def get_agent(self) -> SupportAgent:
        if self._agent is None:
            if self._llm_client is None:
                self._llm_client = build_llm_client(self.settings)
            self._agent = SupportAgent(
                settings=self.settings,
                db_manager=self.db_manager,
                introspector=self.introspector,
                llm_client=self._llm_client,
                memory=self.memory,
            )
        return self._agent


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory."""
    cfg = settings or get_settings()
    state = AppState(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await state.db_manager.close_all()

    app = FastAPI(
        title="Universal DB Support Chatbot",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.container = state

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest) -> ChatResponse:
        db_url = (payload.db_url or cfg.database_url).strip()
        if not db_url:
            raise HTTPException(
                status_code=400,
                detail="db_url is required (no default DATABASE_URL configured).",
            )
        agent = state.get_agent()
        result = await agent.answer_message(
            db_url=db_url,
            message=payload.message,
            session_id=payload.session_id,
        )
        return ChatResponse(
            answer=result.answer,
            handoff=result.handoff,
            session_id=payload.session_id,
            debug={
                "standalone_question": result.standalone_question,
                "sql_queries": result.sql_queries,
                "row_counts": result.row_counts,
                "error": result.error,
            },
        )

    return app


app = create_app()
