"""FastAPI entrypoint matching the Ekam AI Build Sprint API contract."""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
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

_MD_BOLD_ITALIC_RE = re.compile(r"(\*\*|__|\*|_|`)")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
_WHITESPACE_RE = re.compile(r"\n{3,}")


def to_plain_text(text: str, max_chars: int = 1000) -> str:
    """Strip markdown formatting and enforce the 1,000-character plain-text limit."""
    cleaned = _MD_HEADING_RE.sub("", text or "")
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = _MD_BOLD_ITALIC_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub("\n\n", cleaned).strip()
    if not cleaned:
        cleaned = "A team member will be happy to assist you shortly."
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:")
    if not clipped:
        clipped = cleaned[: max_chars - 3]
    return clipped + "..."


class ConnectRequest(BaseModel):
    """Request body for POST /connect."""

    db_url: str = Field(..., min_length=1)


class ConnectResponse(BaseModel):
    """Response body for POST /connect."""

    source_id: str


class ChatRequest(BaseModel):
    """Request body for POST /chat."""

    source_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    """Response body for POST /chat."""

    answer: str
    handoff: bool


class SourceRegistry:
    """In-memory thread/async-safe registry mapping source_id to db_url."""

    def __init__(self) -> None:
        self._sources: dict[str, str] = {}
        self._lock = asyncio.Lock()

    async def register(self, db_url: str) -> str:
        source_id = f"src_{uuid.uuid4().hex[:12]}"
        async with self._lock:
            self._sources[source_id] = db_url
        return source_id

    async def get(self, source_id: str) -> str | None:
        async with self._lock:
            return self._sources.get(source_id)


class AppState:
    """Holds shared application singletons."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.registry = SourceRegistry()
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
        self._agent_lock = asyncio.Lock()

    async def get_agent(self) -> SupportAgent:
        async with self._agent_lock:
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
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.container = state
    ui_path = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(ui_path.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/connect", response_model=ConnectResponse)
    async def connect(payload: ConnectRequest) -> ConnectResponse:
        db_url = payload.db_url.strip()
        try:
            await asyncio.wait_for(
                state.introspector.get_schema(db_url, force_refresh=True),
                timeout=50.0,
            )
        except Exception as exc:
            logger.warning("Database connection/introspection failed during /connect: %s", type(exc).__name__)
            raise HTTPException(
                status_code=400,
                detail="Failed to connect or introspect the PostgreSQL database.",
            ) from exc

        source_id = await state.registry.register(db_url)
        return ConnectResponse(source_id=source_id)

    @app.post("/demo/connect", response_model=ConnectResponse)
    async def demo_connect() -> ConnectResponse:
        db_url = cfg.database_url.strip()
        if not db_url:
            raise HTTPException(status_code=404, detail="No default DATABASE_URL configured.")
        try:
            await asyncio.wait_for(
                state.introspector.get_schema(db_url),
                timeout=50.0,
            )
        except Exception as exc:
            logger.warning("Demo DB connection failed during /demo/connect: %s", type(exc).__name__)
            raise HTTPException(
                status_code=400,
                detail="Failed to connect to the configured DATABASE_URL.",
            ) from exc

        source_id = await state.registry.register(db_url)
        return ConnectResponse(source_id=source_id)

    @app.post("/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest) -> ChatResponse:
        db_url = await state.registry.get(payload.source_id)
        if not db_url:
            raise HTTPException(status_code=404, detail="Unknown source_id.")

        try:
            agent = await state.get_agent()
            result = await asyncio.wait_for(
                agent.answer_message(
                    db_url=db_url,
                    message=payload.message,
                    session_id=f"{payload.source_id}:{payload.session_id}",
                ),
                timeout=cfg.chat_timeout_seconds,
            )
            return ChatResponse(
                answer=to_plain_text(result.answer, max_chars=1000),
                handoff=bool(result.handoff),
            )
        except asyncio.TimeoutError:
            logger.warning("Chat request timed out; falling back to human handoff.")
            return ChatResponse(
                answer="This is taking longer than expected. Let me connect you with a human team member who can help right away.",
                handoff=True,
            )
        except Exception as exc:
            logger.warning("Unexpected chat error (%s); handing off.", type(exc).__name__)
            return ChatResponse(
                answer="I couldn't complete this request right now. Let me connect you with a human team member to assist you.",
                handoff=True,
            )

    return app


app = create_app()
