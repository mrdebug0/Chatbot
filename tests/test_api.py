"""API contract tests for POST /connect and POST /chat."""

import time
from fastapi.testclient import TestClient

from app.agent import AgentResponse
from app.config import Settings
from app.db import dsn_fingerprint
from app.main import create_app, to_plain_text
from app.schema import ColumnInfo, DatabaseSchema, TableInfo


class _FakeIntrospector:
    async def get_schema(self, dsn: str, *, force_refresh: bool = False):
        del force_refresh
        return DatabaseSchema(
            fingerprint=dsn_fingerprint(dsn),
            tables=[
                TableInfo(
                    schema_name="public",
                    table_name="items",
                    table_type="BASE TABLE",
                    approx_rows=1,
                    columns=[
                        ColumnInfo(name="id", data_type="integer", udt_name="int4", is_nullable=False, is_primary_key=True)
                    ],
                )
            ],
            foreign_keys=[],
            introspected_at=time.monotonic(),
        )


class _FakeAgent:
    def __init__(self, reply: str, handoff: bool = False):
        self.reply = reply
        self.handoff = handoff

    async def answer_message(self, *, db_url: str, message: str, session_id: str | None = None):
        del db_url, message, session_id
        return AgentResponse(answer=self.reply, handoff=self.handoff)


def test_to_plain_text_strips_markdown_and_caps_1000():
    raw = "## Price Info\n- **Sofa**: `Rs 10,000`\n" + ("word " * 300)
    cleaned = to_plain_text(raw, max_chars=1000)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "##" not in cleaned
    assert len(cleaned) <= 1000


def test_connect_and_chat_contract():
    app = create_app(Settings(gemini_api_key="dummy"))
    app.state.container.introspector = _FakeIntrospector()
    app.state.container._agent = _FakeAgent("**Aurelia Sofa**: Rs 71,459", handoff=False)

    with TestClient(app) as client:
        conn = client.post("/connect", json={"db_url": "postgresql://user:pass@localhost:5432/shop"})
        assert conn.status_code == 200
        conn_body = conn.json()
        assert list(conn_body.keys()) == ["source_id"]
        source_id = conn_body["source_id"]
        assert isinstance(source_id, str) and len(source_id) > 0

        chat = client.post(
            "/chat",
            json={"source_id": source_id, "session_id": "s01", "message": "Price of Aurelia sofa?"},
        )
        assert chat.status_code == 200
        chat_body = chat.json()
        assert set(chat_body.keys()) == {"answer", "handoff"}
        assert chat_body["handoff"] is False
        assert "**" not in chat_body["answer"]
        assert "71,459" in chat_body["answer"]


def test_ui_root_serves_html():
    app = create_app(Settings(_env_file=None, gemini_api_key="dummy"))
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "LedgerX" in resp.text or "Support" in resp.text


def test_demo_connect_uses_env_without_exposing_url():
    app = create_app(
        Settings(_env_file=None, gemini_api_key="dummy", database_url="postgresql://u:secret@localhost:5432/db")
    )
    app.state.container.introspector = _FakeIntrospector()
    with TestClient(app) as client:
        resp = client.post("/demo/connect")
        assert resp.status_code == 200
        body = resp.json()
        assert list(body.keys()) == ["source_id"]
        assert "secret" not in resp.text


def test_demo_connect_returns_404_when_unconfigured():
    app = create_app(Settings(_env_file=None, gemini_api_key="dummy", database_url=""))
    with TestClient(app) as client:
        resp = client.post("/demo/connect")
        assert resp.status_code == 404


def test_chat_unknown_source_returns_404():
    app = create_app(Settings(gemini_api_key="dummy"))
    with TestClient(app) as client:
        resp = client.post(
            "/chat",
            json={"source_id": "nonexistent", "session_id": "s01", "message": "hello"},
        )
        assert resp.status_code == 404
