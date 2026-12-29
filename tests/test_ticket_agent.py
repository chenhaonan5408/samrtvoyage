"""票务 MCP 客户端、LangChain Agent 与 A2A 服务端的离线单元测试。"""

from __future__ import annotations

import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from config import Config
from ticket_agent import agent as agent_module
from ticket_agent.a2a_server import build_app
from ticket_agent.agent import (
    TicketAgentRuntime,
    TicketAgentUnavailableError,
    create_ticket_chat_model,
)
from ticket_agent.mcp_client import TicketMCPClient, TicketMCPClientError
from ticket_agent.prompt import build_ticket_system_prompt


class _FakeAdapter:
    def __init__(self, tools=None, error: Exception | None = None) -> None:
        self.tools = list(tools or [])
        self.error = error
        self.calls: list[str] = []

    async def get_tools(self, *, server_name: str):
        self.calls.append(server_name)
        if self.error is not None:
            raise self.error
        return list(self.tools)


class _FakeMCPClient:
    def __init__(self) -> None:
        self.calls = 0

    async def get_tools(self):
        self.calls += 1
        return [
            SimpleNamespace(name="query_tickets"),
            SimpleNamespace(name="book_ticket"),
        ]


class _FakeAgent:
    def __init__(self) -> None:
        self.calls: list[tuple[dict, dict]] = []

    async def ainvoke(self, payload: dict, config: dict):
        self.calls.append((payload, config))
        return {"messages": [AIMessage(content="  已为你找到符合条件的票。  ")]}


class _DummyRuntime:
    async def ainvoke(self, query: str, context_id: str) -> str:
        return "ok"


def test_ticket_prompt_injects_dates_and_booking_rules() -> None:
    prompt = build_ticket_system_prompt(date(2026, 12, 29))

    assert "今天：2026-12-29（星期二，时区：Asia/Shanghai）" in prompt
    assert "昨天：2026-12-28" in prompt
    assert "明天：2026-12-30" in prompt
    assert "后天：2026-12-31" in prompt
    assert "先反问缺少的那个城市" in prompt
    assert "query_tickets" in prompt and "book_ticket" in prompt
    assert "只有用户明确回复同意预订后才调用" in prompt
    assert "不要编造车次" in prompt


def test_ticket_mcp_client_caches_discovered_tools() -> None:
    tools = [
        SimpleNamespace(name="query_tickets"),
        SimpleNamespace(name="book_ticket"),
    ]
    adapter = _FakeAdapter(tools)
    client = TicketMCPClient(adapter_client=adapter)

    first = asyncio.run(client.get_tools())
    second = asyncio.run(client.get_tools())

    assert first == tools
    assert second == tools
    assert adapter.calls == ["ticket"]


def test_ticket_missing_book_tool_is_not_cached() -> None:
    adapter = _FakeAdapter([SimpleNamespace(name="query_tickets")])
    client = TicketMCPClient(adapter_client=adapter)

    for _ in range(2):
        with pytest.raises(TicketMCPClientError, match="book_ticket"):
            asyncio.run(client.get_tools())

    assert len(adapter.calls) == 2


def test_ticket_mcp_connection_failure_can_retry_later() -> None:
    adapter = _FakeAdapter(
        [
            SimpleNamespace(name="query_tickets"),
            SimpleNamespace(name="book_ticket"),
        ],
        error=ConnectionError("offline"),
    )
    client = TicketMCPClient(adapter_client=adapter)

    with pytest.raises(TicketMCPClientError, match="无法连接票务 MCP"):
        asyncio.run(client.get_tools())

    adapter.error = None
    tools = asyncio.run(client.get_tools())
    assert [tool.name for tool in tools] == ["query_tickets", "book_ticket"]
    assert len(adapter.calls) == 2


def test_ticket_runtime_uses_a2a_context_as_langgraph_thread(monkeypatch) -> None:
    fake_agent = _FakeAgent()
    mcp_client = _FakeMCPClient()
    created_models = []

    def fake_build(model, tools, checkpointer):
        assert [tool.name for tool in tools] == ["query_tickets", "book_ticket"]
        assert checkpointer is not None
        return fake_agent

    monkeypatch.setattr(agent_module, "build_ticket_agent", fake_build)
    runtime = TicketAgentRuntime(
        mcp_client=mcp_client,
        model_factory=lambda conf: created_models.append(conf) or object(),
    )

    answer = asyncio.run(runtime.ainvoke("  明天北京到成都的高铁票 ", "ctx-ticket"))

    assert answer == "已为你找到符合条件的票。"
    assert len(created_models) == 1
    assert mcp_client.calls == 1
    payload, config = fake_agent.calls[0]
    assert payload == {
        "messages": [{"role": "user", "content": "明天北京到成都的高铁票"}]
    }
    assert config["configurable"]["thread_id"] == "ctx-ticket"


def test_ticket_runtime_rejects_empty_question_without_starting_agent() -> None:
    runtime = TicketAgentRuntime(mcp_client=_FakeMCPClient())

    answer = asyncio.run(runtime.ainvoke("   ", "ctx-ticket"))

    assert "明天北京到成都的高铁票" in answer
    assert runtime._agent is None


def test_ticket_missing_llm_api_key_is_reported_clearly() -> None:
    config = Config()
    config.api_key = None
    runtime = TicketAgentRuntime(
        mcp_client=_FakeMCPClient(),
        config=config,
        model_factory=create_ticket_chat_model,
    )

    with pytest.raises(TicketAgentUnavailableError, match="DASHSCOPE_API_KEY"):
        asyncio.run(runtime.ainvoke("北京到成都的高铁票", "ctx-ticket"))


def test_ticket_a2a_app_health_and_agent_card() -> None:
    app = build_app(runtime=_DummyRuntime(), public_url="http://example.test")

    with TestClient(app) as client:
        health = client.get("/health")
        card = client.get("/.well-known/agent-card.json")

    assert health.status_code == 200
    assert health.json()["service"] == "smartvoyage-ticket-a2a"
    assert health.json()["rpc_url"] == "http://example.test/a2a/jsonrpc"
    assert card.status_code == 200
    body = card.json()
    assert body["name"] == "SmartVoyage Ticket Agent"
    assert body["provider"]["url"] == "http://example.test"
    assert body["supportedInterfaces"] == [
        {
            "url": "http://example.test/a2a/jsonrpc",
            "protocolBinding": "JSONRPC",
            "protocolVersion": "1.0",
        }
    ]
    assert body["skills"][0]["id"] == "ticket_booking"
