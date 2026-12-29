"""出行 MCP 客户端、LangChain 旅行 Agent 与 A2A 服务端的离线单元测试。"""

from __future__ import annotations

import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from config import Config
from travel_agent import agent as agent_module
from travel_agent.a2a_server import build_app
from travel_agent.agent import (
    TravelAgentRuntime,
    TravelAgentUnavailableError,
    create_travel_chat_model,
)
from travel_agent.mcp_client import TravelMCPClient, TravelMCPClientError
from travel_agent.prompt import build_travel_system_prompt

TRAVEL_TOOL_NAMES = (
    "query_car_rentals",
    "query_insurances",
    "query_tour_groups",
    "book_car_rental",
    "enroll_tour_group",
    "purchase_insurance",
)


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
        return [SimpleNamespace(name=name) for name in TRAVEL_TOOL_NAMES]


class _FakeAgent:
    def __init__(self) -> None:
        self.calls: list[tuple[dict, dict]] = []

    async def ainvoke(self, payload: dict, config: dict):
        self.calls.append((payload, config))
        return {"messages": [AIMessage(content="  已为你找到合适的出行方案。  ")]}


class _DummyRuntime:
    async def ainvoke(self, query: str, context_id: str) -> str:
        return "ok"


def test_travel_prompt_injects_dates_and_tool_boundaries() -> None:
    prompt = build_travel_system_prompt(date(2026, 12, 29))

    assert "今天：2026-12-29（星期二，时区：Asia/Shanghai）" in prompt
    assert "昨天：2026-12-28" in prompt
    assert "明天：2026-12-30" in prompt
    assert "后天：2026-12-31" in prompt
    for tool_name in TRAVEL_TOOL_NAMES:
        assert tool_name in prompt
    assert (
        "开始查询前至少要拿到取车城市 pickup_city 和取车日期 pickup_date"
        in prompt
    )
    assert "只有旅游团使用 query_tour_groups 做 Milvus 语义检索" in prompt
    assert "不要把 query 简化成只有几个关键词" in prompt
    assert "simulated=true" in prompt
    assert "没有扣库存、没有写订单、没有收款" in prompt


def test_travel_mcp_client_caches_six_discovered_tools() -> None:
    tools = [SimpleNamespace(name=name) for name in TRAVEL_TOOL_NAMES]
    adapter = _FakeAdapter(tools)
    client = TravelMCPClient(adapter_client=adapter)

    first = asyncio.run(client.get_tools())
    second = asyncio.run(client.get_tools())

    assert [tool.name for tool in first] == list(TRAVEL_TOOL_NAMES)
    assert second == first
    assert adapter.calls == ["travel"]


def test_travel_missing_required_tool_is_not_cached() -> None:
    adapter = _FakeAdapter(
        [SimpleNamespace(name=name) for name in TRAVEL_TOOL_NAMES[:-1]]
    )
    client = TravelMCPClient(adapter_client=adapter)

    for _ in range(2):
        with pytest.raises(TravelMCPClientError, match="purchase_insurance"):
            asyncio.run(client.get_tools())

    assert len(adapter.calls) == 2


def test_travel_mcp_connection_failure_can_retry_later() -> None:
    adapter = _FakeAdapter(
        [SimpleNamespace(name=name) for name in TRAVEL_TOOL_NAMES],
        error=ConnectionError("offline"),
    )
    client = TravelMCPClient(adapter_client=adapter)

    with pytest.raises(TravelMCPClientError, match="无法连接出行 MCP"):
        asyncio.run(client.get_tools())

    adapter.error = None
    tools = asyncio.run(client.get_tools())
    assert [tool.name for tool in tools] == list(TRAVEL_TOOL_NAMES)
    assert len(adapter.calls) == 2


def test_travel_runtime_uses_a2a_context_as_langgraph_thread(monkeypatch) -> None:
    fake_agent = _FakeAgent()
    mcp_client = _FakeMCPClient()
    created_models = []

    def fake_build(model, tools, checkpointer):
        assert [tool.name for tool in tools] == list(TRAVEL_TOOL_NAMES)
        assert checkpointer is not None
        return fake_agent

    monkeypatch.setattr(agent_module, "build_travel_agent", fake_build)
    runtime = TravelAgentRuntime(
        mcp_client=mcp_client,
        model_factory=lambda conf: created_models.append(conf) or object(),
    )

    answer = asyncio.run(
        runtime.ainvoke("  后天在成都租一辆自动挡 SUV ", "ctx-travel")
    )

    assert answer == "已为你找到合适的出行方案。"
    assert len(created_models) == 1
    assert mcp_client.calls == 1
    payload, config = fake_agent.calls[0]
    assert payload == {
        "messages": [
            {"role": "user", "content": "后天在成都租一辆自动挡 SUV"}
        ]
    }
    assert config["configurable"]["thread_id"] == "ctx-travel"


def test_travel_runtime_rejects_empty_question_without_starting_agent() -> None:
    runtime = TravelAgentRuntime(mcp_client=_FakeMCPClient())

    answer = asyncio.run(runtime.ainvoke("   ", "ctx-travel"))

    assert "自动挡 SUV" in answer
    assert runtime._agent is None


def test_travel_missing_llm_api_key_is_reported_clearly() -> None:
    config = Config()
    config.api_key = None
    runtime = TravelAgentRuntime(
        mcp_client=_FakeMCPClient(),
        config=config,
        model_factory=create_travel_chat_model,
    )

    with pytest.raises(TravelAgentUnavailableError, match="DASHSCOPE_API_KEY"):
        asyncio.run(runtime.ainvoke("在成都租车", "ctx-travel"))


def test_travel_a2a_app_health_and_agent_card() -> None:
    app = build_app(runtime=_DummyRuntime(), public_url="http://example.test")

    with TestClient(app) as client:
        health = client.get("/health")
        card = client.get("/.well-known/agent-card.json")

    assert health.status_code == 200
    assert health.json()["service"] == "smartvoyage-travel-a2a"
    assert health.json()["rpc_url"] == "http://example.test/a2a/jsonrpc"
    assert card.status_code == 200
    body = card.json()
    assert body["name"] == "SmartVoyage Travel Agent"
    assert body["provider"]["url"] == "http://example.test"
    assert body["supportedInterfaces"] == [
        {
            "url": "http://example.test/a2a/jsonrpc",
            "protocolBinding": "JSONRPC",
            "protocolVersion": "1.0",
        }
    ]
    assert [skill["id"] for skill in body["skills"]] == [
        "car_rental",
        "travel_insurance",
        "tour_group",
    ]
