"""天气 MCP 客户端、LangChain Agent 与 A2A 服务端的离线单元测试。"""

from __future__ import annotations

import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from config import Config
from weather_agent import agent as agent_module
from weather_agent.a2a_server import build_app
from weather_agent.agent import (
    WeatherAgentRuntime,
    WeatherAgentUnavailableError,
    create_weather_chat_model,
)
from weather_agent.mcp_client import WeatherMCPClient, WeatherMCPClientError
from weather_agent.prompt import build_weather_system_prompt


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
        return [SimpleNamespace(name="query_weather")]


class _FakeAgent:
    def __init__(self) -> None:
        self.calls: list[tuple[dict, dict]] = []

    async def ainvoke(self, payload: dict, config: dict):
        self.calls.append((payload, config))
        return {"messages": [AIMessage(content="  明天北京多云。  ")]}


class _DummyRuntime:
    async def ainvoke(self, query: str, context_id: str) -> str:
        return "ok"


def test_prompt_injects_today_and_relative_dates() -> None:
    prompt = build_weather_system_prompt(
        date(2026, 12, 29),
        supported_cities=["北京", "成都"],
        popular_cities=["北京", "成都"],
        timezone="Asia/Shanghai",
    )

    assert "今天：2026-12-29（星期二，时区：Asia/Shanghai）" in prompt
    assert "昨天：2026-12-28" in prompt
    assert "明天：2026-12-30" in prompt
    assert "后天：2026-12-31" in prompt
    assert "当前可查询城市：北京、成都；热门城市：北京、成都。" in prompt
    assert "先反问" in prompt
    assert "不要编造" in prompt


def test_mcp_client_caches_discovered_tools() -> None:
    tool = SimpleNamespace(name="query_weather")
    adapter = _FakeAdapter([tool])
    client = WeatherMCPClient(adapter_client=adapter)

    first = asyncio.run(client.get_tools())
    second = asyncio.run(client.get_tools())

    assert first == [tool]
    assert second == [tool]
    assert adapter.calls == ["weather"]


def test_missing_query_weather_tool_is_not_cached() -> None:
    adapter = _FakeAdapter([SimpleNamespace(name="another_tool")])
    client = WeatherMCPClient(adapter_client=adapter)

    for _ in range(2):
        with pytest.raises(WeatherMCPClientError, match="query_weather"):
            asyncio.run(client.get_tools())

    assert len(adapter.calls) == 2


def test_mcp_connection_failure_can_retry_later() -> None:
    adapter = _FakeAdapter(
        [SimpleNamespace(name="query_weather")], error=ConnectionError("offline")
    )
    client = WeatherMCPClient(adapter_client=adapter)

    with pytest.raises(WeatherMCPClientError, match="无法连接天气 MCP"):
        asyncio.run(client.get_tools())

    adapter.error = None
    tools = asyncio.run(client.get_tools())
    assert [tool.name for tool in tools] == ["query_weather"]
    assert len(adapter.calls) == 2


def test_runtime_uses_a2a_context_as_langgraph_thread(monkeypatch) -> None:
    fake_agent = _FakeAgent()
    mcp_client = _FakeMCPClient()
    created_models = []

    def fake_build(model, tools, checkpointer, *, supported_cities=None):
        assert [tool.name for tool in tools] == ["query_weather"]
        assert supported_cities == ["北京", "成都"]
        return fake_agent

    monkeypatch.setattr(agent_module, "build_weather_agent", fake_build)
    runtime = WeatherAgentRuntime(
        mcp_client=mcp_client,
        model_factory=lambda conf: created_models.append(conf) or object(),
    )

    answer = asyncio.run(runtime.ainvoke("  明天北京天气怎么样？ ", "ctx-001"))

    assert answer == "明天北京多云。"
    assert len(created_models) == 1
    assert mcp_client.calls == 1
    payload, config = fake_agent.calls[0]
    assert payload == {"messages": [{"role": "user", "content": "明天北京天气怎么样？"}]}
    assert config["configurable"]["thread_id"] == "ctx-001"


def test_runtime_rejects_empty_question_without_starting_agent() -> None:
    runtime = WeatherAgentRuntime(mcp_client=_FakeMCPClient())

    answer = asyncio.run(runtime.ainvoke("   ", "ctx-001"))

    assert "明天北京天气怎么样" in answer
    assert runtime._agent is None


def test_missing_llm_api_key_is_reported_clearly(monkeypatch) -> None:
    config = Config()
    config.api_key = None
    runtime = WeatherAgentRuntime(
        mcp_client=_FakeMCPClient(),
        config=config,
        model_factory=create_weather_chat_model,
    )

    with pytest.raises(WeatherAgentUnavailableError, match="DASHSCOPE_API_KEY"):
        asyncio.run(runtime.ainvoke("北京明天天气怎么样？", "ctx-001"))


def test_a2a_app_health_and_agent_card() -> None:
    app = build_app(runtime=_DummyRuntime(), public_url="http://example.test")

    with TestClient(app) as client:
        health = client.get("/health")
        card = client.get("/.well-known/agent-card.json")

    assert health.status_code == 200
    assert health.json()["rpc_url"] == "http://example.test/a2a/jsonrpc"
    assert card.status_code == 200
    body = card.json()
    assert body["name"] == "SmartVoyage Weather Agent"
    assert body["provider"]["url"] == "http://example.test"
    assert body["supportedInterfaces"] == [
        {
            "url": "http://example.test/a2a/jsonrpc",
            "protocolBinding": "JSONRPC",
            "protocolVersion": "1.0",
        }
    ]
    assert body["skills"][0]["id"] == "weather_query"
