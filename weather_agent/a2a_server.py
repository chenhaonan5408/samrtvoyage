"""SmartVoyage 天气查询 A2A 服务端（A2A SDK 1.4.1 / 协议 1.0）。"""

from __future__ import annotations

import logging
import os

import uvicorn
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks.inmemory_task_store import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentProvider,
    AgentSkill,
)
from fastapi import FastAPI

from weather_agent.a2a_executor import WeatherAgentExecutor
from weather_agent.agent import WeatherAgentRuntime

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 9999
A2A_RPC_PATH = "/a2a/jsonrpc"


def build_agent_card(
    public_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
) -> AgentCard:
    """构造 Agent Card；public_url 是外部调用方访问本服务的地址。"""

    base_url = public_url.rstrip("/")
    rpc_url = f"{base_url}{A2A_RPC_PATH}"
    return AgentCard(
        name="SmartVoyage Weather Agent",
        description=(
            "面向旅行出行的天气查询助手。通过天气 MCP 获取北京、成都等已配置城市的"
            "逐日天气预报，可理解今天、明天、昨天等相对日期并主动询问缺少的城市。"
        ),
        provider=AgentProvider(organization="SmartVoyage", url=base_url),
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                protocol_binding="JSONRPC",
                protocol_version="1.0",
                url=rpc_url,
            )
        ],
        capabilities=AgentCapabilities(
            streaming=True,
            push_notifications=False,
        ),
        default_input_modes=["text"],
        default_output_modes=["text"],
        skills=[
            AgentSkill(
                id="weather_query",
                name="旅行天气查询",
                description=(
                    "查询指定城市的逐日天气预报，理解明天、昨天等相对日期；"
                    "缺少城市时会先反问或按用户要求推荐热门城市。"
                ),
                tags=["weather", "travel", "forecast", "天气"],
                examples=[
                    "明天北京天气怎么样？",
                    "成都未来三天会下雨吗？",
                    "推荐几个热门城市的天气",
                ],
                input_modes=["text"],
                output_modes=["text"],
            )
        ],
    )


def build_app(
    runtime: WeatherAgentRuntime | None = None,
    *,
    public_url: str | None = None,
) -> FastAPI:
    """构造可测试 / 可直接交给 uvicorn 的 A2A FastAPI 应用。"""

    runtime = runtime or WeatherAgentRuntime()
    host = os.getenv("WEATHER_AGENT_HOST", DEFAULT_HOST)
    port = os.getenv("WEATHER_AGENT_PORT", str(DEFAULT_PORT))
    # 监听 0.0.0.0 / :: 时，对外卡片仍应给出本机可访问地址，而不是不可连接的监听地址。
    advertised_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    base_url = (
        public_url
        or os.getenv("WEATHER_AGENT_PUBLIC_URL")
        or f"http://{advertised_host}:{port}"
    ).rstrip("/")
    agent_card = build_agent_card(base_url)
    request_handler = DefaultRequestHandler(
        agent_executor=WeatherAgentExecutor(runtime),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )

    app = FastAPI(
        title="SmartVoyage Weather A2A Agent",
        description="LangChain 天气 Agent 的 A2A 1.0 JSON-RPC 服务端",
        version="1.0.0",
    )
    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(agent_card),
        jsonrpc_routes=create_jsonrpc_routes(
            request_handler=request_handler,
            rpc_url=A2A_RPC_PATH,
            enable_v0_3_compat=True,
        ),
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        """返回服务自身健康状态、Agent Card 和 JSON-RPC 地址。

        该检查不访问 LLM / MCP，因此依赖暂时不可用时仍可诊断服务端口本身。
        """

        return {
            "status": "ok",
            "service": "smartvoyage-weather-a2a",
            "agent_card": f"{base_url}/.well-known/agent-card.json",
            "rpc_url": f"{base_url}{A2A_RPC_PATH}",
        }

    return app


def main() -> None:
    """读取监听环境变量、配置日志并启动 uvicorn A2A 服务。"""

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    host = os.getenv("WEATHER_AGENT_HOST", DEFAULT_HOST)
    port = int(os.getenv("WEATHER_AGENT_PORT", str(DEFAULT_PORT)))
    app = build_app()
    logger.info(
        "Starting SmartVoyage Weather A2A server on http://%s:%s "
        "(MCP: %s; card: /.well-known/agent-card.json; JSON-RPC: %s)",
        host,
        port,
        os.getenv("WEATHER_MCP_URL", "http://127.0.0.1:8000/mcp"),
        A2A_RPC_PATH,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
