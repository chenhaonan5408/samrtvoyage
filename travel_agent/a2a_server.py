"""SmartVoyage 旅行出行 A2A 服务端（A2A SDK 1.4.1 / 协议 1.0）。"""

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

from travel_agent.a2a_executor import TravelAgentExecutor
from travel_agent.agent import TravelAgentRuntime

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 10002
A2A_RPC_PATH = "/a2a/jsonrpc"


def build_agent_card(
    public_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
) -> AgentCard:
    """构造 Agent Card；public_url 是外部调用方访问本服务的地址。"""

    base_url = public_url.rstrip("/")
    rpc_url = f"{base_url}{A2A_RPC_PATH}"
    return AgentCard(
        name="SmartVoyage Travel Agent",
        description=(
            "面向旅行用户的出行服务助手。通过出行 MCP 精确查询租车与保险，使用 "
            "Milvus 语义检索 + RAG 推荐旅游团，并支持模拟预订、报名和购买。"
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
                id="car_rental",
                name="租车查询与模拟预订",
                description=(
                    "按取还城市、日期、车型、挡位、座位和预算精确查询车辆，"
                    "明确确认后生成模拟租车订单。"
                ),
                tags=["car_rental", "travel", "租车"],
                examples=[
                    "后天在成都租一辆自动挡 SUV",
                    "帮我查明天成都取车的 7 座车",
                ],
                input_modes=["text"],
                output_modes=["text"],
            ),
            AgentSkill(
                id="travel_insurance",
                name="旅行保险查询与模拟购买",
                description=(
                    "按保险类型、价格、保障天数、保额和保障内容精确查询旅行保险，"
                    "明确确认后生成模拟保单。"
                ),
                tags=["insurance", "travel", "保险"],
                examples=[
                    "帮我找一份包含航班延误、保额 50 万的旅行保险",
                    "买一份综合型旅行险",
                ],
                input_modes=["text"],
                output_modes=["text"],
            ),
            AgentSkill(
                id="tour_group",
                name="旅游团语义推荐与模拟报名",
                description=(
                    "根据用户自然语言偏好，用 Milvus 语义检索和 RAG 推荐旅游团，"
                    "明确确认后生成模拟报名。"
                ),
                tags=["tour_group", "rag", "travel", "旅游团"],
                examples=[
                    "带父母去云南，想去雪山和古城，6 天左右，推荐一个轻松的团",
                    "报名云南丽江大理双飞 6 日游 2 人",
                ],
                input_modes=["text"],
                output_modes=["text"],
            ),
        ],
    )


def build_app(
    runtime: TravelAgentRuntime | None = None,
    *,
    public_url: str | None = None,
) -> FastAPI:
    """构造可测试 / 可直接交给 uvicorn 的 A2A FastAPI 应用。"""

    runtime = runtime or TravelAgentRuntime()
    host = os.getenv("TRAVEL_AGENT_HOST", DEFAULT_HOST)
    port = os.getenv("TRAVEL_AGENT_PORT", str(DEFAULT_PORT))
    # 监听 0.0.0.0 / :: 时，对外卡片仍应给出本机可访问地址，而不是不可连接的监听地址。
    advertised_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    base_url = (
        public_url
        or os.getenv("TRAVEL_AGENT_PUBLIC_URL")
        or f"http://{advertised_host}:{port}"
    ).rstrip("/")
    agent_card = build_agent_card(base_url)
    request_handler = DefaultRequestHandler(
        agent_executor=TravelAgentExecutor(runtime),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )

    app = FastAPI(
        title="SmartVoyage Travel A2A Agent",
        description="LangChain 旅行 Agent 的 A2A 1.0 JSON-RPC 服务端",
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
            "service": "smartvoyage-travel-a2a",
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
    host = os.getenv("TRAVEL_AGENT_HOST", DEFAULT_HOST)
    port = int(os.getenv("TRAVEL_AGENT_PORT", str(DEFAULT_PORT)))
    app = build_app()
    logger.info(
        "Starting SmartVoyage Travel A2A server on http://%s:%s "
        "(MCP: %s; card: /.well-known/agent-card.json; JSON-RPC: %s)",
        host,
        port,
        os.getenv("TRAVEL_MCP_URL", "http://127.0.0.1:8002/mcp"),
        A2A_RPC_PATH,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
