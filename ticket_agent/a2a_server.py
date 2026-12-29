"""SmartVoyage 票务 A2A 服务端（A2A SDK 1.4.1 / 协议 1.0）。"""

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

from ticket_agent.a2a_executor import TicketAgentExecutor
from ticket_agent.agent import TicketAgentRuntime

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 10001
A2A_RPC_PATH = "/a2a/jsonrpc"


def build_agent_card(
    public_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
) -> AgentCard:
    """构造 Agent Card；public_url 是外部调用方访问本服务的地址。"""

    base_url = public_url.rstrip("/")
    rpc_url = f"{base_url}{A2A_RPC_PATH}"
    return AgentCard(
        name="SmartVoyage Ticket Agent",
        description=(
            "面向旅行用户的票务查询与预订助手。通过票务 MCP 精确查询火车/高铁、"
            "航班和演唱会门票，理解今天、明天等相对日期，在用户确认后完成预订。"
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
                id="ticket_booking",
                name="票务查询与预订",
                description=(
                    "查询火车/高铁票、飞机票和演唱会门票；缺少出发或到达城市时先反问，"
                    "用户明确确认后调用票务 MCP 完成预订。"
                ),
                tags=["ticket", "train", "flight", "concert", "票务", "预订"],
                examples=[
                    "帮我查明天北京到成都的高铁票",
                    "12月31日上海有什么演唱会？",
                    "我想预订明天北京到成都的飞机票",
                ],
                input_modes=["text"],
                output_modes=["text"],
            )
        ],
    )


def build_app(
    runtime: TicketAgentRuntime | None = None,
    *,
    public_url: str | None = None,
) -> FastAPI:
    """构造可测试 / 可直接交给 uvicorn 的 A2A FastAPI 应用。"""

    runtime = runtime or TicketAgentRuntime()
    host = os.getenv("TICKET_AGENT_HOST", DEFAULT_HOST)
    port = os.getenv("TICKET_AGENT_PORT", str(DEFAULT_PORT))
    # 监听 0.0.0.0 / :: 时，对外卡片仍应给出本机可访问地址，而不是不可连接的监听地址。
    advertised_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    base_url = (
        public_url
        or os.getenv("TICKET_AGENT_PUBLIC_URL")
        or f"http://{advertised_host}:{port}"
    ).rstrip("/")
    agent_card = build_agent_card(base_url)
    request_handler = DefaultRequestHandler(
        agent_executor=TicketAgentExecutor(runtime),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )

    app = FastAPI(
        title="SmartVoyage Ticket A2A Agent",
        description="LangChain 票务 Agent 的 A2A 1.0 JSON-RPC 服务端",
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
            "service": "smartvoyage-ticket-a2a",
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
    host = os.getenv("TICKET_AGENT_HOST", DEFAULT_HOST)
    port = int(os.getenv("TICKET_AGENT_PORT", str(DEFAULT_PORT)))
    app = build_app()
    logger.info(
        "Starting SmartVoyage Ticket A2A server on http://%s:%s "
        "(MCP: %s; card: /.well-known/agent-card.json; JSON-RPC: %s)",
        host,
        port,
        os.getenv("TICKET_MCP_URL", "http://127.0.0.1:8001/mcp"),
        A2A_RPC_PATH,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
