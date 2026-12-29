"""SmartVoyage 总部/任务分配 Agent 的 A2A 服务端（A2A SDK 1.4.1 / 协议 1.0）。"""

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

from hq_agent.a2a_executor import HQAgentExecutor
from hq_agent.agent import HQAgentRuntime

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
# 10000 已被本机其他进程占用，所以 HQ 服务改用 10003；仍可用
# HQ_AGENT_HOST / HQ_AGENT_PORT / HQ_AGENT_PUBLIC_URL 环境变量覆盖。
DEFAULT_PORT = 10003
# 客户端 JSON-RPC 发送消息的固定路径；Agent Card 会把它拼成完整 URL。
A2A_RPC_PATH = "/a2a/jsonrpc"


def build_agent_card(
    public_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
) -> AgentCard:
    """构造 A2A Agent Card，声明总部能力、协议版本与技能示例。

    ``public_url`` 是外部调用方实际访问本服务的根地址；在反向代理或
    Docker 部署时应传外部地址，而不是容器内部监听地址，否则 Card 中的
    RPC URL 无法从调用方访问。
    """

    base_url = public_url.rstrip("/")
    rpc_url = f"{base_url}{A2A_RPC_PATH}"
    return AgentCard(
        name="SmartVoyage HQ Agent",
        description=(
            "SmartVoyage 总部/任务分配助手。接收用户的自然语言请求，先基于会话记忆和"
            "启发式规则判断意图与复杂度：单个或独立多意图直接交给天气、票务、出行专员；"
            "有依赖的复杂多意图先规划再按 ReAct 循环执行，最后汇总为友好回答。"
            "支持最近 10 条对话的短期记忆、跨会话用户偏好、实体历史和任务上下文，"
            "所有记忆持久化到 MySQL，重启后自动恢复。"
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
                id="hq_travel_orchestration",
                name="旅行请求总调度",
                description=(
                    "理解并调度天气查询、票务查询/预订、租车查询/预订、旅行团推荐/报名、"
                    "旅行保险查询/购买等请求。简单意图直接分派，复杂依赖请求先规划。"
                    "支持多轮对话、偏好与实体记忆，缺信息时会向用户确认。"
                ),
                tags=[
                    "hq",
                    "orchestrator",
                    "multi-agent",
                    "routing",
                    "planning",
                    "memory",
                    "旅行",
                    "任务分配",
                ],
                examples=[
                    "明天北京天气怎么样？",
                    "同时查明天成都天气，并查北京到成都后天的高铁票。",
                    "先查明天北京天气，如果下雨就帮我找带航班延误保障的旅行保险。",
                    "我以后偏好二等座，帮我查明天北京到成都的高铁。",
                ],
                input_modes=["text"],
                output_modes=["text"],
            )
        ],
    )


def build_app(
    runtime: HQAgentRuntime | None = None,
    *,
    public_url: str | None = None,
) -> FastAPI:
    """构造可测试 / 可直接交给 uvicorn 的 A2A FastAPI 应用。

    Args:
        runtime: 可注入的运行时；默认新建一个（会使用 config.py 的 LLM 配置）。
        public_url: Card 对外公布的根地址；默认读环境变量，再按监听地址生成。

    关键对象：
    - ``HQAgentExecutor``：把 A2A 请求交给 runtime；
    - ``InMemoryTaskStore``：本进程内的 A2A 任务事件缓存（重启即清空）；
    - ``add_a2a_routes_to_fastapi``：同时注册 Agent Card 与 JSON-RPC 路由。
    """

    runtime = runtime or HQAgentRuntime()
    host = os.getenv("HQ_AGENT_HOST", DEFAULT_HOST)
    port = os.getenv("HQ_AGENT_PORT", str(DEFAULT_PORT))
    advertised_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    base_url = (
        public_url
        or os.getenv("HQ_AGENT_PUBLIC_URL")
        or f"http://{advertised_host}:{port}"
    ).rstrip("/")
    agent_card = build_agent_card(base_url)
    request_handler = DefaultRequestHandler(
        agent_executor=HQAgentExecutor(runtime),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )

    app = FastAPI(
        title="SmartVoyage HQ A2A Agent",
        description="LangChain 总部/任务分配 Agent 的 A2A 1.0 JSON-RPC 服务端",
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
        """供本地探活和调试的轻量健康检查，不主动调用 LLM 或数据库。"""

        return {
            "status": "ok",
            "service": "smartvoyage-hq-a2a",
            "agent_card": f"{base_url}/.well-known/agent-card.json",
            "rpc_url": f"{base_url}{A2A_RPC_PATH}",
        }

    return app


def main() -> None:
    """作为独立进程启动总部 A2A 服务：读环境变量并交给 uvicorn。"""

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    host = os.getenv("HQ_AGENT_HOST", DEFAULT_HOST)
    port = int(os.getenv("HQ_AGENT_PORT", str(DEFAULT_PORT)))
    app = build_app()
    logger.info(
        "Starting SmartVoyage HQ A2A server on http://%s:%s "
        "(card: /.well-known/agent-card.json; JSON-RPC: %s)",
        host,
        port,
        A2A_RPC_PATH,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
