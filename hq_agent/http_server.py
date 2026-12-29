"""SmartVoyage HQ Agent 的 HTTP/JSON 聊天接口，供 Web 前端直接调用。

与 10003 端口的 A2A JSON-RPC 服务相比，这里提供浏览器更容易使用的同步请求/响应：

* ``GET  /api/health`` —— 轻量探活，不调用 LLM 或数据库；
* ``POST /api/chat``   —— 接收一轮用户消息，返回 HQ Agent 的完整回复。

两者都调用同一个 :class:`hq_agent.agent.HQAgentRuntime`，因此 MySQL 会话记忆、
偏好记忆和三个子 Agent 的调度能力完全一致。默认只监听本机 10004 端口。
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from hq_agent.agent import HQAgentError, HQAgentRuntime, MAX_USER_TEXT_CHARS

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 10004
MAX_SESSION_ID_CHARS = 128

# 前端开发服务器（5173）和 vite preview（4173）的常见本机地址。
DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
)


class ChatRequest(BaseModel):
    """一轮聊天请求；ID 由前端生成并持久化，用来续接 HQ 的会话记忆。"""

    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=MAX_USER_TEXT_CHARS)
    session_id: str = Field(min_length=1, max_length=MAX_SESSION_ID_CHARS)
    user_id: str = Field(min_length=1, max_length=MAX_SESSION_ID_CHARS)


class ChatResponse(BaseModel):
    """HQ Agent 的最终文本回复，以及本次请求使用的会话标识。"""

    reply: str
    session_id: str
    user_id: str


def _cors_origins_from_env() -> list[str]:
    """读取 ``HQ_HTTP_CORS_ORIGINS``；显式设为空字符串表示关闭 CORS。"""

    raw = os.getenv("HQ_HTTP_CORS_ORIGINS")
    if raw is None:
        return list(DEFAULT_CORS_ORIGINS)
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


def build_app(
    runtime: HQAgentRuntime | None = None,
    *,
    cors_origins: Sequence[str] | None = None,
) -> FastAPI:
    """构造可测试的 HTTP 应用；``runtime`` 可注入假实现，默认使用真实 HQ Agent。"""

    runtime = runtime or HQAgentRuntime()
    app = FastAPI(
        title="SmartVoyage HQ HTTP API",
        description="SmartVoyage HQ Agent 的 HTTP/JSON 聊天封装",
        version="1.0.0",
    )
    app.state.runtime = runtime

    origins = (
        [origin.rstrip("/") for origin in cors_origins]
        if cors_origins is not None
        else _cors_origins_from_env()
    )
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type"],
            max_age=600,
        )

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        """探活接口：即使 LLM 较慢或上游暂时不可用，也能用于判断 HTTP 服务存活。"""

        return {"status": "ok", "service": "smartvoyage-hq-http"}

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest) -> ChatResponse:
        """把一条用户消息交给 HQ Agent，并同步返回最终回复。"""

        try:
            reply = await runtime.ainvoke(
                payload.message,
                session_id=payload.session_id,
                user_id=payload.user_id,
            )
        except HQAgentError:
            logger.warning("HQ Agent 拒绝了聊天请求（session=%s）", payload.session_id)
            raise HTTPException(
                status_code=503,
                detail="HQ Agent 暂时不可用，请稍后重试。",
            ) from None
        except Exception:
            logger.exception("HQ HTTP 聊天接口发生未处理异常（session=%s）", payload.session_id)
            raise HTTPException(
                status_code=500,
                detail="HQ Agent 处理请求失败，请稍后重试。",
            ) from None

        if not isinstance(reply, str) or not reply.strip():
            logger.warning("HQ Agent 返回了空回复（session=%s）", payload.session_id)
            raise HTTPException(
                status_code=502,
                detail="HQ Agent 暂时没有返回内容，请稍后重试。",
            )

        return ChatResponse(
            reply=reply.strip(),
            session_id=payload.session_id,
            user_id=payload.user_id,
        )

    return app


def main() -> None:
    """独立启动 HTTP 聊天网关；默认地址 http://127.0.0.1:10004。"""

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    host = os.getenv("HQ_HTTP_HOST", DEFAULT_HOST)
    port = int(os.getenv("HQ_HTTP_PORT", str(DEFAULT_PORT)))
    app = build_app()
    logger.info(
        "Starting SmartVoyage HQ HTTP API on http://%s:%s "
        "(health: /api/health; chat: /api/chat)",
        host,
        port,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
