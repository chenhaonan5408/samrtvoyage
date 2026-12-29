"""总部 Agent 调用三个 A2A 专员客户端的封装。"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import new_text_message
from a2a.types import Role, SendMessageRequest, TaskState

logger = logging.getLogger(__name__)

AGENT_LABELS = {
    "weather": "天气专员",
    "ticket": "票务专员",
    "travel": "出行专员",
}


@dataclass
class SubagentResponse:
    """一次子代理 A2A 调用的结果，可安全序列化进任务上下文。

    Attributes:
        agent: 被调用的子代理名（weather/ticket/travel）。
        success: 仅当 A2A 任务状态为 completed 时为 True。
        answer: 从 A2A artifact 中提取的最终文本。
        state: 去掉 ``TASK_STATE_`` 前缀的小写任务状态，便于日志展示。
        error: 失败时的可读原因；成功时为空。
        task_id/context_id: 子代理返回的 A2A 标识，用于链路诊断。
        duration_ms: 从建立 HTTP 客户端到拿到结果的墙钟耗时（毫秒）。
    """

    agent: str
    success: bool
    answer: str = ""
    state: str = ""
    error: str = ""
    task_id: str = ""
    context_id: str = ""
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        """转为普通字典供 JSON 序列化、工具返回值和数据库保存。"""

        return asdict(self)


def default_agent_urls() -> dict[str, str]:
    """从环境变量读取三个专员地址；默认匹配三个 A2A 服务端口。"""

    return {
        "weather": os.getenv("HQ_WEATHER_AGENT_URL")
        or os.getenv("WEATHER_AGENT_PUBLIC_URL")
        or "http://127.0.0.1:9999",
        "ticket": os.getenv("HQ_TICKET_AGENT_URL")
        or os.getenv("TICKET_AGENT_PUBLIC_URL")
        or "http://127.0.0.1:10001",
        "travel": os.getenv("HQ_TRAVEL_AGENT_URL")
        or os.getenv("TRAVEL_AGENT_PUBLIC_URL")
        or "http://127.0.0.1:10002",
    }


def extract_task_text(task: Any) -> str:
    """读取 A2A Task artifacts 中响应文本，必要时回退到状态消息。"""

    primary: list[str] = []
    secondary: list[str] = []
    for artifact in getattr(task, "artifacts", []):
        target = primary if getattr(artifact, "name", "") == "response" else secondary
        for part in getattr(artifact, "parts", []):
            text = getattr(part, "text", "")
            if text:
                target.append(str(text))
    if not primary and secondary:
        primary = secondary
    if primary:
        return "\n".join(primary).strip()
    status = getattr(task, "status", None)
    message = getattr(status, "message", None) if status is not None else None
    if message is not None:
        return "\n".join(
            str(getattr(part, "text", ""))
            for part in getattr(message, "parts", [])
            if getattr(part, "text", "")
        ).strip()
    return ""


def _state_name(state: int) -> str:
    """把 A2A 的 TaskState 枚举值翻译成 ``completed`` 等可读字符串。

    非标准枚举值（如测试替身传入的整数）会回退为原值的字符串。
    """

    try:
        return TaskState.Name(state).replace("TASK_STATE_", "").lower()
    except Exception:
        return str(state)


class SubagentClientRouter:
    """按 weather/ticket/travel 调用对应 A2A 服务。

    每个 ``ask`` 都新建短生命周期 httpx 客户端并自动发现 Agent Card；网络、协议
    或服务错误会包装为 ``success=False`` 的 :class:`SubagentResponse`，让总部可以
    把失败情况汇总给用户，而不会让一次专员故障中断整个请求。
    """

    def __init__(
        self,
        urls: dict[str, str] | None = None,
        *,
        timeout: float | None = None,
    ) -> None:
        """配置子代理基础地址与单次调用超时。

        ``urls`` 未提供时使用 :func:`default_agent_urls`；``timeout`` 单位秒，
        未提供时读 ``HQ_SUBAGENT_TIMEOUT``，再退回 120 秒。连接超时最多 10 秒。
        """

        self.urls = dict(urls or default_agent_urls())
        self.timeout = timeout if timeout is not None else float(
            os.getenv("HQ_SUBAGENT_TIMEOUT", "120")
        )

    async def ask(self, agent: str, query: str) -> SubagentResponse:
        """向一个子代理发送一条阻塞式 A2A 消息并提取最终文本。

        先获取 Agent Card，再建立 A2A 客户端并发送文本消息；服务端以 artifact
        ``response`` 返回答案。任何异常都会转成失败响应，此时 callers 仍可展示
        ``error`` 或在多代理场景中继续使用其它成功结果。
        """

        label = AGENT_LABELS.get(agent, agent)
        base_url = self.urls.get(agent)
        if not base_url:
            return SubagentResponse(
                agent=agent,
                success=False,
                error=f"未配置 {agent} 子代理地址。",
            )
        started = time.perf_counter()
        task = None
        try:
            timeout = httpx.Timeout(self.timeout, connect=min(10.0, self.timeout))
            async with httpx.AsyncClient(timeout=timeout) as http:
                card = await A2ACardResolver(http, base_url=base_url).get_agent_card()
                client = await create_client(
                    agent=card,
                    client_config=ClientConfig(streaming=False, httpx_client=http),
                )
                message = new_text_message(query, role=Role.ROLE_USER)
                async for chunk in client.send_message(
                    SendMessageRequest(message=message)
                ):
                    if chunk.HasField("task"):
                        candidate = chunk.task
                        if candidate.id or candidate.status.state:
                            task = candidate
        except Exception as exc:
            logger.warning("A2A %s call failed: %s: %s", agent, type(exc).__name__, exc)
            return SubagentResponse(
                agent=agent,
                success=False,
                error=f"{label}服务不可用：{type(exc).__name__}: {str(exc)[:300]}",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        duration_ms = int((time.perf_counter() - started) * 1000)
        if task is None:
            return SubagentResponse(
                agent=agent,
                success=False,
                error=f"{label}没有返回 A2A 任务结果。",
                duration_ms=duration_ms,
            )
        state = _state_name(task.status.state)
        answer = extract_task_text(task)
        succeeded = task.status.state == TaskState.TASK_STATE_COMPLETED
        if not succeeded and not answer:
            answer = f"{label}处理失败（状态：{state}）。"
        return SubagentResponse(
            agent=agent,
            success=succeeded,
            answer=answer,
            state=state,
            error="" if succeeded else (answer or f"状态：{state}"),
            task_id=task.id,
            context_id=task.context_id,
            duration_ms=duration_ms,
        )

    async def ask_many(
        self, requests: list[tuple[str, str]]
    ) -> list[SubagentResponse]:
        """并行发送多组 ``(agent, query)``，返回顺序与输入顺序一致。"""

        return list(
            await asyncio.gather(
                *(self.ask(agent, query) for agent, query in requests)
            )
        )


__all__ = [
    "AGENT_LABELS",
    "SubagentClientRouter",
    "SubagentResponse",
    "default_agent_urls",
    "extract_task_text",
]
