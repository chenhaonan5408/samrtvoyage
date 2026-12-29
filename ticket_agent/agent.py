"""LangChain 票务 Agent：工具由 LLM 自主选择，按 A2A context 保存会话记忆。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from config import Config
from ticket_agent.mcp_client import TicketMCPClient, TicketMCPClientError
from ticket_agent.prompt import build_ticket_system_prompt

logger = logging.getLogger(__name__)


class TicketAgentError(RuntimeError):
    """可以直接展示给 A2A 调用方的 Agent 错误。"""


class TicketAgentUnavailableError(TicketAgentError):
    """票务 MCP 或 LLM 暂时不可用。"""


def create_ticket_chat_model(config: Config | None = None) -> ChatOpenAI:
    """使用 config.py 中的 DashScope OpenAI 兼容配置创建模型。"""

    conf = config or Config()
    if not conf.api_key:
        raise TicketAgentUnavailableError(
            "未配置 DASHSCOPE_API_KEY，无法启动票务 Agent 的 LLM。"
        )
    return ChatOpenAI(
        model=conf.model_name,
        api_key=conf.api_key,
        base_url=conf.base_url,
        temperature=conf.temperature,
        timeout=60,
        max_retries=2,
    )


def build_ticket_agent(
    model: BaseChatModel,
    tools: list[Any],
    checkpointer: Any,
) -> Any:
    """装配 LangChain v1 create_agent。

    ``dynamic_prompt`` 在每次模型调用前重新渲染提示词，日期跨午夜也不会陈旧；
    同一个 A2A context_id 使用同一个 thread_id，可以接上多轮追问。
    """

    @dynamic_prompt
    def inject_today_prompt(request: Any) -> str:  # noqa: ARG001 - middleware 签名
        """每次调用模型前重建含当前日期的票务提示词，避免跨天后日期过时。"""

        return build_ticket_system_prompt()

    return create_agent(
        model=model,
        tools=tools,
        middleware=[inject_today_prompt],
        checkpointer=checkpointer,
        name="ticket_agent",
    )


def _message_text(message: AIMessage) -> str:
    """提取 AIMessage 的纯文本，兼容字符串内容和由字符串/字典/对象组成的块列表。"""

    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: list[str] = []
        for block in content:
            if isinstance(block, str):
                chunks.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    chunks.append(text)
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    chunks.append(text)
        return "\n".join(chunk for chunk in chunks if chunk).strip()
    return str(content).strip()


def _extract_final_answer(result: Any) -> str:
    """从 LangGraph 返回的 messages 逆序取最后一条非空 AI 消息；无则用兜底文案。"""

    messages = result.get("messages", []) if isinstance(result, dict) else []
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _message_text(message)
            if text:
                return text
    return "抱歉，票务助手没有生成有效回答，请稍后再试。"


class TicketAgentRuntime:
    """惰性装配并缓存 LangChain Agent；运行期从 config 读取 LLM 配置。"""

    def __init__(
        self,
        mcp_client: TicketMCPClient | None = None,
        *,
        config: Config | None = None,
        model_factory: Callable[[Config], BaseChatModel] | None = None,
        checkpointer: Any | None = None,
    ) -> None:
        """保存可注入的 MCP 客户端、LLM 工厂与 checkpointer。

        ``self._agent`` 延迟到第一次请求才装配，``self._lock`` 防止并发请求重复
        发现工具；测试可替换 fake 客户端和模型工厂。
        """

        self.config = config or Config()
        self.mcp_client = mcp_client or TicketMCPClient()
        self.model_factory = model_factory or create_ticket_chat_model
        self.checkpointer = checkpointer or InMemorySaver()
        self._agent: Any | None = None
        self._lock = asyncio.Lock()

    async def _get_agent(self) -> Any:
        """双重检查锁定并惰性组装 Agent；成功后缓存，失败则下次请求可重试。"""

        if self._agent is not None:
            return self._agent
        async with self._lock:
            if self._agent is not None:
                return self._agent
            try:
                tools = await self.mcp_client.get_tools()
            except TicketMCPClientError as exc:
                raise TicketAgentUnavailableError(str(exc)) from exc
            try:
                model = self.model_factory(self.config)
            except TicketAgentError:
                raise
            except Exception as exc:
                raise TicketAgentUnavailableError(
                    "票务 Agent 的 LLM 初始化失败，请检查 config.py 中的 LLM 配置。"
                ) from exc
            self._agent = build_ticket_agent(model, tools, self.checkpointer)
            logger.info(
                "Ticket LangChain agent ready with tools: %s",
                [getattr(t, "name", "") for t in tools],
            )
            return self._agent

    async def ainvoke(self, query: str, context_id: str) -> str:
        """执行一轮对话；context_id 相同的多轮消息共享记忆。"""

        text = (query or "").strip()
        if not text:
            return "请告诉我你想查询或预订的票务，例如：明天北京到成都的高铁票。"
        try:
            agent = await self._get_agent()
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": text}]},
                config={
                    "configurable": {"thread_id": context_id},
                    "recursion_limit": 30,
                },
            )
        except TicketAgentError:
            raise
        except Exception as exc:
            logger.exception("Ticket agent invocation failed")
            message = str(exc).lower()
            if "tool" in message:
                raise TicketAgentUnavailableError(
                    "票务工具调用失败，请稍后重试。"
                ) from exc
            raise TicketAgentUnavailableError(
                "票务助手暂时无法回答（LLM 或工具调用失败），请稍后重试。"
            ) from exc
        return _extract_final_answer(result)
