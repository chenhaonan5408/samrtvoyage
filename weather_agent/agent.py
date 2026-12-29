"""LangChain 天气 Agent：工具由 LLM 自主选择，按 A2A context 保存会话记忆。"""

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
from weather_agent.mcp_client import WeatherMCPClient, WeatherMCPClientError
from weather_agent.prompt import build_weather_system_prompt

logger = logging.getLogger(__name__)


class WeatherAgentError(RuntimeError):
    """可以直接展示给 A2A 调用方的 Agent 错误。"""


class WeatherAgentUnavailableError(WeatherAgentError):
    """天气 MCP 或 LLM 暂时不可用。"""


def create_weather_chat_model(config: Config | None = None) -> ChatOpenAI:
    """使用 config.py 中的 DashScope OpenAI 兼容配置创建模型。"""

    conf = config or Config()
    if not conf.api_key:
        raise WeatherAgentUnavailableError(
            "未配置 DASHSCOPE_API_KEY，无法启动天气 Agent 的 LLM。"
        )
    return ChatOpenAI(
        model=conf.model_name,
        api_key=conf.api_key,
        base_url=conf.base_url,
        temperature=conf.temperature,
        timeout=60,
        max_retries=2,
    )


def build_weather_agent(
    model: BaseChatModel,
    tools: list[Any],
    checkpointer: Any,
    *,
    supported_cities: list[str] | None = None,
) -> Any:
    """装配 LangChain v1 create_agent。

    ``dynamic_prompt`` 在每次模型调用前重新渲染提示词，日期跨午夜也不会陈旧；
    同一个 A2A context_id 使用同一个 thread_id，因此追问“北京”可以接上上一轮。
    """

    cities = (
        list(supported_cities)
        if supported_cities is not None
        else list(Config().weather_city_codes.keys())
    )

    @dynamic_prompt
    def inject_today_prompt(request: Any) -> str:  # noqa: ARG001 - middleware 签名
        """每次调用模型前重新渲染提示词，确保“今天/明天/昨天”以当前日期为准。"""

        return build_weather_system_prompt(
            supported_cities=cities,
            popular_cities=cities,
        )

    return create_agent(
        model=model,
        tools=tools,
        middleware=[inject_today_prompt],
        checkpointer=checkpointer,
        name="weather_agent",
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
    """从 LangGraph 返回的 messages 逆序找最后一条非空 AI 消息作为最终答复。

    找不到时返回固定的兜底文案，避免把工具 JSON 或空字符串直接返回给用户。
    """

    messages = result.get("messages", []) if isinstance(result, dict) else []
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _message_text(message)
            if text:
                return text
    return "抱歉，天气助手没有生成有效回答，请稍后再试。"


class WeatherAgentRuntime:
    """惰性装配并缓存 LangChain Agent；运行期从 config 读取 LLM 配置。"""

    def __init__(
        self,
        mcp_client: WeatherMCPClient | None = None,
        *,
        config: Config | None = None,
        model_factory: Callable[[Config], BaseChatModel] | None = None,
        checkpointer: Any | None = None,
    ) -> None:
        """保存可注入的 MCP 客户端、LLM 工厂与 checkpointer。

        ``self._agent`` 初始为 None，真正第一次查询时才装配；``self._lock`` 防止
        并发请求重复发现 MCP 工具。测试可传入 fake 对象而无需网络或真实模型。
        """

        self.config = config or Config()
        self.mcp_client = mcp_client or WeatherMCPClient()
        self.model_factory = model_factory or create_weather_chat_model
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
            except WeatherMCPClientError as exc:
                raise WeatherAgentUnavailableError(str(exc)) from exc
            try:
                model = self.model_factory(self.config)
            except WeatherAgentError:
                raise
            except Exception as exc:
                raise WeatherAgentUnavailableError(
                    "天气 Agent 的 LLM 初始化失败，请检查 config.py 中的 LLM 配置。"
                ) from exc
            self._agent = build_weather_agent(
                model,
                tools,
                self.checkpointer,
                supported_cities=list(self.config.weather_city_codes.keys()),
            )
            logger.info("Weather LangChain agent ready with tools: %s", [getattr(t, "name", "") for t in tools])
            return self._agent

    async def ainvoke(self, query: str, context_id: str) -> str:
        """执行一轮对话；context_id 相同的多轮消息共享记忆。"""

        text = (query or "").strip()
        if not text:
            return "请告诉我你想查询的天气问题，例如：明天北京天气怎么样？"
        try:
            agent = await self._get_agent()
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": text}]},
                config={
                    "configurable": {"thread_id": context_id},
                    "recursion_limit": 20,
                },
            )
        except WeatherAgentError:
            raise
        except Exception as exc:
            logger.exception("Weather agent invocation failed")
            message = str(exc).lower()
            if "tool" in message:
                raise WeatherAgentUnavailableError(
                    "天气工具调用失败，请稍后重试。"
                ) from exc
            raise WeatherAgentUnavailableError(
                "天气助手暂时无法回答（LLM 或工具调用失败），请稍后重试。"
            ) from exc
        return _extract_final_answer(result)
