"""天气 MCP 的 LangChain 客户端。"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

DEFAULT_WEATHER_MCP_URL = "http://127.0.0.1:8000/mcp"


class WeatherMCPClientError(RuntimeError):
    """天气 MCP 无法连接或没有返回可用工具。"""


class WeatherMCPClient:
    """通过 langchain-mcp-adapters 把天气 MCP 工具加载为 LangChain Tool。

    HTTP 会话由 MultiServerMCPClient 在需要时建立，因此服务启动时并不要求
    天气 MCP 已经就绪；第一次真正查询时才会发现 MCP 的连接问题。
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        timeout: float | None = None,
        sse_read_timeout: float | None = None,
        adapter_client: Any | None = None,
    ) -> None:
        """读取 MCP 地址和超时配置，并构造可替换的工具发现适配器。

        ``url`` 参数优先，其次 ``WEATHER_MCP_URL`` 环境变量，最后使用本机默认地址；
        ``self._tools`` 是发现成功后的缓存，``self._lock`` 防止并发重复发现。
        """

        self.url = (
            url or os.getenv("WEATHER_MCP_URL") or DEFAULT_WEATHER_MCP_URL
        ).strip()
        if not self.url:
            raise ValueError("WEATHER_MCP_URL 不能为空")
        self.timeout = float(
            timeout
            if timeout is not None
            else (os.getenv("WEATHER_MCP_TIMEOUT") or "20")
        )
        self.sse_read_timeout = float(
            sse_read_timeout
            if sse_read_timeout is not None
            else (os.getenv("WEATHER_MCP_SSE_TIMEOUT") or "120")
        )
        self._adapter = adapter_client or MultiServerMCPClient(
            {
                "weather": {
                    "transport": "streamable_http",
                    "url": self.url,
                    "timeout": self.timeout,
                    "sse_read_timeout": self.sse_read_timeout,
                }
            }
        )
        self._tools: list[BaseTool] | None = None
        self._lock = asyncio.Lock()

    async def get_tools(self) -> list[BaseTool]:
        """发现并缓存 LangChain 工具；失败时不缓存，以便后续请求重试。"""

        if self._tools is not None:
            return list(self._tools)
        async with self._lock:
            if self._tools is not None:
                return list(self._tools)
            try:
                tools = await self._adapter.get_tools(server_name="weather")
            except Exception as exc:  # 连接 / 协议 / 工具发现错误统一转换
                raise WeatherMCPClientError(
                    f"无法连接天气 MCP 服务（{self.url}），请确认 mcp_weather_server 已启动。"
                ) from exc
            if not tools:
                raise WeatherMCPClientError("天气 MCP 服务没有返回任何可用工具。")
            names = {getattr(tool, "name", "") for tool in tools}
            if "query_weather" not in names:
                raise WeatherMCPClientError(
                    "天气 MCP 服务未提供 query_weather 工具，无法完成天气查询。"
                )
            self._tools = list(tools)
            return list(self._tools)
