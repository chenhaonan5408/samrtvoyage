"""出行 MCP 的 LangChain 客户端。"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

DEFAULT_TRAVEL_MCP_URL = "http://127.0.0.1:8002/mcp"
REQUIRED_TRAVEL_TOOLS = frozenset(
    {
        "query_car_rentals",
        "query_insurances",
        "query_tour_groups",
        "book_car_rental",
        "enroll_tour_group",
        "purchase_insurance",
    }
)


class TravelMCPClientError(RuntimeError):
    """出行 MCP 无法连接、缺少必要工具或工具发现失败。"""


class TravelMCPClient:
    """通过 langchain-mcp-adapters 把出行 MCP 工具加载为 LangChain Tool。

    工具发现是惰性的：服务启动时并不要求出行 MCP 已经就绪，第一次真正请求
    时才建立连接。成功发现后缓存工具；失败不缓存，后续请求可以自动重试。
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        timeout: float | None = None,
        sse_read_timeout: float | None = None,
        adapter_client: Any | None = None,
    ) -> None:
        """读取出行 MCP 地址和超时配置，并构造可替换的工具发现适配器。

        ``url`` 参数优先，其次 ``TRAVEL_MCP_URL``，最后用本机默认地址；发现成功后
        的工具缓存到 ``self._tools``，``self._lock`` 防止并发重复发现。
        """

        self.url = (
            url or os.getenv("TRAVEL_MCP_URL") or DEFAULT_TRAVEL_MCP_URL
        ).strip()
        if not self.url:
            raise ValueError("TRAVEL_MCP_URL 不能为空")
        self.timeout = float(
            timeout
            if timeout is not None
            else (os.getenv("TRAVEL_MCP_TIMEOUT") or "20")
        )
        self.sse_read_timeout = float(
            sse_read_timeout
            if sse_read_timeout is not None
            else (os.getenv("TRAVEL_MCP_SSE_TIMEOUT") or "120")
        )
        self._adapter = adapter_client or MultiServerMCPClient(
            {
                "travel": {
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
        """发现并缓存六个出行工具；失败时不缓存。"""

        if self._tools is not None:
            return list(self._tools)
        async with self._lock:
            if self._tools is not None:
                return list(self._tools)
            try:
                tools = await self._adapter.get_tools(server_name="travel")
            except Exception as exc:  # 连接 / 协议 / 工具发现错误统一转换
                raise TravelMCPClientError(
                    f"无法连接出行 MCP 服务（{self.url}），"
                    "请确认 mcp_travel_server 已启动。"
                ) from exc
            if not tools:
                raise TravelMCPClientError("出行 MCP 服务没有返回任何可用工具。")
            names = {getattr(tool, "name", "") for tool in tools}
            missing = sorted(REQUIRED_TRAVEL_TOOLS - names)
            if missing:
                raise TravelMCPClientError(
                    "出行 MCP 服务缺少必要工具："
                    f"{'、'.join(missing)}，无法完成旅行出行服务。"
                )
            self._tools = list(tools)
            return list(self._tools)
