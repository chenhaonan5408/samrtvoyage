"""
SmartVoyage MCP 服务器：天气查询

只提供一个工具 query_weather，采用两种数据源：
1. 数据库缓存：查询 weather_data 表中该城市最新 update_time，未超过 12 小时 →
   直接用参数化（预编译占位符）SQL 从数据库查询并返回；
2. 和风天气接口：无数据、update_time 为空或超过 12 小时 →
   调用 utils.weather_tool 抓取近 30 天预报并更新数据库，再返回最新数据。

天气查询核心能力复用 utils/weather_tool.py，MCP 层负责“判断数据源 + 组织 JSON 响应”。
返回结果统一用 utils.json_utils.safe_json_dumps 序列化（日期时间/Decimal 等自动转字符串）。

运行方式（Streamable HTTP）：
    python mcp_serve/mcp_weather_server.py

默认监听 0.0.0.0:8000，MCP 端点为 /mcp（可用环境变量 MCP_HOST、MCP_PORT、MCP_PATH 覆盖），
客户端连接地址示例：http://127.0.0.1:8000/mcp 或 http://<本机局域网IP>:8000/mcp
"""

import inspect
import os
import sys
from datetime import time, timedelta
from typing import Any, Dict, List, Optional

# 保证从任意工作目录启动本脚本时都能导入项目根目录下的模块
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    # mcp 2.x
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - 兼容 mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from create_logger import logger
from utils.json_utils import safe_json_dumps
from utils.weather_tool import (
    REFRESH_INTERVAL_HOURS,
    WeatherToolError,
    get_latest_update_time,
    is_weather_fresh,
    query_weather_from_db,
    refresh_weather,
)

# MCP 服务器实例（Streamable HTTP 独立进程启动）
mcp = MCPServer(
    name='smartvoyage-weather',
    instructions='SmartVoyage 天气查询服务：提供指定城市近 30 天天气预报，数据优先读取 MySQL 缓存，'
                 '超过 12 小时自动调用和风天气接口更新。',
)

# Streamable HTTP 监听配置：默认对 0.0.0.0 暴露 8000 端口
MCP_HOST = os.environ.get('MCP_HOST', '0.0.0.0')
MCP_PORT = int(os.environ.get('MCP_PORT', '8000'))
MCP_PATH = os.environ.get('MCP_PATH', '/mcp')

# 数据库 TIME 类型字段：pymysql 默认返回 timedelta，输出前转成 HH:MM 字符串
_TIME_FIELDS = ('sunrise', 'sunset', 'moonrise', 'moonset')


def _format_time_value(value: Any) -> Optional[str]:
    """把 TIME 类型字段（timedelta / time / 字符串）统一格式化成 HH:MM 字符串"""
    if value is None or value == '':
        return None
    if isinstance(value, timedelta):
        total_seconds = int(value.total_seconds())
        sign = '-' if total_seconds < 0 else ''
        total_seconds = abs(total_seconds)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, _ = divmod(remainder, 60)
        return f'{sign}{hours:02d}:{minutes:02d}'
    if isinstance(value, time):
        return value.strftime('%H:%M')
    if isinstance(value, str):
        return value[:5]
    return str(value)


def _format_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """整理单行天气数据以便输出：去掉内部 id，时间字段格式化，其余交由 json_utils 处理"""
    item = dict(row)
    item.pop('id', None)
    for field in _TIME_FIELDS:
        if field in item:
            item[field] = _format_time_value(item[field])
    return item


def _build_payload(city: str, rows: List[Dict[str, Any]], source: str,
                   warning: Optional[str] = None) -> Dict[str, Any]:
    """组装 MCP 工具返回的 JSON 结构"""
    update_times = [row['update_time'] for row in rows if row.get('update_time')]
    latest = max(update_times) if update_times else None
    payload: Dict[str, Any] = {
        'success': True,
        'city': city,
        'source': source,
        'update_time': latest.strftime('%Y-%m-%d %H:%M:%S') if latest else None,
        'count': len(rows),
        'forecast': [_format_row(row) for row in rows],
    }
    if warning:
        payload['warning'] = warning
    return payload


@mcp.tool()
def query_weather(city: str) -> str:
    """查询指定城市未来 30 天天气预报。

    数据源选择规则：
    - 数据库中该城市天气数据的更新时间在 12 小时以内：直接通过参数化 SQL 查询数据库返回；
    - 数据库中没有该城市数据、update_time 为空或已超过 12 小时：调用和风天气 30 天预报接口
      抓取数据并更新数据库后返回最新数据。

    Args:
        city: 城市名称，例如 "成都"、"北京"（需在 config.weather_city_codes 中配置城市 ID）。

    Returns:
        str: JSON 字符串，包含 success、city、source、update_time、count、forecast 等字段；
             失败时包含 success=false 和 error 原因。
    """
    city = (city or '').strip()
    if not city:
        return safe_json_dumps({'success': False, 'city': '', 'error': '城市名称不能为空'})

    warning: Optional[str] = None
    try:
        latest_time = get_latest_update_time(city)
        if latest_time is not None and is_weather_fresh(latest_time):
            # 数据在 12 小时有效期内：直接走参数化 SQL 查询数据库
            logger.info('MCP 天气查询：城市=%s 数据在 %d 小时内（更新时间=%s），直接查询数据库',
                        city, REFRESH_INTERVAL_HOURS, latest_time.strftime('%Y-%m-%d %H:%M:%S'))
            rows = query_weather_from_db(city)
            source = '数据库缓存'
        else:
            # 无数据或超过 12 小时：调用和风天气 API 抓取并更新数据库
            if latest_time is None:
                logger.info('MCP 天气查询：城市=%s 无有效更新时间，调用和风天气 API 抓取并更新数据库', city)
            else:
                logger.info('MCP 天气查询：城市=%s 更新时间 %s 已超过 %d 小时，调用和风天气 API 抓取并更新数据库',
                            city, latest_time.strftime('%Y-%m-%d %H:%M:%S'), REFRESH_INTERVAL_HOURS)

            stale_rows = query_weather_from_db(city)
            try:
                rows = refresh_weather(city)
                source = '和风天气API'
            except WeatherToolError as exc:
                # 更新失败但库里有旧数据时，降级返回旧数据
                if not stale_rows:
                    raise
                logger.error('MCP 天气查询：城市=%s 抓取更新失败，降级使用数据库过期缓存：%s', city, exc)
                rows = stale_rows
                source = '数据库缓存（更新失败）'
                warning = str(exc)

        if not rows:
            return safe_json_dumps({
                'success': False,
                'city': city,
                'error': f'未查询到「{city}」的天气数据',
            })

        payload = _build_payload(city, rows, source, warning=warning)
        return safe_json_dumps(payload)
    except WeatherToolError as exc:
        logger.error('MCP 天气查询失败：城市=%s，%s', city, exc)
        return safe_json_dumps({'success': False, 'city': city, 'error': str(exc)})
    except Exception as exc:
        logger.error('MCP 天气查询异常：城市=%s，%s', city, exc)
        return safe_json_dumps({'success': False, 'city': city, 'error': f'查询天气异常：{exc}'})


def _run_streamable_http() -> None:
    """以 Streamable HTTP 方式启动 MCP 服务，默认监听 0.0.0.0:8000/mcp"""
    logger.info('启动 SmartVoyage 天气 MCP Server（Streamable HTTP）：http://%s:%d%s',
                MCP_HOST, MCP_PORT, MCP_PATH)
    run_async = getattr(mcp, 'run_streamable_http_async', None)
    params = inspect.signature(run_async).parameters if run_async is not None else {}
    if 'host' in params and 'port' in params:
        # mcp 2.x：run() 会把 host/port/streamable_http_path 透传给 run_streamable_http_async
        mcp.run(
            transport='streamable-http',
            host=MCP_HOST,
            port=MCP_PORT,
            streamable_http_path=MCP_PATH,
        )
        return
    # mcp 1.x：监听配置在 settings 上
    settings = getattr(mcp, 'settings', None)
    if settings is not None:
        settings.host = MCP_HOST
        settings.port = MCP_PORT
        settings.streamable_http_path = MCP_PATH
    mcp.run(transport='streamable-http')


if __name__ == '__main__':
    # 使用 Streamable HTTP 对外暴露端口，供 MCP 客户端通过 URL 连接
    try:
        _run_streamable_http()
    except KeyboardInterrupt:
        # Ctrl+C 手动停止服务时避免抛出整段 asyncio/CancelledError 堆栈，正常退出
        logger.info('SmartVoyage 天气 MCP Server 已停止')
