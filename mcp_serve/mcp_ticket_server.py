"""
SmartVoyage MCP 服务器：票务查询与预定

提供两个 MCP 工具：
1. query_tickets：查询火车/高铁、飞机、演唱会门票（参数化 SQL + MySQL 连接池）；
2. book_ticket：预定票务（事务 + SELECT ... FOR UPDATE 行锁扣减余票，生成 ticket_orders 订单）。

票务类型：
- train / 火车 / 列车：查询 train_tickets 表中全部火车车次（含高铁/动车）；
- high_speed / 高铁 / 动车：在 train_tickets 中只筛选 G/D/C 开头的车次；
- flight / 飞机 / 航班：查询 flight_tickets；
- concert / 演唱会：查询 concert_tickets。

返回结果统一用 utils.json_utils.safe_json_dumps 序列化（日期时间/Decimal 等自动转字符串）。

运行方式（Streamable HTTP）：
    python mcp_serve/mcp_ticket_server.py

默认监听 0.0.0.0:8001，MCP 端点为 /mcp；可用环境变量覆盖：
    TICKET_MCP_HOST、TICKET_MCP_PORT、TICKET_MCP_PATH
（也兼容 MCP_HOST、MCP_PORT、MCP_PATH；票务服务默认端口 8001，避免与天气 MCP 的 8000 冲突）
客户端连接地址示例：http://127.0.0.1:8001/mcp
"""

import inspect
import os
import sys
from typing import Annotated

# 保证从任意工作目录启动本脚本时都能导入项目根目录下的模块
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    # mcp 2.x
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - 兼容 mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from pydantic import Field

from create_logger import logger
from utils.json_utils import safe_json_dumps
from utils.ticket_tool import (
    TicketToolError,
    book_ticket as _book_ticket,
    query_tickets as _query_tickets,
)

# 票务 MCP 服务器实例（Streamable HTTP 独立进程启动）
mcp = MCPServer(
    name='smartvoyage-ticket',
    instructions='SmartVoyage 票务服务：提供火车/高铁、飞机、演唱会门票查询与预定。'
                 '请先调用 query_tickets 获取票务 id，再调用 book_ticket 预定。',
)

# Streamable HTTP 监听配置：默认对 0.0.0.0 暴露 8001 端口
MCP_HOST = os.environ.get('TICKET_MCP_HOST') or os.environ.get('MCP_HOST') or '0.0.0.0'
MCP_PORT = int(os.environ.get('TICKET_MCP_PORT') or os.environ.get('MCP_PORT') or '8001')
MCP_PATH = os.environ.get('TICKET_MCP_PATH') or os.environ.get('MCP_PATH') or '/mcp'


@mcp.tool()
def query_tickets(
    ticket_type: Annotated[
        str,
        Field(description='票务类型：train/火车/列车（全部火车）、high_speed/高铁/动车（仅G/D/C车次）、'
                         'flight/飞机/航班、concert/演唱会'),
    ],
    departure_city: Annotated[
        str, Field(description='出发城市（火车/飞机查询必填，如 北京）'),
    ] = '',
    arrival_city: Annotated[
        str, Field(description='到达城市（火车/飞机查询必填，如 成都）'),
    ] = '',
    travel_date: Annotated[
        str, Field(description='出发/开演日期，格式 YYYY-MM-DD，不填则不限日期'),
    ] = '',
    city: Annotated[
        str, Field(description='演唱会举办城市（仅 concert 类型使用，可选；未填时尝试使用 departure_city）'),
    ] = '',
    artist: Annotated[
        str, Field(description='演唱会艺人姓名（仅 concert 类型使用，支持模糊匹配）'),
    ] = '',
    limit: Annotated[
        int, Field(description='最多返回条数，默认 20，最大 50'),
    ] = 20,
) -> str:
    """查询火车、高铁、飞机票或演唱会门票。

    使用说明：
    - 火车/高铁：ticket_type 传 train（全部火车）或 high_speed/高铁/动车（仅高铁动车），
      必须同时提供 departure_city 和 arrival_city；例如北京到成都、2026-12-30。
    - 飞机：ticket_type 传 flight/飞机，必须同时提供 departure_city 和 arrival_city。
    - 演唱会：ticket_type 传 concert/演唱会，可选 city、artist、travel_date。
    - 返回 tickets 列表中的 id 是后续 book_ticket 使用的 ticket_id。

    Returns:
        str: JSON 字符串，包含 success、ticket_type、filters、count、tickets 等字段；
             失败时包含 success=false 和 error。
    """
    try:
        result = _query_tickets(
            ticket_type=ticket_type,
            departure_city=departure_city,
            arrival_city=arrival_city,
            travel_date=travel_date,
            city=city,
            artist=artist,
            limit=limit,
        )
        logger.info(
            'MCP 票务查询成功：类型=%s，返回 %d 条',
            result.get('ticket_type'), result.get('count', 0),
        )
        return safe_json_dumps({'success': True, **result})
    except TicketToolError as exc:
        logger.error('MCP 票务查询失败：%s', exc)
        return safe_json_dumps({'success': False, 'error': str(exc)})
    except Exception as exc:
        logger.error('MCP 票务查询异常：%s', exc)
        return safe_json_dumps({'success': False, 'error': f'查询票务异常：{exc}'})


@mcp.tool()
def book_ticket(
    ticket_type: Annotated[
        str, Field(description='票务类型：train/火车/高铁/动车、flight/飞机、concert/演唱会'),
    ],
    ticket_id: Annotated[
        int, Field(description='票务记录 id，来自 query_tickets 返回的 tickets[].id'),
    ],
    passenger_name: Annotated[
        str, Field(description='乘客/购票人姓名'),
    ],
    id_number: Annotated[
        str, Field(description='证件号码（身份证/护照等）'),
    ],
    phone: Annotated[
        str, Field(description='联系电话（可选）'),
    ] = '',
    quantity: Annotated[
        int, Field(description='购票数量，默认 1，必须大于 0 且不超过余票'),
    ] = 1,
) -> str:
    """预定火车、高铁、飞机票或演唱会门票。

    说明：
    - 调用前请先用 query_tickets 查询并确认 ticket_id、票价和余票；
    - 本工具会实际扣减余票并创建订单，请确认乘客姓名、证件号码和数量无误；
    - 预定在一个数据库事务中完成：SELECT ... FOR UPDATE 行锁 → 检查余票 → 扣减余票 → 写入订单；
      余票不足或发生异常时整个事务回滚，不会产生订单。

    Args:
        ticket_type: train/火车/高铁/动车、flight/飞机、concert/演唱会。
        ticket_id: query_tickets 返回的 tickets[].id。
        passenger_name: 乘客/购票人姓名。
        id_number: 证件号码。
        phone: 联系电话（可选）。
        quantity: 购票数量，默认 1。

    Returns:
        str: JSON 字符串，包含 success、order_no、ticket_name、quantity、unit_price、
             total_price、remaining_seats 等字段；失败时包含 success=false 和 error。
    """
    try:
        result = _book_ticket(
            ticket_type=ticket_type,
            ticket_id=ticket_id,
            passenger_name=passenger_name,
            id_number=id_number,
            phone=phone,
            quantity=quantity,
        )
        logger.info('MCP 票务预定成功：订单号=%s', result.get('order_no'))
        return safe_json_dumps({'success': True, 'message': '预定成功', **result})
    except TicketToolError as exc:
        logger.error('MCP 票务预定失败：%s', exc)
        return safe_json_dumps({'success': False, 'error': str(exc)})
    except Exception as exc:
        logger.error('MCP 票务预定异常：%s', exc)
        return safe_json_dumps({'success': False, 'error': f'预定票务异常：{exc}'})


def _run_streamable_http() -> None:
    """以 Streamable HTTP 方式启动票务 MCP 服务，默认监听 0.0.0.0:8001/mcp"""
    logger.info(
        '启动 SmartVoyage 票务 MCP Server（Streamable HTTP）：http://%s:%d%s（工具：query_tickets、book_ticket）',
        MCP_HOST, MCP_PORT, MCP_PATH,
    )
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
    try:
        _run_streamable_http()
    except KeyboardInterrupt:
        # Ctrl+C 手动停止服务时避免抛出整段 asyncio/CancelledError 堆栈，正常退出
        logger.info('SmartVoyage 票务 MCP Server 已停止')
