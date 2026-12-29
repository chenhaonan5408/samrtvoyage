"""
SmartVoyage MCP 服务器：旅行出行工具。

提供六个工具：
1. query_car_rentals：MySQL 精确查询租车（城市/日期/车型/座位/价格等）；
2. query_insurances：MySQL 精确查询保险产品；
3. query_tour_groups：Milvus 语义检索旅游团，并用 RAG 生成推荐说明；
4. book_car_rental：模拟预订租车（不写库、不扣库存、不收款）；
5. enroll_tour_group：模拟报名旅游团（校验名额但不扣减）；
6. purchase_insurance：模拟购买保险（不实际出单、不扣款）。

运行方式（Streamable HTTP）：
    python mcp_serve/mcp_travel_server.py

默认监听 0.0.0.0:8002，MCP 端点为 /mcp。可用环境变量覆盖：
    TRAVEL_MCP_HOST、TRAVEL_MCP_PORT、TRAVEL_MCP_PATH
也兼容通用变量 MCP_HOST、MCP_PORT、MCP_PATH（出行服务默认 8002，避免与
天气 MCP 的 8000、票务 MCP 的 8001 冲突）。
客户端连接地址示例：http://127.0.0.1:8002/mcp

运行前需要：
- MySQL 可连接（配置在 config.py）；
- Milvus 已启动且 tour_groups 集合已通过 sql/init_tour_group_rag.py 初始化；
- 当前进程环境变量 DASHSCOPE_API_KEY 可用（旅游团 Embedding 和 RAG 使用）。
"""

import inspect
import os
import sys
from typing import Annotated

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
from utils.travel_tool import (
    TravelToolError,
    book_car_rental as _book_car_rental,
    enroll_tour_group as _enroll_tour_group,
    purchase_insurance as _purchase_insurance,
    query_car_rentals as _query_car_rentals,
    query_insurances as _query_insurances,
    query_tour_groups as _query_tour_groups,
)


mcp = MCPServer(
    name='smartvoyage-travel',
    instructions=(
        'SmartVoyage 旅行出行服务：租车和保险使用 MySQL 精确查询，旅游团使用 '
        'Milvus 语义检索 + RAG 推荐。先调用对应 query_* 工具获取真实记录 id 和详情，'
        '再在用户确认后调用预定/报名/购买工具。所有预定类工具均为模拟：'
        '返回 simulated=true 时只是模拟成功，未写入数据库、未扣库存/名额、未收款，'
        '不要向用户宣称已完成真实交易。'
    ),
)

MCP_HOST = (
    os.environ.get('TRAVEL_MCP_HOST')
    or os.environ.get('MCP_HOST')
    or '0.0.0.0'
)
MCP_PORT = int(
    os.environ.get('TRAVEL_MCP_PORT')
    or os.environ.get('MCP_PORT')
    or '8002'
)
MCP_PATH = (
    os.environ.get('TRAVEL_MCP_PATH')
    or os.environ.get('MCP_PATH')
    or '/mcp'
)


@mcp.tool()
def query_car_rentals(
    pickup_city: Annotated[
        str, Field(description='取车城市，精确匹配（如 成都）；用户未指定时留空'),
    ] = '',
    pickup_date: Annotated[
        str, Field(description='取车日期，格式 YYYY-MM-DD；用户未指定时留空'),
    ] = '',
    return_city: Annotated[
        str, Field(description='还车城市，精确匹配；不填表示不限制'),
    ] = '',
    company: Annotated[
        str, Field(description='租车公司关键词，支持模糊匹配（如 神州、一嗨）'),
    ] = '',
    car_model: Annotated[
        str, Field(description='车型/车系关键词，支持模糊匹配（如 别克GL8、探岳）'),
    ] = '',
    car_type: Annotated[
        str, Field(description='车型类别：经济型、SUV、豪华型、MPV，可接受经济/豪华/商务车等常用说法'),
    ] = '',
    transmission: Annotated[
        str, Field(description='挡位：自动挡、手动挡（也接受 auto/manual）'),
    ] = '',
    min_seats: Annotated[
        int, Field(description='最少座位数，如 7 表示至少 7 座；0 表示不限', ge=0),
    ] = 0,
    max_price_per_day: Annotated[
        float, Field(description='每日租金上限（元）；0 表示不限价', ge=0),
    ] = 0,
    only_available: Annotated[
        bool, Field(description='是否只返回 total_available > 0 的可租记录，默认 True'),
    ] = True,
    limit: Annotated[
        int, Field(description='最多返回条数，默认 20，最大 50'),
    ] = 20,
) -> str:
    """用 MySQL 精确查询可租车辆。

    请把用户已经明确说出的取还城市、日期、车型类别、挡位、座位、价格转成参数；
    不确定的条件不要乱填。返回 car_rentals[].id 是后续 book_car_rental 的 rental_id。
    """
    try:
        result = _query_car_rentals(
            pickup_city=pickup_city,
            pickup_date=pickup_date,
            return_city=return_city,
            company=company,
            car_model=car_model,
            car_type=car_type,
            transmission=transmission,
            min_seats=min_seats,
            max_price_per_day=max_price_per_day,
            only_available=only_available,
            limit=limit,
        )
        logger.info('MCP 租车查询成功：返回 %d 条', result.get('count', 0))
        return safe_json_dumps({'success': True, **result})
    except TravelToolError as exc:
        logger.error('MCP 租车查询失败：%s', exc)
        return safe_json_dumps({'success': False, 'error': str(exc)})
    except Exception as exc:
        logger.error('MCP 租车查询异常：%s', exc)
        return safe_json_dumps({'success': False, 'error': f'查询租车异常：{exc}'})


@mcp.tool()
def query_insurances(
    insurance_type: Annotated[
        str, Field(description='保险类型：综合型、意外型、医疗型、境外型；可留空'),
    ] = '',
    company: Annotated[
        str, Field(description='保险公司关键词，支持模糊匹配'),
    ] = '',
    name: Annotated[
        str, Field(description='保险产品名称关键词，支持模糊匹配'),
    ] = '',
    coverage_keyword: Annotated[
        str, Field(description='保障内容关键词，匹配 coverage 字段（如 延误、行李、医疗）'),
    ] = '',
    max_price: Annotated[
        float, Field(description='价格上限（元）；0 表示不限价', ge=0),
    ] = 0,
    min_duration_days: Annotated[
        int, Field(description='保障天数下限，如 7 表示至少保障 7 天；0 表示不限', ge=0),
    ] = 0,
    min_max_coverage: Annotated[
        float, Field(description='最高保额下限（元），如 500000；0 表示不限', ge=0),
    ] = 0,
    requires_flight_delay: Annotated[
        bool, Field(description='是否要求包含航班延误保障（flight_delay=True），默认不要求'),
    ] = False,
    limit: Annotated[
        int, Field(description='最多返回条数，默认 20，最大 50'),
    ] = 20,
) -> str:
    """用 MySQL 精确查询保险产品。

    返回 insurances[].id 是后续 purchase_insurance 的 insurance_id；
    请基于返回的保障内容、保额和价格向用户解释，不要编造未列出的保障责任。
    """
    try:
        result = _query_insurances(
            insurance_type=insurance_type,
            company=company,
            name=name,
            coverage_keyword=coverage_keyword,
            max_price=max_price,
            min_duration_days=min_duration_days,
            min_max_coverage=min_max_coverage,
            requires_flight_delay=requires_flight_delay,
            limit=limit,
        )
        logger.info('MCP 保险查询成功：返回 %d 条', result.get('count', 0))
        return safe_json_dumps({'success': True, **result})
    except TravelToolError as exc:
        logger.error('MCP 保险查询失败：%s', exc)
        return safe_json_dumps({'success': False, 'error': str(exc)})
    except Exception as exc:
        logger.error('MCP 保险查询异常：%s', exc)
        return safe_json_dumps({'success': False, 'error': f'查询保险异常：{exc}'})


@mcp.tool()
def query_tour_groups(
    query: Annotated[
        str,
        Field(
            description='用户的自然语言旅游需求，要保留城市/风景/同行人/节奏/预算/'
                        '游玩偏好等语义信息，例如：下个月带父母去云南，想去雪山和古城，'
                        '6天左右，预算3500，不想太累'
        ),
    ],
    city: Annotated[
        str, Field(description='城市硬过滤（精确值，如 丽江、成都）；不确定或未提及时留空'),
    ] = '',
    days: Annotated[
        int, Field(description='行程天数精确过滤；0 表示不限', ge=0),
    ] = 0,
    max_price: Annotated[
        float, Field(description='旅游团价格上限（元）；0 表示不限', ge=0),
    ] = 0,
    min_seats: Annotated[
        int, Field(description='最少剩余名额，如 2 表示至少剩 2 个名额；0 表示不限', ge=0),
    ] = 0,
    limit: Annotated[
        int, Field(description='返回候选数量，默认 5，范围 1-10'),
    ] = 5,
) -> str:
    """用 Milvus 做旅游团语义检索，并按检索结果用 RAG 生成推荐说明。

    query 必须是自然语言需求，不要把各种偏好只塞进结构化参数。
    返回 answer（可直接读给用户）和 tours（结构化候选，含 tour_id、价格、名额、
    日期、亮点、相似度）；后续模拟报名使用 tours[].tour_id。
    """
    try:
        result = _query_tour_groups(
            query=query,
            city=city,
            days=days,
            max_price=max_price,
            min_seats=min_seats,
            limit=limit,
        )
        logger.info(
            'MCP 旅游团检索成功：返回 %d 条，answer_source=%s',
            result.get('count', 0), result.get('answer_source'),
        )
        return safe_json_dumps({'success': True, **result})
    except TravelToolError as exc:
        logger.error('MCP 旅游团检索失败：%s', exc)
        return safe_json_dumps({'success': False, 'error': str(exc)})
    except Exception as exc:
        logger.error('MCP 旅游团检索异常：%s', exc)
        return safe_json_dumps({'success': False, 'error': f'查询旅游团异常：{exc}'})


@mcp.tool()
def book_car_rental(
    rental_id: Annotated[
        int, Field(description='租车记录 id，来自 query_car_rentals 返回的 car_rentals[].id'),
    ],
    renter_name: Annotated[
        str, Field(description='租车人姓名'),
    ],
    phone: Annotated[
        str, Field(description='联系电话（可选，仅用于模拟回显）'),
    ] = '',
    rental_days: Annotated[
        int, Field(description='模拟租期天数，默认 1，仅用于估算租金', ge=1, le=365),
    ] = 1,
) -> str:
    """模拟预订车辆。

    会校验 rental_id 存在且 total_available > 0，并按日租金×租期估算费用；
    但不会扣减库存或写入订单。返回 simulated=true、模拟订单号等，请明确告知用户是模拟。
    """
    try:
        result = _book_car_rental(
            rental_id=rental_id,
            renter_name=renter_name,
            phone=phone,
            rental_days=rental_days,
        )
        logger.info('MCP 租车模拟预订成功：%s', result.get('order_no'))
        return safe_json_dumps({'success': True, **result})
    except TravelToolError as exc:
        logger.error('MCP 租车模拟预订失败：%s', exc)
        return safe_json_dumps({'success': False, 'error': str(exc)})
    except Exception as exc:
        logger.error('MCP 租车模拟预订异常：%s', exc)
        return safe_json_dumps({'success': False, 'error': f'预订租车异常：{exc}'})


@mcp.tool()
def enroll_tour_group(
    tour_id: Annotated[
        str, Field(description='旅游团团号，来自 query_tour_groups 的 tours[].tour_id，如 YN001'),
    ],
    contact_name: Annotated[
        str, Field(description='报名联系人姓名'),
    ],
    phone: Annotated[
        str, Field(description='联系电话（可选，仅用于模拟回显）'),
    ] = '',
    participants: Annotated[
        int, Field(description='报名人数，默认 1，不能超过剩余名额', ge=1, le=50),
    ] = 1,
) -> str:
    """模拟报名旅游团。

    会从 Milvus 读取该团的当前剩余名额并校验人数，计算估算团费；
    但不会扣减名额或写入订单。返回 simulated=true、模拟订单号等，请明确告知用户是模拟。
    """
    try:
        result = _enroll_tour_group(
            tour_id=tour_id,
            contact_name=contact_name,
            phone=phone,
            participants=participants,
        )
        logger.info('MCP 旅游团模拟报名成功：%s', result.get('order_no'))
        return safe_json_dumps({'success': True, **result})
    except TravelToolError as exc:
        logger.error('MCP 旅游团模拟报名失败：%s', exc)
        return safe_json_dumps({'success': False, 'error': str(exc)})
    except Exception as exc:
        logger.error('MCP 旅游团模拟报名异常：%s', exc)
        return safe_json_dumps({'success': False, 'error': f'报名旅游团异常：{exc}'})


@mcp.tool()
def purchase_insurance(
    insurance_id: Annotated[
        int, Field(description='保险产品 id，来自 query_insurances 返回的 insurances[].id'),
    ],
    insured_name: Annotated[
        str, Field(description='被保险人/投保人姓名'),
    ],
    phone: Annotated[
        str, Field(description='联系电话（可选，仅用于模拟回显）'),
    ] = '',
    quantity: Annotated[
        int, Field(description='购买份数，默认 1', ge=1, le=50),
    ] = 1,
) -> str:
    """模拟购买保险产品。

    会校验 insurance_id 存在并按价格估算总额；不会实际出单、扣款或写数据库。
    返回 simulated=true、模拟保单号等，请明确告知用户是模拟。
    """
    try:
        result = _purchase_insurance(
            insurance_id=insurance_id,
            insured_name=insured_name,
            phone=phone,
            quantity=quantity,
        )
        logger.info('MCP 保险模拟购买成功：%s', result.get('policy_no'))
        return safe_json_dumps({'success': True, **result})
    except TravelToolError as exc:
        logger.error('MCP 保险模拟购买失败：%s', exc)
        return safe_json_dumps({'success': False, 'error': str(exc)})
    except Exception as exc:
        logger.error('MCP 保险模拟购买异常：%s', exc)
        return safe_json_dumps({'success': False, 'error': f'购买保险异常：{exc}'})


def _run_streamable_http() -> None:
    """以 Streamable HTTP 方式启动出行 MCP 服务，默认 0.0.0.0:8002/mcp。"""
    logger.info(
        '启动 SmartVoyage 出行 MCP Server（Streamable HTTP）：http://%s:%d%s'
        '（工具：query_car_rentals、query_insurances、query_tour_groups、'
        'book_car_rental、enroll_tour_group、purchase_insurance）',
        MCP_HOST, MCP_PORT, MCP_PATH,
    )
    run_async = getattr(mcp, 'run_streamable_http_async', None)
    params = inspect.signature(run_async).parameters if run_async is not None else {}
    if 'host' in params and 'port' in params:
        # mcp 2.x：run() 会把 host/port/streamable_http_path 透传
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
        logger.info('SmartVoyage 出行 MCP Server 已停止')
