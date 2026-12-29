"""
SmartVoyage 出行工具核心实现。

- 租车查询、保险查询：使用 MySQL 参数化 SQL，返回数据库中的精确记录；
- 旅游团查询：委托 utils.tour_group_rag 做 Milvus 语义检索 + RAG；
- 三个预定/报名/购买工具：仅做业务规则校验并生成模拟单号，不写数据库、
  不扣库存、不扣名额、不收款，结果统一带 ``simulated: True``。

MCP 服务器 mcp_serve/mcp_travel_server.py 负责给这些函数加上工具协议封装。
"""

from __future__ import annotations

import math
import secrets
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List

from config import Config
from create_logger import logger
from utils.db_pool import get_connection
from utils.tour_group_rag import (
    TourGroupRagError,
    get_tour_group,
    query_tour_groups as _rag_query_tour_groups,
)


class TravelToolError(ValueError):
    """出行工具的参数校验或业务处理错误。"""


conf = Config()
# _CENT 是金额计算统一保留两位小数的精度；_MAX_LIMIT 防止单次列表查询返回过多行。
_CENT = Decimal('0.01')
_MAX_LIMIT = 50

# 下面的别名表把用户常用的口语/英文写法映射到 MySQL 中存储的规范值；
# *_VALID_* 集合用于最终校验，保证筛选条件里的值一定能在数据库中匹配。
_CAR_TYPE_ALIASES = {
    '经济': '经济型',
    '经济型': '经济型',
    '经济车': '经济型',
    'economy': '经济型',
    'suv': 'SUV',
    '豪华': '豪华型',
    '豪华型': '豪华型',
    '豪华车': '豪华型',
    'luxury': '豪华型',
    'mpv': 'MPV',
    '商务车': 'MPV',
    '七座商务车': 'MPV',
}
_VALID_CAR_TYPES = {'经济型', 'SUV', '豪华型', 'MPV'}

# 挡位别名：用户说“自动”或 auto，都归一化为“自动挡”。
_TRANSMISSION_ALIASES = {
    '自动': '自动挡',
    '自动挡': '自动挡',
    'auto': '自动挡',
    'automatic': '自动挡',
    '手动': '手动挡',
    '手动挡': '手动挡',
    'manual': '手动挡',
}
_VALID_TRANSMISSIONS = {'自动挡', '手动挡'}

# 保险类型别名：覆盖“综合险/意外险”等简称，再映射到数据库的四种保险类型。
_INSURANCE_TYPE_ALIASES = {
    '综合': '综合型',
    '综合型': '综合型',
    '综合险': '综合型',
    '意外': '意外型',
    '意外型': '意外型',
    '意外险': '意外型',
    '医疗': '医疗型',
    '医疗型': '医疗型',
    '医疗险': '医疗型',
    '境外': '境外型',
    '境外型': '境外型',
    '境外险': '境外型',
}
_VALID_INSURANCE_TYPES = {'综合型', '意外型', '医疗型', '境外型'}


def _as_int(value: Any, field: str) -> int:
    """严格转成 int；允许整数值的 float 和带空白的整数字符串，拒绝 bool。"""

    if isinstance(value, bool):
        raise TravelToolError(f'{field} 必须是整数')
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip():
        try:
            return int(value.strip())
        except ValueError:
            pass
    raise TravelToolError(f'{field} 必须是整数')


def _nonnegative_number(value: Any, field: str) -> float:
    """转成有限且非负的 float；0 表示“不限”，非法值抛 ``TravelToolError``。"""

    if isinstance(value, bool):
        raise TravelToolError(f'{field} 必须是数字')
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TravelToolError(f'{field} 必须是数字') from exc
    if not math.isfinite(number):
        raise TravelToolError(f'{field} 必须是有限数字')
    if number < 0:
        raise TravelToolError(f'{field} 不能小于 0（0 表示不限）')
    return number


def _as_bool(value: Any, field: str) -> bool:
    """宽松解析 MCP 传来的布尔值：接受 bool、0/1 及 true/false/yes/no/是/否。

    其他值一律报错，避免把任意非空字符串误判为 True。
    """

    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {'true', '1', 'yes', 'y', '是'}:
            return True
        if lowered in {'false', '0', 'no', 'n', '否'}:
            return False
    raise TravelToolError(f'{field} 必须是布尔值')


def _required_text(value: Any, field: str, max_length: int = 100) -> str:
    """校验必填文本并返回去除首尾空白、长度受限的字符串。"""

    if not isinstance(value, str) or not value.strip():
        raise TravelToolError(f'{field} 不能为空')
    text = value.strip()
    if len(text) > max_length:
        raise TravelToolError(f'{field} 长度不能超过 {max_length} 个字符')
    return text


def _optional_text(value: Any, field: str, max_length: int = 100) -> str:
    """校验可选文本；None 返回空串，非字符串或超长则抛错。"""

    if value is None:
        return ''
    if not isinstance(value, str):
        raise TravelToolError(f'{field} 必须是字符串')
    text = value.strip()
    if len(text) > max_length:
        raise TravelToolError(f'{field} 长度不能超过 {max_length} 个字符')
    return text


def _parse_date(value: Any, field: str) -> date | None:
    """解析可选的 YYYY-MM-DD 日期；空值返回 None，非法格式给出示例。"""

    text = _optional_text(value, field, 20)
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise TravelToolError(f'{field} 格式无效，请使用 YYYY-MM-DD，例如 2026-12-30') from exc


def _normalise_car_type(value: Any) -> str:
    """把车型别名（经济车/SUV/七座商务车等）规范为数据库的四种 car_type。"""

    text = _optional_text(value, 'car_type', 20)
    if not text:
        return ''
    normalised = _CAR_TYPE_ALIASES.get(text.lower(), text)
    if normalised not in _VALID_CAR_TYPES:
        raise TravelToolError('car_type 仅支持：经济型、SUV、豪华型、MPV（也接受常用别名）')
    return normalised


def _normalise_transmission(value: Any) -> str:
    """把 auto/自动/自动挡等别名规范为数据库使用的“自动挡”或“手动挡”。"""

    text = _optional_text(value, 'transmission', 20)
    if not text:
        return ''
    normalised = _TRANSMISSION_ALIASES.get(text.lower(), text)
    if normalised not in _VALID_TRANSMISSIONS:
        raise TravelToolError('transmission 仅支持：自动挡、手动挡（也接受 auto/manual）')
    return normalised


def _normalise_insurance_type(value: Any) -> str:
    """把综合险/意外险等别名规范为数据库使用的四种保险类型。"""

    text = _optional_text(value, 'insurance_type', 20)
    if not text:
        return ''
    normalised = _INSURANCE_TYPE_ALIASES.get(text.lower(), text)
    if normalised not in _VALID_INSURANCE_TYPES:
        raise TravelToolError('insurance_type 仅支持：综合型、意外型、医疗型、境外型')
    return normalised


def _limit(value: Any, maximum: int = _MAX_LIMIT) -> int:
    """校验 MCP 的 limit 为正整数，并封顶到 ``maximum`` 防止一次返回过多记录。"""

    limit = _as_int(value, 'limit')
    if limit <= 0:
        raise TravelToolError('limit 必须大于 0')
    return min(limit, maximum)


def _query_rows(sql: str, params: List[Any], error_message: str) -> List[Dict[str, Any]]:
    """执行只读 SQL；连接由连接池提供，finally 中归还。"""
    conn = None
    try:
        conn = get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(sql, params)
            return list(cursor.fetchall())
        finally:
            cursor.close()
    except Exception as exc:
        logger.exception('%s：%s', error_message, exc)
        raise TravelToolError(f'{error_message}：{exc}') from exc
    finally:
        if conn is not None:
            conn.close()


def _query_one(sql: str, params: List[Any], error_message: str) -> Dict[str, Any] | None:
    """执行只读查询并返回第一行；没有结果时返回 None，供报名/购买前校验。"""

    rows = _query_rows(sql, params, error_message)
    return rows[0] if rows else None


def _money(value: Any) -> Decimal:
    """把数据库价格转成保留两位小数的 Decimal，使用四舍五入避免浮点误差。"""

    try:
        return Decimal(str(value)).quantize(_CENT, rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise TravelToolError('价格数据格式异常，无法计算金额') from exc


def _simulated_order_no(prefix: str) -> str:
    """生成演示用单号：前缀 + 本地时间到秒 + 6 位随机十六进制字符。"""

    return f"{prefix}{datetime.now().strftime('%Y%m%d%H%M%S')}{secrets.token_hex(3).upper()}"


_CAR_COLUMNS = (
    'id, company, pickup_city, return_city, pickup_date, car_type, car_model, '
    'price_per_day, total_available, transmission, seats, deposit, created_at'
)
_INSURANCE_COLUMNS = (
    'id, insurance_type, name, company, coverage, price, duration_days, '
    'max_coverage, medical_coverage, baggage_coverage, flight_delay, created_at'
)


def query_car_rentals(
    pickup_city: str = '',
    pickup_date: str = '',
    return_city: str = '',
    company: str = '',
    car_model: str = '',
    car_type: str = '',
    transmission: str = '',
    min_seats: int = 0,
    max_price_per_day: float = 0,
    only_available: bool = True,
    limit: int = 20,
) -> Dict[str, Any]:
    """用 MySQL 精确查询租车记录，不调用 Embedding/Milvus。

    文本字段 company/car_model 做模糊匹配，城市、日期、车型、挡位做精确过滤；
    min_seats 表示座位数下限，max_price_per_day=0 表示不限价。
    """
    pickup_city = _optional_text(pickup_city, 'pickup_city', 50)
    pickup_date_value = _parse_date(pickup_date, 'pickup_date')
    return_city = _optional_text(return_city, 'return_city', 50)
    company = _optional_text(company, 'company', 50)
    car_model = _optional_text(car_model, 'car_model', 50)
    car_type = _normalise_car_type(car_type)
    transmission = _normalise_transmission(transmission)
    min_seats = _as_int(min_seats, 'min_seats')
    max_price_per_day = _nonnegative_number(max_price_per_day, 'max_price_per_day')
    available_only = _as_bool(only_available, 'only_available')
    limit = _limit(limit)
    if min_seats < 0:
        raise TravelToolError('min_seats 不能小于 0')

    where: List[str] = []
    params: List[Any] = []
    filters: Dict[str, Any] = {'limit': limit, 'only_available': available_only}
    if pickup_city:
        where.append('pickup_city = %s')
        params.append(pickup_city)
        filters['pickup_city'] = pickup_city
    if pickup_date_value:
        where.append('pickup_date = %s')
        params.append(pickup_date_value)
        filters['pickup_date'] = pickup_date_value.isoformat()
    if return_city:
        where.append('return_city = %s')
        params.append(return_city)
        filters['return_city'] = return_city
    if company:
        where.append('company LIKE %s')
        params.append(f'%{company}%')
        filters['company'] = company
    if car_model:
        where.append('car_model LIKE %s')
        params.append(f'%{car_model}%')
        filters['car_model'] = car_model
    if car_type:
        where.append('car_type = %s')
        params.append(car_type)
        filters['car_type'] = car_type
    if transmission:
        where.append('transmission = %s')
        params.append(transmission)
        filters['transmission'] = transmission
    if min_seats:
        where.append('seats >= %s')
        params.append(min_seats)
        filters['min_seats'] = min_seats
    if max_price_per_day:
        where.append('price_per_day <= %s')
        params.append(max_price_per_day)
        filters['max_price_per_day'] = max_price_per_day
    if available_only:
        where.append('total_available > 0')

    sql = f"SELECT {_CAR_COLUMNS} FROM car_rentals"
    if where:
        sql += ' WHERE ' + ' AND '.join(where)
    sql += ' ORDER BY price_per_day ASC, pickup_date ASC, id ASC LIMIT %s'
    params.append(limit)
    rows = _query_rows(sql, params, '查询租车信息失败')
    logger.info('MySQL 租车查询成功：返回 %d 条', len(rows))
    return {'filters': filters, 'count': len(rows), 'car_rentals': rows}


def query_insurances(
    insurance_type: str = '',
    company: str = '',
    name: str = '',
    coverage_keyword: str = '',
    max_price: float = 0,
    min_duration_days: int = 0,
    min_max_coverage: float = 0,
    requires_flight_delay: bool = False,
    limit: int = 20,
) -> Dict[str, Any]:
    """用 MySQL 精确查询保险产品，不调用 Embedding/Milvus。"""
    insurance_type = _normalise_insurance_type(insurance_type)
    company = _optional_text(company, 'company', 50)
    name = _optional_text(name, 'name', 100)
    coverage_keyword = _optional_text(coverage_keyword, 'coverage_keyword', 100)
    max_price = _nonnegative_number(max_price, 'max_price')
    min_duration_days = _as_int(min_duration_days, 'min_duration_days')
    min_max_coverage = _nonnegative_number(min_max_coverage, 'min_max_coverage')
    requires_flight_delay = _as_bool(requires_flight_delay, 'requires_flight_delay')
    limit = _limit(limit)
    if min_duration_days < 0:
        raise TravelToolError('min_duration_days 不能小于 0')

    where: List[str] = []
    params: List[Any] = []
    filters: Dict[str, Any] = {
        'limit': limit,
        'requires_flight_delay': requires_flight_delay,
    }
    if insurance_type:
        where.append('insurance_type = %s')
        params.append(insurance_type)
        filters['insurance_type'] = insurance_type
    if company:
        where.append('company LIKE %s')
        params.append(f'%{company}%')
        filters['company'] = company
    if name:
        where.append('name LIKE %s')
        params.append(f'%{name}%')
        filters['name'] = name
    if coverage_keyword:
        where.append('coverage LIKE %s')
        params.append(f'%{coverage_keyword}%')
        filters['coverage_keyword'] = coverage_keyword
    if max_price:
        where.append('price <= %s')
        params.append(max_price)
        filters['max_price'] = max_price
    if min_duration_days:
        where.append('duration_days >= %s')
        params.append(min_duration_days)
        filters['min_duration_days'] = min_duration_days
    if min_max_coverage:
        where.append('max_coverage >= %s')
        params.append(min_max_coverage)
        filters['min_max_coverage'] = min_max_coverage
    if requires_flight_delay:
        where.append('flight_delay = TRUE')

    sql = f"SELECT {_INSURANCE_COLUMNS} FROM insurances"
    if where:
        sql += ' WHERE ' + ' AND '.join(where)
    sql += ' ORDER BY price ASC, duration_days ASC, id ASC LIMIT %s'
    params.append(limit)
    rows = _query_rows(sql, params, '查询保险信息失败')
    logger.info('MySQL 保险查询成功：返回 %d 条', len(rows))
    return {'filters': filters, 'count': len(rows), 'insurances': rows}


def query_tour_groups(
    query: str,
    city: str = '',
    days: int = 0,
    max_price: float = 0,
    min_seats: int = 0,
    limit: int = 5,
) -> Dict[str, Any]:
    """Milvus 语义检索旅游团，并返回 RAG 推荐说明。"""
    try:
        return _rag_query_tour_groups(
            query=query,
            city=city,
            days=days,
            max_price=max_price,
            min_seats=min_seats,
            limit=limit,
            generate_answer=True,
        )
    except TourGroupRagError as exc:
        raise TravelToolError(str(exc)) from exc


def book_car_rental(
    rental_id: int,
    renter_name: str,
    phone: str = '',
    rental_days: int = 1,
) -> Dict[str, Any]:
    """模拟预定租车：校验记录存在且有车，只生成模拟单号，不修改数据库。"""
    rental_id = _as_int(rental_id, 'rental_id')
    if rental_id <= 0:
        raise TravelToolError('rental_id 必须是查询结果中的正整数 id')
    renter_name = _required_text(renter_name, 'renter_name', 50)
    phone = _optional_text(phone, 'phone', 30)
    rental_days = _as_int(rental_days, 'rental_days')
    if rental_days < 1 or rental_days > 365:
        raise TravelToolError('rental_days 必须在 1 到 365 之间')

    row = _query_one(
        f'SELECT {_CAR_COLUMNS} FROM car_rentals WHERE id = %s',
        [rental_id],
        '查询租车记录失败',
    )
    if row is None:
        raise TravelToolError(f'未找到 id={rental_id} 的租车记录，请先调用 query_car_rentals')
    available = int(row.get('total_available') or 0)
    if available <= 0:
        raise TravelToolError(f'id={rental_id} 的车辆当前已租满，无法模拟预订')

    unit_price = _money(row['price_per_day'])
    rental_fee = (unit_price * rental_days).quantize(_CENT, rounding=ROUND_HALF_UP)
    deposit = _money(row.get('deposit') or 0)
    order_no = _simulated_order_no('CAR')
    logger.info('租车模拟预订成功：订单号=%s rental_id=%s', order_no, rental_id)
    return {
        'simulated': True,
        'status': 'simulated_booked',
        'message': '租车模拟预订成功：未实际扣减库存、未创建真实订单、未收款。',
        'order_no': order_no,
        'rental_id': rental_id,
        'company': row.get('company'),
        'car_model': row.get('car_model'),
        'car_type': row.get('car_type'),
        'pickup_city': row.get('pickup_city'),
        'return_city': row.get('return_city'),
        'pickup_date': row.get('pickup_date'),
        'transmission': row.get('transmission'),
        'seats': row.get('seats'),
        'rental_days': rental_days,
        'unit_price_per_day': unit_price,
        'rental_fee': rental_fee,
        'deposit': deposit,
        'renter_name': renter_name,
        'phone': phone,
        'remaining_available': available,
    }


def enroll_tour_group(
    tour_id: str,
    contact_name: str,
    phone: str = '',
    participants: int = 1,
) -> Dict[str, Any]:
    """模拟报名旅游团：从 Milvus 读取当前名额并校验，不扣名额、不写订单。"""
    tour_id = _required_text(tour_id, 'tour_id', 20)
    contact_name = _required_text(contact_name, 'contact_name', 50)
    phone = _optional_text(phone, 'phone', 30)
    participants = _as_int(participants, 'participants')
    if participants < 1 or participants > 50:
        raise TravelToolError('participants 必须在 1 到 50 之间')

    try:
        tour = get_tour_group(tour_id)
    except TourGroupRagError as exc:
        raise TravelToolError(str(exc)) from exc

    remaining = int(tour.get('remaining_seats') or 0)
    if remaining < participants:
        raise TravelToolError(
            f'旅游团 {tour_id} 剩余名额不足：仅剩 {remaining} 个，无法报名 {participants} 人'
        )
    unit_price = _money(tour.get('price') or 0)
    total_price = (unit_price * participants).quantize(_CENT, rounding=ROUND_HALF_UP)
    order_no = _simulated_order_no('TOUR')
    logger.info('旅游团模拟报名成功：订单号=%s tour_id=%s', order_no, tour_id)
    return {
        'simulated': True,
        'status': 'simulated_enrolled',
        'message': '旅游团模拟报名成功：未实际占用名额、未创建真实订单、未收款。',
        'order_no': order_no,
        'tour_id': tour_id,
        'tour_name': tour.get('tour_name'),
        'city': tour.get('city'),
        'agency': tour.get('agency'),
        'days': tour.get('days'),
        'departure_dates': tour.get('departure_dates') or [],
        'participants': participants,
        'unit_price': unit_price,
        'total_price': total_price,
        'remaining_seats': remaining,
        'contact_name': contact_name,
        'phone': phone,
    }


def purchase_insurance(
    insurance_id: int,
    insured_name: str,
    phone: str = '',
    quantity: int = 1,
) -> Dict[str, Any]:
    """模拟购买保险：校验产品存在并估算价格，只生成模拟保单号。"""
    insurance_id = _as_int(insurance_id, 'insurance_id')
    if insurance_id <= 0:
        raise TravelToolError('insurance_id 必须是查询结果中的正整数 id')
    insured_name = _required_text(insured_name, 'insured_name', 50)
    phone = _optional_text(phone, 'phone', 30)
    quantity = _as_int(quantity, 'quantity')
    if quantity < 1 or quantity > 50:
        raise TravelToolError('quantity 必须在 1 到 50 之间')

    row = _query_one(
        f'SELECT {_INSURANCE_COLUMNS} FROM insurances WHERE id = %s',
        [insurance_id],
        '查询保险产品失败',
    )
    if row is None:
        raise TravelToolError(
            f'未找到 id={insurance_id} 的保险产品，请先调用 query_insurances'
        )

    unit_price = _money(row['price'])
    total_price = (unit_price * quantity).quantize(_CENT, rounding=ROUND_HALF_UP)
    policy_no = _simulated_order_no('INS')
    logger.info('保险模拟购买成功：模拟保单号=%s insurance_id=%s', policy_no, insurance_id)
    return {
        'simulated': True,
        'status': 'simulated_purchased',
        'message': '保险模拟购买成功：未实际出具保单、未扣款、未创建真实订单。',
        'policy_no': policy_no,
        'insurance_id': insurance_id,
        'insurance_name': row.get('name'),
        'insurance_type': row.get('insurance_type'),
        'company': row.get('company'),
        'duration_days': row.get('duration_days'),
        'max_coverage': row.get('max_coverage'),
        'flight_delay': row.get('flight_delay'),
        'quantity': quantity,
        'unit_price': unit_price,
        'total_price': total_price,
        'insured_name': insured_name,
        'phone': phone,
    }


__all__ = [
    'TravelToolError',
    'query_car_rentals',
    'query_insurances',
    'query_tour_groups',
    'book_car_rental',
    'enroll_tour_group',
    'purchase_insurance',
]
