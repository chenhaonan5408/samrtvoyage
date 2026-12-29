"""
SmartVoyage 票务查询与预定工具

支持三类票务：
- train：火车票（train_tickets 表），车次以 G/D/C 开头时归类为高铁/动车，其余为普速列车；
- flight：飞机票（flight_tickets 表）；
- concert：演唱会门票（concert_tickets 表）。

数据库访问统一走 utils/db_pool.py 的 MySQL 连接池；查询使用参数化（预编译占位符）SQL；
预定使用事务 + SELECT ... FOR UPDATE 行锁，保证并发下余票扣减不会超卖，并写入 ticket_orders 订单表。
"""

import os
import secrets
import sys
import threading
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

# 兼容直接运行本文件以及被 MCP 服务导入
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from create_logger import logger
from utils.db_pool import get_connection

ORDERS_TABLE = 'ticket_orders'

# 票务类型别名 -> 实际票务表类型（高/普速筛选单独处理）
TICKET_TYPE_ALIASES = {
    'train': 'train',
    '火车': 'train',
    '火车票': 'train',
    '列车': 'train',
    '高铁': 'train',
    '高铁票': 'train',
    '动车': 'train',
    'high_speed': 'train',
    'high-speed': 'train',
    'hsr': 'train',
    'gaotie': 'train',
    '普速': 'train',
    '普通火车': 'train',
    '普通列车': 'train',
    'slow_train': 'train',
    'regular_train': 'train',
    'flight': 'flight',
    'plane': 'flight',
    '飞机': 'flight',
    '飞机票': 'flight',
    '航班': 'flight',
    '机票': 'flight',
    'concert': 'concert',
    '演唱会': 'concert',
    '演唱会门票': 'concert',
    '演出': 'concert',
    '演出票': 'concert',
}

# 火车类型筛选别名
HIGH_SPEED_ALIASES = {'高铁', '高铁票', '动车', 'high_speed', 'high-speed', 'hsr', 'gaotie'}
REGULAR_TRAIN_ALIASES = {'普速', '普通火车', '普通列车', 'slow_train', 'regular_train'}

_TABLE_BY_TYPE = {
    'train': 'train_tickets',
    'flight': 'flight_tickets',
    'concert': 'concert_tickets',
}

_ORDER_NO_PREFIX = {
    'train': 'TR',
    'flight': 'FL',
    'concert': 'CO',
}

# 票务订单表 DDL（与 sql/create_all_tables.sql 保持一致）
ORDERS_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS ticket_orders (
    id INT AUTO_INCREMENT PRIMARY KEY COMMENT '订单主键，自增',
    order_no VARCHAR(32) NOT NULL COMMENT '订单号',
    ticket_type VARCHAR(20) NOT NULL COMMENT '票务类型：train/flight/concert',
    ticket_id INT NOT NULL COMMENT '对应票务表的主键 id',
    ticket_name VARCHAR(50) NOT NULL COMMENT '车次/航班号/演出名称',
    detail VARCHAR(200) NOT NULL COMMENT '票务详情：席别/舱位/场馆等',
    passenger_name VARCHAR(50) NOT NULL COMMENT '乘客/购票人姓名',
    id_number VARCHAR(30) NOT NULL COMMENT '证件号码',
    phone VARCHAR(30) NOT NULL DEFAULT '' COMMENT '联系电话',
    quantity INT NOT NULL COMMENT '购票数量',
    unit_price DECIMAL(10, 2) NOT NULL COMMENT '单价',
    total_price DECIMAL(10, 2) NOT NULL COMMENT '总价',
    status VARCHAR(20) NOT NULL DEFAULT 'booked' COMMENT '订单状态：booked/cancelled',
    travel_time DATETIME NULL COMMENT '出发/开演时间',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '下单时间',
    UNIQUE KEY unique_order_no (order_no),
    INDEX idx_passenger (passenger_name),
    INDEX idx_ticket (ticket_type, ticket_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='票务预定订单表'
"""

_orders_table_ready = False
_orders_table_lock = threading.Lock()


class TicketToolError(Exception):
    """票务工具异常"""


def _normalize_ticket_type(ticket_type: str) -> Tuple[str, Optional[str]]:
    """
    将用户输入的票务类型归一化为 train / flight / concert。

    Returns:
        (type_key, train_filter)：
        - type_key: train / flight / concert；
        - train_filter: 仅 train 时可能为 'high_speed' / 'regular'，其余为 None。
    """
    raw = (ticket_type or '').strip()
    if not raw:
        raise TicketToolError('票务类型不能为空，请使用 train（火车/高铁）、flight（飞机）或 concert（演唱会）')

    key = raw.lower()
    type_key = TICKET_TYPE_ALIASES.get(key)
    if not type_key:
        raise TicketToolError(
            f'不支持的票务类型「{raw}」，可选：train/火车/高铁/动车、flight/飞机/航班、concert/演唱会'
        )

    train_filter: Optional[str] = None
    if type_key == 'train':
        if key in HIGH_SPEED_ALIASES:
            train_filter = 'high_speed'
        elif key in REGULAR_TRAIN_ALIASES:
            train_filter = 'regular'
    return type_key, train_filter


def _validate_travel_date(value: str) -> Optional[date]:
    """校验 YYYY-MM-DD 日期格式，空字符串表示不筛选日期"""
    text = (value or '').strip()
    if not text:
        return None
    try:
        return datetime.strptime(text, '%Y-%m-%d').date()
    except ValueError as exc:
        raise TicketToolError('日期格式错误，应为 YYYY-MM-DD，例如 2026-12-30') from exc


def _coerce_int(value: Any, field_name: str) -> int:
    """把入参转成整数，失败时抛出统一异常"""
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise TicketToolError(f'{field_name}必须是整数') from exc


def _require_text(value: Any, field_name: str, max_length: Optional[int] = None) -> str:
    """校验必填文本字段非空并限制长度"""
    text = str(value).strip() if value is not None else ''
    if not text:
        raise TicketToolError(f'{field_name}不能为空')
    if max_length is not None and len(text) > max_length:
        raise TicketToolError(f'{field_name}长度不能超过 {max_length} 个字符')
    return text


def _train_category(train_number: Any) -> str:
    """根据车次首字母判断高铁/动车或普速列车"""
    prefix = str(train_number or '')[:1].upper()
    return '高铁/动车' if prefix in ('G', 'D', 'C') else '普速列车'


def ensure_ticket_orders_table() -> None:
    """确保票务订单表存在（CREATE TABLE IF NOT EXISTS）"""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(ORDERS_TABLE_DDL)
        conn.commit()
        logger.info('票务订单表检查/创建完成：%s', ORDERS_TABLE)
    except Exception as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.error('创建票务订单表失败：%s', exc)
        raise TicketToolError(f'创建票务订单表失败：{exc}') from exc
    finally:
        conn.close()


def _ensure_orders_table_once() -> None:
    """每个进程只在首次预定前检查一次订单表，避免每次预定重复执行 DDL"""
    global _orders_table_ready
    if _orders_table_ready:
        return
    with _orders_table_lock:
        if _orders_table_ready:
            return
        ensure_ticket_orders_table()
        _orders_table_ready = True


def query_tickets(
    ticket_type: str,
    departure_city: str = '',
    arrival_city: str = '',
    travel_date: str = '',
    city: str = '',
    artist: str = '',
    limit: int = 20,
) -> Dict[str, Any]:
    """
    查询票务数据（火车/高铁/飞机/演唱会）。

    参数说明：
    - ticket_type：train/火车（全部火车）、高铁/动车（仅 G/D/C 车次）、flight/飞机、concert/演唱会；
    - departure_city / arrival_city：火车、飞机查询的出发/到达城市；
    - travel_date：YYYY-MM-DD，按出发日期（concert 按开演日期）筛选；
    - city / artist：演唱会举办城市、艺人（concert 类型使用）；
    - limit：最多返回条数，默认 20，范围 1~50。

    查询使用参数化 SQL，通过连接池借出连接，finally 中归还连接池。
    """
    type_key, train_filter = _normalize_ticket_type(ticket_type)
    date_value = _validate_travel_date(travel_date)
    limit_value = _coerce_int(limit, 'limit')
    if limit_value <= 0:
        raise TicketToolError('limit 必须大于 0')
    limit_value = min(limit_value, 50)

    params: List[Any] = []
    filters: Dict[str, Any] = {'ticket_type': type_key, 'limit': limit_value}

    if type_key == 'concert':
        event_city = (city or departure_city or '').strip()
        artist_text = (artist or '').strip()
        sql = (
            'SELECT id, artist, city, venue, start_time, end_time, ticket_type, '
            'total_seats, remaining_seats, price FROM concert_tickets'
        )
        conditions: List[str] = []
        if event_city:
            conditions.append('city = %s')
            params.append(event_city)
            filters['city'] = event_city
        if artist_text:
            conditions.append('artist LIKE %s')
            params.append(f'%{artist_text}%')
            filters['artist'] = artist_text
        if date_value is not None:
            conditions.append('DATE(start_time) = %s')
            params.append(date_value)
            filters['travel_date'] = date_value.strftime('%Y-%m-%d')
        if conditions:
            sql += ' WHERE ' + ' AND '.join(conditions)
        sql += ' ORDER BY start_time, id LIMIT %s'
        params.append(limit_value)
    else:
        departure = (departure_city or '').strip()
        arrival = (arrival_city or '').strip()
        if not departure or not arrival:
            raise TicketToolError('查询火车/飞机票需要同时提供出发城市和到达城市')

        if type_key == 'train':
            sql = (
                'SELECT id, departure_city, arrival_city, departure_time, arrival_time, '
                'train_number, seat_type, total_seats, remaining_seats, price FROM train_tickets'
            )
            filter_label = '全部火车'
        else:
            sql = (
                'SELECT id, departure_city, arrival_city, departure_time, arrival_time, '
                'flight_number, cabin_type, total_seats, remaining_seats, price FROM flight_tickets'
            )
            filter_label = None

        conditions = ['departure_city = %s', 'arrival_city = %s']
        params.extend([departure, arrival])
        filters['departure_city'] = departure
        filters['arrival_city'] = arrival

        if date_value is not None:
            conditions.append('DATE(departure_time) = %s')
            params.append(date_value)
            filters['travel_date'] = date_value.strftime('%Y-%m-%d')

        if type_key == 'train' and train_filter == 'high_speed':
            conditions.append("UPPER(LEFT(train_number, 1)) IN ('G', 'D', 'C')")
            filter_label = '高铁/动车'
        elif type_key == 'train' and train_filter == 'regular':
            conditions.append("UPPER(LEFT(train_number, 1)) NOT IN ('G', 'D', 'C')")
            filter_label = '普速列车'

        if filter_label is not None:
            filters['train_type'] = filter_label

        sql += ' WHERE ' + ' AND '.join(conditions)
        if type_key == 'train':
            sql += ' ORDER BY departure_time, train_number, id LIMIT %s'
        else:
            sql += ' ORDER BY departure_time, flight_number, id LIMIT %s'
        params.append(limit_value)

    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(sql, tuple(params))
            rows = list(cursor.fetchall())
    except Exception as exc:
        logger.error('票务查询失败：类型=%s，%s', type_key, exc)
        raise TicketToolError(f'票务查询失败：{exc}') from exc
    finally:
        conn.close()

    if type_key == 'train':
        for row in rows:
            row['train_type'] = _train_category(row.get('train_number'))

    logger.info('票务查询成功：类型=%s，条件=%s，返回 %d 条', type_key, filters, len(rows))
    return {
        'ticket_type': type_key,
        'filters': filters,
        'count': len(rows),
        'tickets': rows,
    }


def _build_order_ticket_info(type_key: str, row: Dict[str, Any]) -> Tuple[str, str, Any]:
    """从票务记录中提取订单摘要：车次/航班/艺人、详情、出发/开演时间"""
    if type_key == 'train':
        name = str(row.get('train_number') or '')
        detail = f"{row.get('seat_type', '')} {row.get('departure_city', '')}→{row.get('arrival_city', '')}"
        travel_time = row.get('departure_time')
    elif type_key == 'flight':
        name = str(row.get('flight_number') or '')
        detail = f"{row.get('cabin_type', '')} {row.get('departure_city', '')}→{row.get('arrival_city', '')}"
        travel_time = row.get('departure_time')
    else:
        name = str(row.get('artist') or '') + '演唱会'
        detail = f"{row.get('venue', '')} / {row.get('ticket_type', '')}"
        travel_time = row.get('start_time')
    return name[:50], detail[:200], travel_time


def _generate_order_no(type_key: str) -> str:
    """生成订单号：类型前缀 + 时间 + 6 位随机十六进制"""
    prefix = _ORDER_NO_PREFIX.get(type_key, 'TK')
    return prefix + datetime.now().strftime('%Y%m%d%H%M%S') + secrets.token_hex(3).upper()


def book_ticket(
    ticket_type: str,
    ticket_id: int,
    passenger_name: str,
    id_number: str,
    phone: str = '',
    quantity: int = 1,
) -> Dict[str, Any]:
    """
    预定票务：校验余票 → 行锁扣减余票 → 创建订单，整个过程在一个事务中完成。

    参数说明：
    - ticket_type：train/火车/高铁/动车、flight/飞机、concert/演唱会；
    - ticket_id：查询结果 tickets[].id；
    - passenger_name：乘客姓名；
    - id_number：证件号码；
    - phone：联系电话（可选）；
    - quantity：购票数量，默认 1，必须大于 0。

    返回订单信息；失败时抛出 TicketToolError（不扣减余票、不产生订单）。
    """
    type_key, _ = _normalize_ticket_type(ticket_type)
    table_name = _TABLE_BY_TYPE[type_key]
    ticket_id_value = _coerce_int(ticket_id, 'ticket_id')
    quantity_value = _coerce_int(quantity, 'quantity')
    if ticket_id_value <= 0:
        raise TicketToolError('ticket_id 必须大于 0')
    if quantity_value <= 0:
        raise TicketToolError('购票数量必须大于 0')

    passenger = _require_text(passenger_name, '乘客姓名', max_length=50)
    id_no = _require_text(id_number, '证件号码', max_length=30)
    phone_text = str(phone).strip() if phone is not None else ''
    if len(phone_text) > 30:
        raise TicketToolError('联系电话长度不能超过 30 个字符')

    _ensure_orders_table_once()

    conn = get_connection()
    try:
        conn.begin()
        with conn.cursor() as cursor:
            # 行锁锁定该票务记录，防止并发预定导致超卖
            cursor.execute(
                f'SELECT * FROM {table_name} WHERE id = %s FOR UPDATE',
                (ticket_id_value,),
            )
            row = cursor.fetchone()
            if not row:
                raise TicketToolError(f'未找到票务记录：{type_key} id={ticket_id_value}')

            remaining = int(row.get('remaining_seats') or 0)
            if remaining < quantity_value:
                raise TicketToolError(
                    f'余票不足：{type_key} id={ticket_id_value} 当前仅剩 {remaining} 张，'
                    f'无法预定 {quantity_value} 张'
                )

            cursor.execute(
                f'UPDATE {table_name} SET remaining_seats = remaining_seats - %s '
                f'WHERE id = %s AND remaining_seats >= %s',
                (quantity_value, ticket_id_value, quantity_value),
            )
            if cursor.rowcount != 1:
                raise TicketToolError('余票不足或票务记录状态已变化，预定失败')

            ticket_name, detail, travel_time = _build_order_ticket_info(type_key, row)
            unit_price = Decimal(str(row.get('price')))
            total_price = unit_price * quantity_value
            order_no = _generate_order_no(type_key)

            cursor.execute(
                """
                INSERT INTO ticket_orders
                    (order_no, ticket_type, ticket_id, ticket_name, detail,
                     passenger_name, id_number, phone, quantity,
                     unit_price, total_price, status, travel_time)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    order_no, type_key, ticket_id_value, ticket_name, detail,
                    passenger, id_no, phone_text, quantity_value,
                    unit_price, total_price, 'booked', travel_time,
                ),
            )
        conn.commit()
        logger.info(
            '票务预定成功：订单号=%s，类型=%s，票务ID=%d，数量=%d，乘客=%s',
            order_no, type_key, ticket_id_value, quantity_value, passenger,
        )
        return {
            'order_no': order_no,
            'ticket_type': type_key,
            'ticket_id': ticket_id_value,
            'ticket_name': ticket_name,
            'detail': detail,
            'passenger_name': passenger,
            'id_number': id_no,
            'phone': phone_text,
            'quantity': quantity_value,
            'unit_price': unit_price,
            'total_price': total_price,
            'remaining_seats': remaining - quantity_value,
            'status': 'booked',
            'travel_time': travel_time,
        }
    except TicketToolError:
        conn.rollback()
        raise
    except Exception as exc:
        conn.rollback()
        logger.error('票务预定失败：类型=%s，票务ID=%d，%s', type_key, ticket_id_value, exc)
        raise TicketToolError(f'票务预定失败：{exc}') from exc
    finally:
        conn.close()
