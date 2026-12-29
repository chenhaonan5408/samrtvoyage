"""
SmartVoyage 天气查询工具

需求：用户查询天气时，优先从本地 weather_data 表读取；没有数据时调用和风天气 30 天预报接口
抓取并写入数据库；数据更新时间超过 12 小时后重新抓取并更新。

思路步骤：
1. 从 config.py 读取数据库与和风天气配置（城市、城市 ID、API Key、接口地址等）
2. 查询 weather_data 表中该城市的数据
3. 无数据 → 调用和风天气 /v7/weather/30d 接口抓取近 30 天预报
4. 有数据但 update_time 超过 12 小时 → 重新抓取并更新数据库
5. 数据仍在有效期内 → 直接返回数据库中的数据
6. 请求头声明 Accept-Encoding: gzip，判断响应是否为 gzip 压缩并解压
7. 抓取、写入数据库的成功或失败都通过项目日志记录
8. 对外提供 query_weather()（格式化文本，供智能体工具调用）和 get_weather_rows()（结构化数据）
"""

import gzip
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

# 兼容直接运行本文件（python utils/weather_tool.py）与被 MCP 服务等其他模块导入
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config import Config
from create_logger import logger
from utils.db_pool import get_connection as _get_pooled_connection

conf = Config()

# 天气数据表名
WEATHER_TABLE = 'weather_data'
# 数据有效期（小时），超过后重新抓取
REFRESH_INTERVAL_HOURS = 12
# 接口超时时间（秒）
API_TIMEOUT = 15
# 和风天气返回的时间为北京时间（Asia/Shanghai）
TZ_SHANGHAI = timezone(timedelta(hours=8))

# 写入 weather_data 表的字段顺序
WEATHER_FIELDS = [
    'city', 'fx_date', 'sunrise', 'sunset', 'moonrise', 'moonset',
    'moon_phase', 'moon_phase_icon', 'temp_max', 'temp_min',
    'icon_day', 'text_day', 'icon_night', 'text_night',
    'wind360_day', 'wind_dir_day', 'wind_scale_day', 'wind_speed_day',
    'wind360_night', 'wind_dir_night', 'wind_scale_night', 'wind_speed_night',
    'precip', 'uv_index', 'humidity', 'pressure', 'vis', 'cloud', 'update_time',
]


class WeatherToolError(Exception):
    """天气工具异常"""


# ==================== 数值转换 ====================

def _to_int(value, default=None):
    """把接口返回的字符串数值转为 int，兼容 '<3'、'1-3' 等写法，无法转换时返回默认值"""
    if value is None or value == '':
        return default
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        match = re.search(r'-?\d+', str(value))
        return int(match.group()) if match else default


def _to_float(value, default=None):
    """把接口返回的字符串数值转为 float，无法转换时返回默认值"""
    if value is None or value == '':
        return default
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        match = re.search(r'-?\d+(?:\.\d+)?', str(value))
        return float(match.group()) if match else default


def _parse_update_time(value):
    """解析和风天气返回的 updateTime（如 2026-12-29T00:01+08:00）为本地时间"""
    if value:
        try:
            dt = datetime.fromisoformat(value)
            if dt.tzinfo is not None:
                dt = dt.astimezone(TZ_SHANGHAI).replace(tzinfo=None)
            return dt
        except (TypeError, ValueError):
            pass
    return datetime.now()


# ==================== 数据库操作 ====================

def _get_connection():
    """从 MySQL 连接池借出一个连接（使用完 close() 归还连接池）"""
    try:
        return _get_pooled_connection()
    except Exception as exc:
        logger.error('数据库连接池获取连接失败：%s', exc)
        raise WeatherToolError(f'数据库连接失败：{exc}') from exc


def query_weather_from_db(city: str) -> List[Dict[str, Any]]:
    """
    通过参数化（预编译占位符）SQL 查询数据库中该城市的所有天气数据（按日期升序）。

    使用 pymysql 的 %s 占位符传参，避免 SQL 注入；返回字典列表。
    """
    conn = _get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                f'SELECT * FROM {WEATHER_TABLE} WHERE city = %s ORDER BY fx_date',
                (city,),
            )
            return list(cursor.fetchall())
    except Exception as exc:
        logger.error('查询天气数据失败：城市=%s，%s', city, exc)
        raise WeatherToolError(f'查询天气数据失败：{exc}') from exc
    finally:
        conn.close()


def get_latest_update_time(city: str) -> Optional[datetime]:
    """
    通过参数化 SQL 查询该城市天气数据的最新更新时间 update_time。

    Args:
        city: 城市名称。

    Returns:
        Optional[datetime]: 最新更新时间；无记录或 update_time 均为 NULL 时返回 None。
    """
    conn = _get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                f'SELECT MAX(update_time) AS latest FROM {WEATHER_TABLE} WHERE city = %s',
                (city,),
            )
            row = cursor.fetchone()
            return row['latest'] if row else None
    except Exception as exc:
        logger.error('查询最新更新时间失败：城市=%s，%s', city, exc)
        raise WeatherToolError(f'查询最新更新时间失败：{exc}') from exc
    finally:
        conn.close()


def _save_weather(city, rows):
    """用最新抓取的 30 天数据替换该城市原有数据（事务：先删后插）"""
    if not rows:
        raise WeatherToolError('没有可写入的天气数据')

    columns = ', '.join(WEATHER_FIELDS)
    placeholders = ', '.join(['%s'] * len(WEATHER_FIELDS))
    insert_sql = f'INSERT INTO {WEATHER_TABLE} ({columns}) VALUES ({placeholders})'
    values = [tuple(row.get(field) for field in WEATHER_FIELDS) for row in rows]

    conn = _get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(f'DELETE FROM {WEATHER_TABLE} WHERE city = %s', (city,))
            cursor.executemany(insert_sql, values)
        conn.commit()
        logger.info('天气数据写入数据库成功：城市=%s，共 %d 条', city, len(rows))
    except Exception as exc:
        conn.rollback()
        logger.error('天气数据写入数据库失败：城市=%s，%s', city, exc)
        raise WeatherToolError(f'天气数据写入数据库失败：{exc}') from exc
    finally:
        conn.close()


def is_weather_fresh(latest_time: Optional[datetime]) -> bool:
    """
    根据最新更新时间判断天气数据是否仍在有效期内（12 小时）。

    Args:
        latest_time: 数据库中的最新 update_time，naive 或带时区均可。

    Returns:
        bool: None 或超过 12 小时返回 False，否则返回 True。
    """
    if not latest_time:
        return False
    now = datetime.now(latest_time.tzinfo) if latest_time.tzinfo else datetime.now()
    return now - latest_time < timedelta(hours=REFRESH_INTERVAL_HOURS)


def _is_fresh(rows):
    """判断数据库中该城市的数据是否在 12 小时有效期内（基于行内 update_time）"""
    if not rows:
        return False
    update_times = [row['update_time'] for row in rows if row.get('update_time')]
    if not update_times:
        return False
    return is_weather_fresh(max(update_times))


# ==================== 和风天气接口 ====================

def _fetch_qweather(city):
    """调用和风天气 30 天预报接口，解压 gzip 响应并返回 (daily 列表, 数据更新时间)"""
    city_code = (conf.weather_city_codes or {}).get(city)
    if not city_code:
        msg = f'城市「{city}」未在配置 weather_city_codes 中配置城市 ID'
        logger.error('和风天气抓取失败：%s', msg)
        raise WeatherToolError(msg)

    params = urllib.parse.urlencode({'location': city_code})
    separator = '&' if '?' in conf.weather_base_url else '?'
    url = f'{conf.weather_base_url}{separator}{params}'
    headers = {
        'X-QW-Api-Key': conf.weather_api_key or '',
        'Accept-Encoding': 'gzip',
        'User-Agent': 'SmartVoyage/1.0',
    }

    try:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=API_TIMEOUT) as response:
            raw = response.read()
            content_encoding = (response.headers.get('Content-Encoding') or '').lower()
    except urllib.error.HTTPError as exc:
        detail = _decode_response(exc.read(), '')
        logger.error('和风天气抓取失败：城市=%s，HTTP %s，%s', city, exc.code, detail)
        raise WeatherToolError(f'和风天气接口请求失败（HTTP {exc.code}）：{detail}') from exc
    except Exception as exc:
        logger.error('和风天气抓取失败：城市=%s，%s', city, exc)
        raise WeatherToolError(f'和风天气接口请求失败：{exc}') from exc

    # 解压 gzip 压缩响应
    try:
        if content_encoding == 'gzip' or raw[:2] == b'\x1f\x8b':
            raw = gzip.decompress(raw)
            logger.debug('和风天气响应已使用 gzip 解压：城市=%s', city)
    except Exception as exc:
        logger.error('和风天气响应 gzip 解压失败：城市=%s，%s', city, exc)
        raise WeatherToolError(f'和风天气响应解压失败：{exc}') from exc

    try:
        data = json.loads(raw.decode('utf-8'))
    except Exception as exc:
        logger.error('和风天气响应解析失败：城市=%s，%s', city, exc)
        raise WeatherToolError(f'和风天气响应解析失败：{exc}') from exc

    if str(data.get('code')) != '200':
        logger.error('和风天气抓取失败：城市=%s，接口返回 code=%s', city, data.get('code'))
        raise WeatherToolError(f"和风天气接口返回错误码 {data.get('code')}")

    daily = data.get('daily') or []
    if not daily:
        logger.error('和风天气抓取失败：城市=%s，接口未返回天气预报数据', city)
        raise WeatherToolError('和风天气接口未返回天气预报数据')

    update_time = _parse_update_time(data.get('updateTime'))
    logger.info('和风天气抓取成功：城市=%s，共 %d 天预报，数据更新时间=%s',
                city, len(daily), update_time.strftime('%Y-%m-%d %H:%M:%S'))
    return daily, update_time


def _decode_response(raw, content_encoding):
    """把接口错误响应解码为文本，兼容 gzip 压缩"""
    try:
        if content_encoding == 'gzip' or raw[:2] == b'\x1f\x8b':
            raw = gzip.decompress(raw)
        return raw.decode('utf-8', errors='replace')[:500]
    except Exception:
        return repr(raw[:200])


def _build_rows(city, daily, update_time):
    """把和风天气 daily 数据转换为 weather_data 表的行字典"""
    rows = []
    for item in daily:
        fx_date = item.get('fxDate')
        if not fx_date:
            continue
        rows.append({
            'city': city,
            'fx_date': fx_date,
            'sunrise': item.get('sunrise') or None,
            'sunset': item.get('sunset') or None,
            'moonrise': item.get('moonrise') or None,
            'moonset': item.get('moonset') or None,
            'moon_phase': item.get('moonPhase'),
            'moon_phase_icon': item.get('moonPhaseIcon'),
            'temp_max': _to_int(item.get('tempMax')),
            'temp_min': _to_int(item.get('tempMin')),
            'icon_day': item.get('iconDay'),
            'text_day': item.get('textDay'),
            'icon_night': item.get('iconNight'),
            'text_night': item.get('textNight'),
            'wind360_day': _to_int(item.get('wind360Day')),
            'wind_dir_day': item.get('windDirDay'),
            'wind_scale_day': item.get('windScaleDay'),
            'wind_speed_day': _to_int(item.get('windSpeedDay')),
            'wind360_night': _to_int(item.get('wind360Night')),
            'wind_dir_night': item.get('windDirNight'),
            'wind_scale_night': item.get('windScaleNight'),
            'wind_speed_night': _to_int(item.get('windSpeedNight')),
            'precip': _to_float(item.get('precip'), 0.0),
            'uv_index': _to_int(item.get('uvIndex')),
            'humidity': _to_int(item.get('humidity')),
            'pressure': _to_int(item.get('pressure')),
            'vis': _to_int(item.get('vis')),
            'cloud': _to_int(item.get('cloud')),
            'update_time': update_time,
        })
    return rows


def refresh_weather(city: str) -> List[Dict[str, Any]]:
    """
    调用和风天气 30 天预报接口抓取指定城市天气并更新数据库。

    抓取、gzip 解压、写入数据库的成功/失败都会记录日志；失败时抛出 WeatherToolError。

    Args:
        city: 城市名称（需在 config.weather_city_codes 中配置城市 ID）。

    Returns:
        List[Dict[str, Any]]: 更新后从数据库重新查询到的该城市天气数据。
    """
    daily, update_time = _fetch_qweather(city)
    new_rows = _build_rows(city, daily, update_time)
    _save_weather(city, new_rows)
    return query_weather_from_db(city)


# ==================== 对外接口 ====================

def _get_weather_data(city):
    """
    核心查询流程，返回 (rows, source)。

    1. 数据库有数据且 update_time 在 12 小时内 → 直接返回数据库数据
    2. 数据库无数据，或数据已超过 12 小时 → 调用和风天气接口抓取并写入数据库
    3. 更新失败但数据库里有过期数据时，降级返回过期缓存
    """
    rows = query_weather_from_db(city)
    if rows and _is_fresh(rows):
        latest = max(row['update_time'] for row in rows if row.get('update_time'))
        logger.info('使用数据库缓存的天气数据：城市=%s，数据更新时间=%s',
                    city, latest.strftime('%Y-%m-%d %H:%M:%S'))
        return rows, '数据库缓存'

    if not rows:
        logger.info('数据库中无城市 %s 的天气数据，开始调用和风天气接口抓取', city)
    else:
        latest = max((row['update_time'] for row in rows if row.get('update_time')), default=None)
        latest_text = latest.strftime('%Y-%m-%d %H:%M:%S') if latest else '未知'
        logger.info('城市 %s 的天气数据已超过 %d 小时未更新（原更新时间=%s），重新抓取并更新',
                    city, REFRESH_INTERVAL_HOURS, latest_text)

    try:
        return refresh_weather(city), '和风天气实时抓取'
    except WeatherToolError as exc:
        if rows:
            logger.error('天气数据更新失败，降级使用数据库过期缓存：城市=%s，%s', city, exc)
            return rows, '数据库缓存（更新失败）'
        raise


def get_weather_rows(city):
    """查询指定城市近 30 天天气，返回结构化列表（每个元素是一行天气字典）"""
    city = (city or '').strip()
    if not city:
        raise WeatherToolError('城市名称不能为空')
    rows, _ = _get_weather_data(city)
    return rows


def query_weather(city):
    """
    查询指定城市近 30 天天气预报（供智能体调用的工具函数）。

    先查本地数据库；数据库中没有该城市数据，或数据更新时间超过 12 小时，
    会自动调用和风天气 30 天预报接口抓取并写入 weather_data 表。

    Args:
        city: 城市名称（如 "成都"、"北京"），需在 config.weather_city_codes 中配置。

    Returns:
        str: 格式化的天气预报文本；失败时返回包含失败原因的提示文本。
    """
    city = (city or '').strip()
    if not city:
        return '查询天气失败：城市名称不能为空'

    try:
        rows, source = _get_weather_data(city)
    except WeatherToolError as exc:
        logger.error('天气查询失败：城市=%s，%s', city, exc)
        return f'查询「{city}」天气失败：{exc}'
    except Exception as exc:
        logger.error('天气查询失败：城市=%s，%s', city, exc)
        return f'查询「{city}」天气失败：{exc}'

    if not rows:
        return f'未查询到「{city}」的天气数据'

    update_times = [row['update_time'] for row in rows if row.get('update_time')]
    latest = max(update_times) if update_times else None
    update_text = latest.strftime('%Y-%m-%d %H:%M:%S') if latest else '未知'

    lines = [f'【{city}】未来 {len(rows)} 天天气预报（数据来源：{source}，更新时间：{update_text}）']
    for row in rows:
        fx_date = row.get('fx_date')
        if isinstance(fx_date, (datetime, date)):
            fx_date = fx_date.strftime('%Y-%m-%d')
        text_day = row.get('text_day') or ''
        text_night = row.get('text_night') or ''
        weather_text = text_day if text_day == text_night else f'{text_day}转{text_night}'

        scale_day = row.get('wind_scale_day') or ''
        if scale_day and not str(scale_day).endswith('级'):
            scale_day = f'{scale_day}级'
        scale_night = row.get('wind_scale_night') or ''
        if scale_night and not str(scale_night).endswith('级'):
            scale_night = f'{scale_night}级'

        lines.append(
            f"{fx_date} {weather_text} "
            f"{row.get('temp_min')}~{row.get('temp_max')}℃ "
            f"白天{row.get('wind_dir_day') or ''}{scale_day}，"
            f"夜间{row.get('wind_dir_night') or ''}{scale_night}，"
            f"降水{row.get('precip')}mm，湿度{row.get('humidity')}%，"
            f"紫外线{row.get('uv_index')}，能见度{row.get('vis')}km"
        )
    return '\n'.join(lines)


def init_weather_data(cities=None):
    """
    初始化/刷新多个城市的天气数据（用于建表后一次性填充所有配置城市）。

    不传 cities 时，抓取 config.weather_city_codes 中配置的全部城市；
    某个城市失败时记录日志并继续处理其余城市。
5
    Args:
        cities: 城市名称列表（或单个城市名），默认 None 表示所有已配置城市。

    Returns:
        list: 成功抓取写入数据的城市列表。
    """
    if cities is None:
        targets = list((conf.weather_city_codes or {}).keys())
    elif isinstance(cities, str):
        targets = [cities]
    else:
        targets = list(cities)

    succeeded = []
    for city in targets:
        try:
            get_weather_rows(city)
            succeeded.append(city)
        except WeatherToolError as exc:
            logger.error('初始化城市 %s 的天气数据失败：%s', city, exc)
        except Exception as exc:
            logger.error('初始化城市 %s 的天气数据失败：%s', city, exc)
    return succeeded


if __name__ == '__main__':
    # 带参数时查询指定城市（支持多个，如：python weather_tool.py 成都 北京）；
    # 不带参数时默认查询并抓取 config.weather_city_codes 中配置的全部城市。
    target_cities = sys.argv[1:] if len(sys.argv) > 1 else list((conf.weather_city_codes or {}).keys())
    if not target_cities:
        print('config.weather_city_codes 中未配置任何城市')
        sys.exit(1)
    for index, target_city in enumerate(target_cities):
        if index:
            print()
        print(query_weather(target_city))
