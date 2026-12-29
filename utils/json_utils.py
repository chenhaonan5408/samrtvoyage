"""
SmartVoyage 通用 JSON 序列化工具

需求：解决 Python 非标准类型无法直接被 json 序列化的问题，供 MCP 服务器、A2A 代理服务器、
Web API 服务器等上层模块复用。

转换规则：
- datetime.datetime   -> ISO 8601 字符串（obj.isoformat()），naive 与带时区的 datetime 均保留原样
- datetime.date       -> ISO 8601 日期字符串 YYYY-MM-DD（obj.isoformat()）
- datetime.time       -> ISO 8601 时间字符串（obj.isoformat()）
- datetime.timedelta  -> 总秒数（obj.total_seconds()，float）。如需人类可读格式（如 "1天2小时"）
  或 ISO 8601 时长格式（如 "P1DT2H"），可在此处扩展或在调用方自行转换
- decimal.Decimal     -> 字符串（str(obj)），避免浮点数精度丢失；NaN / Infinity / sNaN 等特殊值
  同样转为字符串（如 "NaN"、"Infinity"），保证输出始终是合法 JSON 而不是非法字面量
- set / frozenset     -> list（顺序不保证，JSON 本身没有集合类型）
- dict / list / tuple -> 递归处理（tuple 在 JSON 中表现为数组）
- 其他不支持的类型    -> 交给标准 json 的行为，抛出 TypeError

本模块只依赖 Python 标准库。
"""

import json
import datetime as dt
from decimal import Decimal
from typing import Any

__all__ = ['CustomJSONEncoder', 'safe_json_dumps', 'to_json', 'to_jsonable']


def _decimal_to_str(value: Decimal) -> str:
    """
    将 Decimal 转为字符串，避免精度丢失。

    包含 NaN、sNaN、Infinity、-Infinity 等特殊值：str(Decimal('NaN')) == 'NaN'，
    返回字符串后在 JSON 中表现为 "NaN"，不会产生 NaN 这种非法 JSON 字面量。
    """
    return str(value)


class CustomJSONEncoder(json.JSONEncoder):
    """
    json.JSONEncoder 子类，支持常见 Python 非标准类型。

    转换规则：
    - datetime -> isoformat() 字符串
    - date     -> YYYY-MM-DD 字符串
    - time     -> isoformat() 字符串
    - timedelta -> total_seconds() 总秒数（float）
    - Decimal  -> 字符串（包含 NaN/Infinity 等特殊值）
    - set/frozenset -> list
    - 其他不支持的类型 -> 调用父类 default()，抛出 TypeError
    """

    def default(self, obj: Any) -> Any:
        """把 config.py 常用非 JSON 类型转成可序列化值；未知类型交回父类报错。"""

        # 注意：datetime 是 date 的子类，必须先判断 datetime
        if isinstance(obj, dt.datetime):
            return obj.isoformat()
        if isinstance(obj, dt.date):
            return obj.isoformat()
        if isinstance(obj, dt.time):
            return obj.isoformat()
        if isinstance(obj, dt.timedelta):
            return obj.total_seconds()
        if isinstance(obj, Decimal):
            return _decimal_to_str(obj)
        if isinstance(obj, (set, frozenset)):
            return list(obj)
        return super().default(obj)


def safe_json_dumps(obj: Any, **kwargs: Any) -> str:
    """
    便捷的 JSON 序列化函数，内部使用 CustomJSONEncoder。

    默认参数：
    - cls=CustomJSONEncoder：支持 datetime/date/time/timedelta/Decimal 等类型
    - ensure_ascii=False：保留中文，不转义为 \\uXXXX

    其余关键字参数（如 indent、sort_keys、separators、ensure_ascii 等）原样传给 json.dumps。

    Args:
        obj: 待序列化的对象。
        **kwargs: 透传给 json.dumps 的参数。

    Returns:
        str: JSON 字符串。

    Raises:
        TypeError: 对象中包含不支持 JSON 序列化的类型。
    """
    kwargs.setdefault('cls', CustomJSONEncoder)
    kwargs.setdefault('ensure_ascii', False)
    return json.dumps(obj, **kwargs)


def to_json(obj: Any, **kwargs: Any) -> str:
    """
    safe_json_dumps 的别名，方便调用。

    Args:
        obj: 待序列化的对象。
        **kwargs: 透传给 json.dumps 的参数。

    Returns:
        str: JSON 字符串。
    """
    return safe_json_dumps(obj, **kwargs)


def _to_json_key(key: Any) -> str:
    """
    将 dict 的键转换为 JSON 对象合法的字符串键。

    规则与标准 json 保持一致：str 原样保留；int/float/bool/None 按 JSON 字面量规则转成
    字符串（True -> "true"、None -> "null"、1 -> "1"）；日期时间、Decimal 等已支持的类型
    转为对应字符串；其他类型抛出 TypeError。
    """
    if isinstance(key, str):
        return key
    if isinstance(key, (bool, int, float)) or key is None:
        return json.dumps(key)
    if isinstance(key, (dt.datetime, dt.date, dt.time, dt.timedelta, Decimal)):
        converted = to_jsonable(key)
        return converted if isinstance(converted, str) else str(converted)
    raise TypeError(
        f'dict key must be str, int, float, bool or None, not {type(key).__name__}'
    )


def to_jsonable(obj: Any) -> Any:
    """
    递归将对象转换为可被标准 json 序列化的基础类型（类似 FastAPI 的 jsonable_encoder）。

    转换规则：
    - dict        -> 键转为字符串，值递归转换
    - list/tuple/set/frozenset -> 转为 list，元素递归转换
    - datetime    -> isoformat() 字符串
    - date        -> YYYY-MM-DD 字符串
    - time        -> isoformat() 字符串
    - timedelta   -> total_seconds() 总秒数（float）
    - Decimal     -> 字符串（NaN/Infinity 等特殊值也转为字符串）
    - str/int/float/bool/None -> 原样返回
    - 其他类型    -> 抛出 TypeError

    该函数不修改原对象，返回新的结构。

    Args:
        obj: 待转换的对象。

    Returns:
        Any: 仅由 dict/list/str/int/float/bool/None 组成的新对象。

    Raises:
        TypeError: 遇到不支持 JSON 序列化的对象或字典键类型。
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dt.datetime):
        return obj.isoformat()
    if isinstance(obj, dt.date):
        return obj.isoformat()
    if isinstance(obj, dt.time):
        return obj.isoformat()
    if isinstance(obj, dt.timedelta):
        return obj.total_seconds()
    if isinstance(obj, Decimal):
        return _decimal_to_str(obj)
    if isinstance(obj, dict):
        return {_to_json_key(key): to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(item) for item in obj]
    raise TypeError(f'Object of type {type(obj).__name__} is not JSON serializable')
