"""utils.json_utils 的单元测试。"""

import json
import os
import sys
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

import pytest

# 保证从任意目录执行 pytest 时都能导入项目根目录下的 utils 包
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.json_utils import (  # noqa: E402
    CustomJSONEncoder,
    safe_json_dumps,
    to_json,
    to_jsonable,
)


# ==================== 基础类型兼容性 ====================

def test_basic_types_unchanged():
    data = {
        'str': '中文测试',
        'int': 42,
        'float': 3.14,
        'bool_true': True,
        'bool_false': False,
        'none': None,
        'list': [1, 'a', True, None, 2.5],
    }
    dumped = safe_json_dumps(data)
    assert json.loads(dumped) == data
    # ensure_ascii 默认为 False，中文不转义
    assert '中文测试' in dumped
    assert '\\u' not in dumped


def test_ensure_ascii_can_be_overridden():
    data = {'text': '中文'}
    assert safe_json_dumps(data, ensure_ascii=True) == json.dumps(data, ensure_ascii=True)


def test_kwargs_passthrough():
    data = {'b': Decimal('2.50'), 'a': '中文'}
    dumped = safe_json_dumps(data, indent=2, sort_keys=True)
    assert dumped == json.dumps(
        {'a': '中文', 'b': '2.50'}, cls=CustomJSONEncoder, ensure_ascii=False, indent=2
    )
    assert '\n' in dumped


def test_to_json_alias():
    data = {'when': datetime(2026, 5, 1, 12, 0, 0)}
    assert to_json(data) == safe_json_dumps(data)


# ==================== datetime / date / time ====================

def test_naive_datetime():
    value = datetime(2026, 5, 1, 12, 30, 45)
    assert safe_json_dumps(value) == '"2026-05-01T12:30:45"'
    assert json.loads(safe_json_dumps(value)) == value.isoformat()


def test_datetime_with_microseconds():
    value = datetime(2026, 5, 1, 12, 30, 45, 123456)
    assert json.loads(safe_json_dumps(value)) == '2026-05-01T12:30:45.123456'


def test_aware_datetime():
    shanghai = timezone(timedelta(hours=8))
    value = datetime(2026, 5, 1, 12, 30, 45, tzinfo=shanghai)
    assert safe_json_dumps(value) == '"2026-05-01T12:30:45+08:00"'

    utc_value = datetime(2026, 5, 1, 4, 30, 45, tzinfo=timezone.utc)
    assert safe_json_dumps(utc_value) == '"2026-05-01T04:30:45+00:00"'


def test_date():
    assert safe_json_dumps(date(2026, 5, 1)) == '"2026-05-01"'
    assert safe_json_dumps({'fx_date': date(2026, 12, 30)}) == '{"fx_date": "2026-12-30"}'


def test_time():
    assert safe_json_dumps(time(8, 30)) == '"08:30:00"'
    assert safe_json_dumps(time(8, 30, 15, 500000)) == '"08:30:15.500000"'

    tz_time = time(8, 30, tzinfo=timezone(timedelta(hours=8)))
    assert safe_json_dumps(tz_time) == '"08:30:00+08:00"'


# ==================== timedelta ====================

def test_timedelta_total_seconds():
    assert safe_json_dumps(timedelta(days=1, hours=2, seconds=3)) == '93603.0'
    assert safe_json_dumps(timedelta(0)) == '0.0'
    assert safe_json_dumps(timedelta(seconds=-1)) == '-1.0'
    assert safe_json_dumps(timedelta(milliseconds=500)) == '0.5'
    assert json.loads(safe_json_dumps(timedelta(hours=1))) == 3600.0


# ==================== Decimal ====================

def test_decimal_precision_preserved():
    # 0.1 + 0.2 用 float 会得到 0.30000000000000004，用 Decimal + 字符串可精确保留
    value = Decimal('0.1') + Decimal('0.2')
    assert safe_json_dumps(value) == '"0.3"'

    # 超出 float 精度的超长数字不会失真
    long_decimal = Decimal('12345678901234567890.123456789')
    dumped = safe_json_dumps({'amount': long_decimal})
    assert dumped == '{"amount": "12345678901234567890.123456789"}'
    assert json.loads(dumped)['amount'] == '12345678901234567890.123456789'


def test_decimal_trailing_zeros_and_exponent():
    assert safe_json_dumps(Decimal('1.2300')) == '"1.2300"'
    assert safe_json_dumps(Decimal('1E+2')) == '"1E+2"'


@pytest.mark.parametrize(
    'special, expected',
    [
        (Decimal('NaN'), 'NaN'),
        (Decimal('sNaN'), 'sNaN'),
        (Decimal('Infinity'), 'Infinity'),
        (Decimal('-Infinity'), '-Infinity'),
    ],
)
def test_decimal_special_values_are_valid_json(special, expected):
    dumped = safe_json_dumps({'value': special})
    # 必须是合法 JSON：特殊值被转成字符串，而不是非法的 NaN/Infinity 字面量
    parsed = json.loads(dumped)
    assert parsed == {'value': expected}
    # 用严格模式重新序列化也不应报错
    assert json.dumps(parsed, allow_nan=False) == '{"value": "' + expected + '"}'


def test_decimal_special_values_direct_output():
    assert safe_json_dumps(Decimal('NaN')) == '"NaN"'
    assert safe_json_dumps(Decimal('Infinity')) == '"Infinity"'
    assert safe_json_dumps(Decimal('-Infinity')) == '"-Infinity"'


# ==================== set / frozenset ====================

def test_set_and_frozenset():
    assert json.loads(safe_json_dumps({'tags': {'a', 'b'}}))['tags'] in (['a', 'b'], ['b', 'a'])
    assert json.loads(safe_json_dumps(frozenset([1, 2]))) in ([1, 2], [2, 1])


# ==================== 嵌套结构 ====================

def test_nested_structure():
    data = {
        'city': '成都',
        'created_at': datetime(2026, 5, 1, 19, 30, tzinfo=timezone(timedelta(hours=8))),
        'weather': [
            {
                'fx_date': date(2026, 5, 1),
                'sunrise': time(6, 18),
                'price': Decimal('99.90'),
                'valid_for': timedelta(hours=24),
                'tags': ['晴', '适合出行'],
            },
            {
                'fx_date': date(2026, 5, 2),
                'price': Decimal('88.00'),
                'valid_for': timedelta(hours=12),
                'meta': {'updated': datetime(2026, 5, 1, 8, 0), 'ok': True},
            },
        ],
        'tuple_item': (Decimal('1.50'), datetime(2026, 5, 1, 0, 0)),
    }

    result = json.loads(safe_json_dumps(data))
    assert result['city'] == '成都'
    assert result['created_at'] == '2026-05-01T19:30:00+08:00'
    assert result['weather'][0]['fx_date'] == '2026-05-01'
    assert result['weather'][0]['sunrise'] == '06:18:00'
    assert result['weather'][0]['price'] == '99.90'
    assert result['weather'][0]['valid_for'] == 86400.0
    assert result['weather'][1]['meta']['updated'] == '2026-05-01T08:00:00'
    assert result['weather'][1]['meta']['ok'] is True
    # tuple 在 JSON 中表现为数组
    assert result['tuple_item'] == ['1.50', '2026-05-01T00:00:00']


# ==================== to_jsonable ====================

def test_to_jsonable_recursive():
    tz = timezone(timedelta(hours=8))
    data = {
        'dt': datetime(2026, 5, 1, 12, 0, tzinfo=tz),
        'd': date(2026, 5, 1),
        't': time(8, 30),
        'td': timedelta(minutes=1, seconds=30),
        'dec': Decimal('1.2300'),
        'items': [
            {'nested': (Decimal('2.50'), [date(2026, 1, 1)])},
        ],
        'a_set': {1, 2},
        'a_frozenset': frozenset({'x'}),
        'plain': {'s': '中文', 'i': 1, 'f': 1.5, 'b': False, 'n': None},
    }
    converted = to_jsonable(data)

    assert converted['dt'] == '2026-05-01T12:00:00+08:00'
    assert converted['d'] == '2026-05-01'
    assert converted['t'] == '08:30:00'
    assert converted['td'] == 90.0
    assert converted['dec'] == '1.2300'
    assert converted['items'] == [{'nested': ['2.50', ['2026-01-01']]}]
    assert sorted(converted['a_set']) == [1, 2]
    assert converted['a_frozenset'] == ['x']
    assert converted['plain'] == data['plain']
    assert isinstance(converted['items'][0]['nested'], list)


def test_to_jsonable_result_is_json_serializable_without_custom_encoder():
    data = {
        'when': datetime(2026, 5, 1, 12, 0),
        'price': Decimal('10.50'),
        'items': (date(2026, 5, 1), Decimal('NaN')),
    }
    converted = to_jsonable(data)
    dumped = json.dumps(converted, ensure_ascii=False, allow_nan=False)
    assert json.loads(dumped) == {
        'when': '2026-05-01T12:00:00',
        'price': '10.50',
        'items': ['2026-05-01', 'NaN'],
    }


def test_to_jsonable_does_not_mutate_input():
    original = {'d': date(2026, 5, 1), 'values': [Decimal('1.0')], 'nested': {'t': time(1, 2, 3)}}
    converted = to_jsonable(original)
    assert converted is not original
    assert converted['values'] is not original['values']
    assert isinstance(original['d'], date)
    assert isinstance(original['values'][0], Decimal)


def test_to_jsonable_dict_keys():
    # 注意：Python 字典中 1 和 True 会互相覆盖，因此分别断言
    assert to_jsonable({1: 'a'}) == {'1': 'a'}
    assert to_jsonable({True: 'b'}) == {'true': 'b'}
    assert to_jsonable({None: 'c'}) == {'null': 'c'}
    assert to_jsonable({Decimal('1.5'): 'd'}) == {'1.5': 'd'}
    assert to_jsonable({date(2026, 5, 1): 'day'}) == {'2026-05-01': 'day'}


def test_to_jsonable_unsupported_dict_key():
    with pytest.raises(TypeError):
        to_jsonable({(1, 2): 'tuple key'})


def test_to_jsonable_primitive_passthrough():
    for value in (None, True, False, 0, 1, -1, 3.14, 'text'):
        assert to_jsonable(value) is value or to_jsonable(value) == value


# ==================== 不支持的类型 ====================

class _Unsupported:
    pass


def test_unsupported_type_raises_type_error():
    with pytest.raises(TypeError, match='not JSON serializable'):
        safe_json_dumps({'obj': _Unsupported()})

    with pytest.raises(TypeError, match='not JSON serializable'):
        to_jsonable({'obj': _Unsupported()})


def test_custom_json_encoder_used_directly_with_json_dumps():
    data = {
        'date': date(2026, 5, 1),
        'time': time(9, 0),
        'delta': timedelta(seconds=5),
        'decimal': Decimal('3.1400'),
    }
    dumped = json.dumps(data, cls=CustomJSONEncoder, ensure_ascii=False)
    assert json.loads(dumped) == {
        'date': '2026-05-01',
        'time': '09:00:00',
        'delta': 5.0,
        'decimal': '3.1400',
    }
