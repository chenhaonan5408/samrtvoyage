"""出行工具与旅游团索引辅助逻辑的单元测试（不依赖真实数据库/网络）。"""

import os
import sys
from datetime import date
from decimal import Decimal

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import travel_tool  # noqa: E402
from utils.travel_tool import (  # noqa: E402
    TravelToolError,
    book_car_rental,
    enroll_tour_group,
    purchase_insurance,
    query_car_rentals,
    query_insurances,
    query_tour_groups,
)


CAR_ROW = {
    'id': 14,
    'company': '携程租车',
    'pickup_city': '成都',
    'return_city': '成都',
    'pickup_date': date(2026, 12, 30),
    'car_type': '经济型',
    'car_model': '吉利帝豪',
    'price_per_day': Decimal('118.00'),
    'total_available': 25,
    'transmission': '手动挡',
    'seats': 5,
    'deposit': Decimal('2000.00'),
    'created_at': None,
}

INSURANCE_ROW = {
    'id': 6,
    'insurance_type': '意外型',
    'name': '太保旅行意外保障',
    'company': '太平洋保险',
    'coverage': '旅行意外身故/伤残、意外医疗',
    'price': Decimal('25.00'),
    'duration_days': 7,
    'max_coverage': Decimal('200000.00'),
    'medical_coverage': Decimal('50000.00'),
    'baggage_coverage': Decimal('2000.00'),
    'flight_delay': 0,
    'created_at': None,
}

TOUR_ROW = {
    'tour_id': 'YN001',
    'tour_name': '云南丽江大理双飞6日游',
    'city': '丽江',
    'days': 6,
    'price': 3280.0,
    'total_seats': 30,
    'remaining_seats': 12,
    'agency': '云南青旅',
    'rating': 4.8,
    'departure_dates': ['2027-04-25'],
    'highlights': '玉龙雪山+大理古城',
}


def test_car_query_uses_parameterized_filters_and_normalises_aliases(monkeypatch):
    captured = {}

    def fake_query_rows(sql, params, error_message):
        captured.update(sql=sql, params=params, error_message=error_message)
        return [CAR_ROW]

    monkeypatch.setattr(travel_tool, '_query_rows', fake_query_rows)
    result = query_car_rentals(
        pickup_city='成都',
        pickup_date='2026-12-30',
        car_type='suv',
        transmission='auto',
        min_seats=5,
        max_price_per_day=300,
        limit=999,
    )

    assert result['count'] == 1
    assert result['filters']['car_type'] == 'SUV'
    assert result['filters']['transmission'] == '自动挡'
    assert result['filters']['limit'] == 50
    assert 'pickup_city = %s' in captured['sql']
    assert '成都' not in captured['sql']
    assert captured['params'][0] == '成都'
    assert captured['params'][-1] == 50


def test_insurance_query_is_exact_mysql_without_milvus(monkeypatch):
    captured = {}

    def fake_query_rows(sql, params, error_message):
        captured.update(sql=sql, params=params)
        return [INSURANCE_ROW]

    monkeypatch.setattr(travel_tool, '_query_rows', fake_query_rows)
    result = query_insurances(
        insurance_type='意外险',
        coverage_keyword='医疗',
        max_price=50,
        requires_flight_delay=False,
        limit=1,
    )

    assert result['count'] == 1
    assert result['filters']['insurance_type'] == '意外型'
    assert 'FROM insurances' in captured['sql']
    assert 'coverage LIKE %s' in captured['sql']


def test_invalid_car_type_is_rejected():
    with pytest.raises(TravelToolError, match='car_type 仅支持'):
        query_car_rentals(car_type='卡车')


def test_book_car_rental_returns_simulated_result_without_writes(monkeypatch):
    def fake_query_one(*args, **kwargs):
        return dict(CAR_ROW)

    monkeypatch.setattr(travel_tool, '_query_one', fake_query_one)
    result = book_car_rental(14, '测试用户', rental_days=3)

    assert result['simulated'] is True
    assert result['status'] == 'simulated_booked'
    assert result['order_no'].startswith('CAR')
    assert result['rental_fee'] == Decimal('354.00')
    assert result['deposit'] == Decimal('2000.00')
    assert result['remaining_available'] == 25
    assert '未实际扣减库存' in result['message']


def test_book_car_rental_rejects_sold_out_vehicle(monkeypatch):
    row = dict(CAR_ROW, total_available=0)
    monkeypatch.setattr(travel_tool, '_query_one', lambda *a, **k: row)

    with pytest.raises(TravelToolError, match='已租满'):
        book_car_rental(14, '测试用户')


def test_enroll_tour_group_returns_simulated_result(monkeypatch):
    monkeypatch.setattr(travel_tool, 'get_tour_group', lambda tour_id: dict(TOUR_ROW))
    result = enroll_tour_group('YN001', '测试用户', participants=2)

    assert result['simulated'] is True
    assert result['order_no'].startswith('TOUR')
    assert result['total_price'] == Decimal('6560.00')
    # 结果只展示现有名额，不返回扣减后的新名额
    assert result['remaining_seats'] == 12
    assert '未实际占用名额' in result['message']


def test_enroll_tour_group_checks_remaining_seats(monkeypatch):
    monkeypatch.setattr(
        travel_tool, 'get_tour_group',
        lambda tour_id: dict(TOUR_ROW, remaining_seats=1),
    )
    with pytest.raises(TravelToolError, match='剩余名额不足'):
        enroll_tour_group('YN001', '测试用户', participants=2)


def test_purchase_insurance_returns_simulated_result(monkeypatch):
    monkeypatch.setattr(travel_tool, '_query_one', lambda *a, **k: dict(INSURANCE_ROW))
    result = purchase_insurance(6, '测试用户', quantity=2)

    assert result['simulated'] is True
    assert result['policy_no'].startswith('INS')
    assert result['total_price'] == Decimal('50.00')
    assert '未实际出具保单' in result['message']


def test_tour_query_delegates_to_milvus_rag(monkeypatch):
    captured = {}

    def fake_rag(**kwargs):
        captured.update(kwargs)
        return {'count': 0, 'tours': [], 'answer': '未找到', 'answer_source': 'no_results'}

    monkeypatch.setattr(travel_tool, '_rag_query_tour_groups', fake_rag)
    result = query_tour_groups('想看雪山', city='丽江', days=6, limit=3)

    assert result['answer_source'] == 'no_results'
    assert captured == {
        'query': '想看雪山',
        'city': '丽江',
        'days': 6,
        'max_price': 0,
        'min_seats': 0,
        'limit': 3,
        'generate_answer': True,
    }


def test_prepare_tour_groups_rolls_stale_demo_dates_without_mutating_source():
    from sql.init_tour_group_rag import TOUR_GROUPS, prepare_tour_groups

    original = TOUR_GROUPS[0]['departure_dates'][0]
    prepared = prepare_tour_groups(today=date(2026, 12, 29))

    assert all(
        date.fromisoformat(day) >= date(2026, 12, 29)
        for group in prepared for day in group['departure_dates']
    )
    assert prepared[0]['departure_dates'][0] == '2027-04-25'
    assert TOUR_GROUPS[0]['departure_dates'][0] == original
    assert len(prepared) == len(TOUR_GROUPS)
