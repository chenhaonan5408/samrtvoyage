"""Milvus 旅游团检索的纯单元测试（替换外部调用，不访问 Milvus / DashScope）。"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import tour_group_rag as rag  # noqa: E402


def test_filters_are_converted_to_milvus_boolean_expression(monkeypatch):
    captured = {}
    monkeypatch.setattr(rag, 'embed_text', lambda text: [0.1] * rag.conf.embedding_dim)

    def fake_search(query_vector, expr, limit):
        captured.update(vector=query_vector, expr=expr, limit=limit)
        return []

    monkeypatch.setattr(rag, '_search_milvus', fake_search)
    result = rag.search_tour_groups(
        '带父母看雪山', city='丽江', days=6, max_price=3500, min_seats=2, limit=3
    )

    assert result == []
    assert captured['expr'] == (
        'city == "丽江" and days == 6 and price <= 3500.00 '
        'and remaining_seats >= 2'
    )
    assert captured['limit'] == 3
    assert len(captured['vector']) == 1024


def test_empty_query_is_rejected():
    with pytest.raises(rag.TourGroupRagError, match='不能为空'):
        rag.search_tour_groups('   ')


def test_limit_out_of_range_is_rejected():
    with pytest.raises(rag.TourGroupRagError, match='1 到 10'):
        rag.search_tour_groups('雪山', limit=11)


def test_rag_answer_falls_back_when_llm_fails(monkeypatch):
    monkeypatch.setattr(
        rag, 'search_tour_groups',
        lambda **kwargs: [{
            'tour_id': 'YN001', 'tour_name': '云南丽江大理双飞6日游', 'city': '丽江',
            'days': 6, 'price': 3280.0, 'rating': 4.8, 'remaining_seats': 12,
            'departure_dates': ['2027-04-25'], 'highlights': '玉龙雪山+大理古城',
        }],
    )

    def fake_generate(*args, **kwargs):
        raise rag.TourGroupRagError('模拟 LLM 暂不可用')

    monkeypatch.setattr(rag, '_generate_answer', fake_generate)
    result = rag.query_tour_groups('带父母看雪山')

    assert result['answer_source'] == 'fallback'
    assert result['count'] == 1
    assert 'YN001' in result['answer']
    assert '玉龙雪山' in result['answer']


def test_no_result_skips_llm(monkeypatch):
    monkeypatch.setattr(rag, 'search_tour_groups', lambda **kwargs: [])
    result = rag.query_tour_groups('不存在的地方')

    assert result['answer_source'] == 'no_results'
    assert result['count'] == 0
    assert '没有检索到' in result['answer']


def test_mcp_server_registers_all_six_tools():
    import asyncio
    from mcp_serve.mcp_travel_server import mcp

    names = [tool.name for tool in asyncio.run(mcp.list_tools())]
    assert names == [
        'query_car_rentals',
        'query_insurances',
        'query_tour_groups',
        'book_car_rental',
        'enroll_tour_group',
        'purchase_insurance',
    ]
