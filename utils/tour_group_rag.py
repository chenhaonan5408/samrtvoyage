"""
旅游团语义检索与 RAG。

处理流程：
1. 使用 DashScope text-embedding-v3 把用户需求转成 1024 维向量；
2. 用 Milvus 对 tour_groups 集合做 COSINE 向量检索，可选城市、天数、价格、
   剩余名额等标量过滤；
3. 把检索到的旅游团作为唯一事实来源交给大模型生成推荐说明，避免模型凭空编造
   价格、名额或行程。

本模块只负责检索和生成，不负责写入业务数据。旅游团索引由
sql/init_tour_group_rag.py 初始化。
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
from datetime import date
from typing import Any, Dict, List, Optional

import requests
from pymilvus import MilvusClient

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config import Config
from create_logger import logger


class TourGroupRagError(ValueError):
    """旅游团语义检索或 RAG 生成失败。"""


conf = Config()

# Milvus 检索时只返回业务需要的字段，避免把 1024 维 embedding 带进 MCP/RAG 响应。
TOUR_OUTPUT_FIELDS = [
    'tour_id',
    'tour_name',
    'city',
    'days',
    'price',
    'total_seats',
    'remaining_seats',
    'agency',
    'rating',
    'departure_dates',
    'highlights',
]

# 外部 HTTP 调用超时（秒），都允许通过同名环境变量覆盖。
_EMBEDDING_TIMEOUT = float(os.getenv('EMBEDDING_TIMEOUT_SECONDS', '30'))
_CHAT_TIMEOUT = float(os.getenv('RAG_CHAT_TIMEOUT_SECONDS', '60'))
_MILVUS_TIMEOUT = float(os.getenv('MILVUS_TIMEOUT_SECONDS', '15'))
# 以下三者为进程内 Milvus 连接缓存：_client 惰性创建，_collection_loaded 防止
# 每次检索都 load_collection，_milvus_lock 串行化 pymilvus 客户端的状态变更。
_client: Optional[MilvusClient] = None
_collection_loaded = False
_milvus_lock = threading.Lock()


def _milvus_uri() -> str:
    """支持用 MILVUS_URI 覆盖地址，便于容器间通过服务名访问。"""
    return os.getenv('MILVUS_URI') or f'http://{conf.milvus_host}:{conf.milvus_port}'


def _get_client_locked() -> MilvusClient:
    """在已持有 ``_milvus_lock`` 的前提下复用或创建进程级 MilvusClient。

    地址优先读 ``MILVUS_URI``，否则由 config.py 的 host/port 拼成
    ``http://host:port``。连接超时使用 ``_MILVUS_TIMEOUT``。
    """

    global _client
    if _client is None:
        _client = MilvusClient(uri=_milvus_uri(), timeout=_MILVUS_TIMEOUT)
    return _client


def _load_collection_locked(client: MilvusClient) -> None:
    """在已持有 ``_milvus_lock`` 时保证旅游团集合只被加载一次。

    ``_collection_loaded`` 是加载成功标记；加载失败时异常向上抛出，标记保持
    False，下一次请求会重试。
    """

    global _collection_loaded
    if not _collection_loaded:
        client.load_collection(conf.tour_group_collection, timeout=_MILVUS_TIMEOUT)
        _collection_loaded = True


def _api_key() -> str:
    """取 DashScope API Key：优先环境变量，其次 config.py 的 api_key。

    两处均为空时转为可展示的 ``TourGroupRagError``，不返回空 Bearer 头。
    """

    key = (os.getenv('DASHSCOPE_API_KEY') or conf.api_key or '').strip()
    if not key:
        raise TourGroupRagError(
            '未配置 DASHSCOPE_API_KEY，无法调用 Embedding/大模型服务。'
            '请先在运行 MCP 的终端或服务环境中设置该环境变量后重启服务。'
        )
    return key


def _api_error_text(response: requests.Response) -> str:
    """提取精简的远端错误信息，避免把整段 HTML 或请求头写进错误。"""
    try:
        body = response.json()
        if isinstance(body, dict):
            error = body.get('error')
            if isinstance(error, dict):
                message = error.get('message') or error.get('code')
                if message:
                    return str(message)[:300]
            if body.get('message'):
                return str(body['message'])[:300]
    except ValueError:
        pass
    return (response.text or '').strip()[:300]


def embed_text(text: str) -> List[float]:
    """调用 DashScope Embedding API，返回与索引一致的 1024 维向量。"""
    text = (text or '').strip()
    if not text:
        raise TourGroupRagError('用于生成向量的查询内容不能为空')
    if len(text) > 4000:
        raise TourGroupRagError('查询内容过长，请缩短到 4000 字以内')

    url = os.getenv('DASHSCOPE_EMBEDDING_URL') or conf.embedding_url
    model = os.getenv('DASHSCOPE_EMBEDDING_MODEL', 'text-embedding-v3')
    payload = {
        'model': model,
        'input': [text],
        'dimensions': conf.embedding_dim,
    }
    try:
        response = requests.post(
            url,
            headers={
                'Authorization': f'Bearer {_api_key()}',
                'Content-Type': 'application/json',
            },
            json=payload,
            timeout=_EMBEDDING_TIMEOUT,
        )
    except requests.RequestException as exc:
        logger.error('旅游团查询向量生成网络异常：%s', exc)
        raise TourGroupRagError('生成查询向量失败：无法连接 Embedding 服务') from exc

    if response.status_code != 200:
        detail = _api_error_text(response)
        logger.error('旅游团查询向量生成失败：HTTP %s %s', response.status_code, detail)
        raise TourGroupRagError(
            f'生成查询向量失败（Embedding API HTTP {response.status_code}）：{detail}'
        )

    try:
        vector = response.json()['data'][0]['embedding']
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        logger.error('Embedding API 返回格式异常')
        raise TourGroupRagError('生成查询向量失败：Embedding API 返回格式异常') from exc

    if not isinstance(vector, list) or len(vector) != conf.embedding_dim:
        actual = len(vector) if isinstance(vector, list) else 'unknown'
        raise TourGroupRagError(
            f'查询向量维度不匹配：期望 {conf.embedding_dim}，实际 {actual}'
        )
    return vector


def _coerce_int(value: Any, field: str) -> int:
    """把 MCP 传入的整数参数规范化为 int；拒绝 bool、小数和非数字字符串。

    参数名 ``field`` 只用于拼出中文错误信息，避免把错误归因到错误字段。
    """

    if isinstance(value, bool):
        raise TourGroupRagError(f'{field} 必须是整数')
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip():
        try:
            return int(value.strip())
        except ValueError:
            pass
    raise TourGroupRagError(f'{field} 必须是整数')


def _coerce_number(value: Any, field: str) -> float:
    """把价格等数值参数转成有限的 float；bool、NaN、无穷和非法文本均报错。"""

    if isinstance(value, bool):
        raise TourGroupRagError(f'{field} 必须是数字')
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TourGroupRagError(f'{field} 必须是数字') from exc
    if not math.isfinite(number):
        raise TourGroupRagError(f'{field} 必须是有限数字')
    return number


def _normalise_tour(row: Dict[str, Any], score: Optional[float] = None) -> Dict[str, Any]:
    """把 Milvus 返回的一行整理为稳定的 JSON 结构。"""
    raw_dates = row.get('departure_dates')
    if isinstance(raw_dates, list):
        dates = raw_dates
    elif isinstance(raw_dates, str) and raw_dates.strip():
        try:
            parsed = json.loads(raw_dates)
            dates = parsed if isinstance(parsed, list) else [raw_dates]
        except json.JSONDecodeError:
            dates = [raw_dates]
    else:
        dates = []

    tour: Dict[str, Any] = {
        'tour_id': row.get('tour_id'),
        'tour_name': row.get('tour_name'),
        'city': row.get('city'),
        'days': int(row.get('days') or 0),
        'price': float(row.get('price') or 0),
        'total_seats': int(row.get('total_seats') or 0),
        'remaining_seats': int(row.get('remaining_seats') or 0),
        'agency': row.get('agency'),
        'rating': float(row.get('rating') or 0),
        'departure_dates': dates,
        'highlights': row.get('highlights') or '',
    }
    if row.get('id') is not None:
        tour['milvus_id'] = row.get('id')
    if score is not None:
        tour['score'] = round(float(score), 4)
    return tour


def _search_milvus(query_vector: List[float], expr: str, limit: int) -> List[Dict[str, Any]]:
    """执行 Milvus COSINE 相似度检索并把命中记录整理为稳定字典。

    Args:
        query_vector: 1024 维查询向量，必须与索引阶段同一 embedding 模型/dim。
        expr: Milvus 标量过滤表达式；空串表示不限制。
        limit: 返回的最大候选数（上游已校验 1..10）。

    Milvus 调用异常时会清空 ``_client`` / ``_collection_loaded`` 的连接缓存，让
    下次请求重建连接并重新加载集合；``distance`` 在 COSINE 下越大越相似，写入
    结果字段 ``score``。
    """

    global _client, _collection_loaded
    try:
        with _milvus_lock:
            client = _get_client_locked()
            _load_collection_locked(client)
            raw = client.search(
                collection_name=conf.tour_group_collection,
                data=[query_vector],
                filter=expr,
                limit=limit,
                output_fields=TOUR_OUTPUT_FIELDS,
                search_params={'metric_type': 'COSINE', 'params': {'nprobe': 10}},
                timeout=_MILVUS_TIMEOUT,
            )
    except Exception as exc:
        # 连接或集合状态可能已经变化，下次请求重新建立客户端并重新加载集合。
        _client = None
        _collection_loaded = False
        logger.error('旅游团 Milvus 检索失败：%s', exc)
        raise TourGroupRagError(
            '旅游团语义检索失败：请确认 Milvus 正在运行、已执行 '
            'sql/init_tour_group_rag.py 初始化 tour_groups 集合，并检查网络连接。'
            f' 原始错误：{exc}'
        ) from exc

    hits = raw[0] if raw else []
    tours: List[Dict[str, Any]] = []
    for hit in hits:
        entity = hit.get('entity') or {}
        # MilvusClient 的返回结构是 {'id','distance','entity':{...}}；
        # 这里补充主键和相似度，避免调用方还要理解底层结构。
        row = dict(entity)
        if row.get('id') is None:
            row['id'] = hit.get('id')
        tours.append(_normalise_tour(row, hit.get('distance')))
    return tours


def search_tour_groups(
    query: str,
    city: str = '',
    days: int = 0,
    max_price: float = 0,
    min_seats: int = 0,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """仅做向量检索，不调用生成模型；供 RAG 和测试复用。"""
    query = (query or '').strip()
    if not query:
        raise TourGroupRagError('旅游需求查询内容不能为空')
    city = (city or '').strip() if isinstance(city, str) else ''
    days = _coerce_int(days, 'days')
    max_price = _coerce_number(max_price, 'max_price')
    min_seats = _coerce_int(min_seats, 'min_seats')
    limit = _coerce_int(limit, 'limit')

    if days < 0:
        raise TourGroupRagError('days 不能小于 0（0 表示不限）')
    if max_price < 0:
        raise TourGroupRagError('max_price 不能小于 0（0 表示不限）')
    if min_seats < 0:
        raise TourGroupRagError('min_seats 不能小于 0（0 表示不限）')
    if limit < 1 or limit > 10:
        raise TourGroupRagError('limit 必须在 1 到 10 之间')

    expressions: List[str] = []
    if city:
        expressions.append(f'city == {json.dumps(city, ensure_ascii=False)}')
    if days:
        expressions.append(f'days == {days}')
    if max_price:
        expressions.append(f'price <= {max_price:.2f}')
    if min_seats:
        expressions.append(f'remaining_seats >= {min_seats}')
    expr = ' and '.join(expressions)

    query_vector = embed_text(query)
    return _search_milvus(query_vector, expr, limit)


def get_tour_group(tour_id: str) -> Dict[str, Any]:
    """按团号从 Milvus 取出一条旅游团记录，供模拟报名校验使用。"""
    global _client, _collection_loaded
    tour_id = (tour_id or '').strip()
    if not tour_id:
        raise TourGroupRagError('tour_id 不能为空')
    import re

    if not re.fullmatch(r'[A-Za-z0-9_-]{1,20}', tour_id):
        raise TourGroupRagError('tour_id 格式不正确，应类似 YN001')

    expr = f'tour_id == {json.dumps(tour_id, ensure_ascii=False)}'
    try:
        with _milvus_lock:
            client = _get_client_locked()
            _load_collection_locked(client)
            rows = client.query(
                collection_name=conf.tour_group_collection,
                filter=expr,
                output_fields=TOUR_OUTPUT_FIELDS,
                timeout=_MILVUS_TIMEOUT,
            )
    except Exception as exc:
        _client = None
        _collection_loaded = False
        logger.error('按团号查询旅游团失败：%s', exc)
        raise TourGroupRagError(f'按团号查询旅游团失败：{exc}') from exc

    if not rows:
        raise TourGroupRagError(f'未找到团号为 {tour_id} 的旅游团')
    return _normalise_tour(rows[0])


def _build_rag_prompt(query: str, tours: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """构造 RAG 的 system/user 消息：把检索到的 tours 作为唯一事实来源。

    同时注入今天日期，提示模型过期班期不能报名，并禁止编造价格、名额或服务承诺。
    返回值为 OpenAI Chat Completions 可直接接受的 role/content 列表。
    """

    today = date.today().isoformat()
    system = (
        '你是 SmartVoyage 的旅游团推荐助手。只能依据用户给出的【检索结果】回答，'
        '不得编造或推断未提供的信息，例如不能自行添加未列出的景点、价格或服务承诺。'
        '请用简洁、自然的中文，按匹配程度推荐最合适的 1-3 个旅游团；'
        '推荐时带上【团号】、团名、天数、价格、评分、出发日期、剩余名额等关键信息。'
        '如果检索结果为空，明确说明没有找到，不要虚构。'
        f'今天的日期是 {today}；早于今天的出发日期已过期，不能当作可报名班期。'
        '这是向量检索到的候选，价格、名额和出发日期以返回的结构化数据为准。'
    )
    user = (
        f'用户需求：{query}\n\n'
        '【检索结果】\n'
        f'{json.dumps(tours, ensure_ascii=False, indent=2)}\n\n'
        '请基于以上结果给出推荐说明，并在最后提醒用户：名额、价格及班期均为演示数据，'
        '报名前需以实际确认结果为准。'
    )
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def _generate_answer(query: str, tours: List[Dict[str, Any]]) -> str:
    """调用 DashScope Chat Completions 生成旅游团推荐说明。

    URL、模型、超时可用 ``RAG_CHAT_URL`` / ``RAG_CHAT_MODEL`` 等环境变量覆盖；
    请求固定 temperature=0.2、max_tokens=800。网络错误、非 200、响应为空或格式
    异常都会转为 ``TourGroupRagError``，由上层降级为确定性摘要。
    """

    url = os.getenv('RAG_CHAT_URL') or f"{conf.base_url.rstrip('/')}/chat/completions"
    model = os.getenv('RAG_CHAT_MODEL') or conf.model_name
    payload = {
        'model': model,
        'messages': _build_rag_prompt(query, tours),
        'temperature': 0.2,
        'max_tokens': 800,
    }
    try:
        response = requests.post(
            url,
            headers={
                'Authorization': f'Bearer {_api_key()}',
                'Content-Type': 'application/json',
            },
            json=payload,
            timeout=_CHAT_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise TourGroupRagError(f'调用大模型生成推荐失败：{exc}') from exc

    if response.status_code != 200:
        detail = _api_error_text(response)
        raise TourGroupRagError(
            f'调用大模型生成推荐失败（HTTP {response.status_code}）：{detail}'
        )
    try:
        content = response.json()['choices'][0]['message']['content']
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise TourGroupRagError('调用大模型生成推荐失败：返回格式异常') from exc
    content = (content or '').strip() if isinstance(content, str) else ''
    if not content:
        raise TourGroupRagError('调用大模型生成推荐失败：模型返回空内容')
    return content


def _fallback_answer(tours: List[Dict[str, Any]]) -> str:
    """大模型暂时不可用时的确定性摘要，保证检索结果仍能返回给用户。"""
    lines = ['已为你检索到以下旅游团（智能摘要暂时不可用，以下为结构化结果）：']
    for index, tour in enumerate(tours, 1):
        dates = '、'.join(tour.get('departure_dates') or []) or '暂未公布'
        lines.append(
            f"{index}. 【{tour.get('tour_id')}】{tour.get('tour_name')}，"
            f"{tour.get('city')} {tour.get('days')}天，¥{tour.get('price'):g}，"
            f"评分 {tour.get('rating'):g}，剩余 {tour.get('remaining_seats')} 个名额，"
            f"出发日期：{dates}。亮点：{tour.get('highlights')}"
        )
    lines.append('提示：名额、价格及班期均为演示数据，报名前请以实际确认结果为准。')
    return '\n'.join(lines)


def query_tour_groups(
    query: str,
    city: str = '',
    days: int = 0,
    max_price: float = 0,
    min_seats: int = 0,
    limit: int = 5,
    generate_answer: bool = True,
) -> Dict[str, Any]:
    """语义检索旅游团，并用 RAG 生成推荐说明。

    结构化 ``tours`` 是推荐和后续报名的依据；``answer`` 是面向用户的自然语言总结。
    如果大模型生成失败，仍返回检索到的结构化结果及确定性摘要。
    """
    tours = search_tour_groups(
        query=query,
        city=city,
        days=days,
        max_price=max_price,
        min_seats=min_seats,
        limit=limit,
    )
    filters: Dict[str, Any] = {'limit': len(tours)}
    if city:
        filters['city'] = city
    if days:
        filters['days'] = days
    if max_price:
        filters['max_price'] = max_price
    if min_seats:
        filters['min_seats'] = min_seats

    result: Dict[str, Any] = {
        'query': query,
        'filters': filters,
        'count': len(tours),
        'tours': tours,
    }
    if not tours:
        result['answer'] = (
            '没有检索到符合条件的旅游团。可以放宽城市、天数、预算或名额限制后再试，'
            '或者换一种说法描述想看的风景和旅行偏好。'
        )
        result['answer_source'] = 'no_results'
        return result

    if generate_answer:
        try:
            result['answer'] = _generate_answer(query, tours)
            result['answer_source'] = 'llm'
        except TourGroupRagError as exc:
            logger.warning('旅游团 RAG 生成失败，回退为结构化摘要：%s', exc)
            result['answer'] = _fallback_answer(tours)
            result['answer_source'] = 'fallback'
    else:
        result['answer'] = _fallback_answer(tours)
        result['answer_source'] = 'fallback'
    return result


__all__ = [
    'TourGroupRagError',
    'embed_text',
    'search_tour_groups',
    'get_tour_group',
    'query_tour_groups',
]
