"""从用户单轮消息中确定性提取关键实体与长期偏好。

这里刻意不使用 LLM：路由需要快，记忆提取也应可预测、可测试。提取结果只是
对用户原话的结构化记录；真正长期偏好只在用户有明确偏好措辞时才记录，避免把
一次性的“查二等座”误存成“以后都坐二等座”。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

_TIMEZONE = "Asia/Shanghai"

_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")

# 只用于确定性的关键实体提取，不依赖数据库当前是否有该城市的票/天气。
KNOWN_CITIES = (
    "北京", "上海", "天津", "重庆", "成都", "杭州", "西安", "南京", "武汉",
    "广州", "深圳", "苏州", "厦门", "青岛", "长沙", "昆明", "丽江", "大理",
    "三亚", "海口", "桂林", "阳朔", "张家界", "哈尔滨", "沈阳", "大连",
    "郑州", "济南", "福州", "南宁", "贵阳", "拉萨", "乌鲁木齐", "呼和浩特",
    "兰州", "西宁", "银川", "南昌", "合肥", "石家庄", "太原", "长春",
    "宁波", "无锡", "珠海", "佛山", "东莞", "中山", "惠州", "泉州", "温州",
    "常州", "徐州", "扬州", "镇江", "绍兴", "嘉兴", "湖州", "金华", "台州",
    "舟山", "黄山", "芜湖", "洛阳", "开封", "宜昌", "襄阳", "岳阳", "常德",
    "绵阳", "乐山", "九寨沟", "西双版纳", "香格里拉", "腾冲", "张家口",
    "秦皇岛", "承德", "敦煌", "吐鲁番", "喀什", "阿勒泰", "伊宁", "北海",
    "柳州", "遵义", "安顺", "百色", "汕头", "湛江", "江门", "肇庆",
)

KNOWN_REGIONS = (
    "云南", "四川", "广东", "广西", "贵州", "西藏", "新疆", "青海", "甘肃",
    "宁夏", "内蒙古", "黑龙江", "吉林", "辽宁", "山东", "山西", "河南",
    "河北", "湖南", "湖北", "江西", "安徽", "江苏", "浙江", "福建", "海南",
    "台湾", "香港", "澳门", "陕西",
)

_RELATIVE_DATE_TERMS = (
    ("大后天", 3),
    ("后天", 2),
    ("明天", 1),
    ("明日", 1),
    ("今天", 0),
    ("今日", 0),
    ("昨天", -1),
    ("昨日", -1),
    ("前天", -2),
)

_YEAR_DATE_RE = re.compile(
    r"(?<!\d)(?P<year>20\d{2})\s*[年\-/.]\s*"
    r"(?P<month>\d{1,2})\s*[月\-/.]\s*(?P<day>\d{1,2})\s*[日号]?"
)
_MONTH_DAY_RE = re.compile(
    r"(?<![\d年])(?P<month>\d{1,2})\s*月\s*(?P<day>\d{1,2})\s*[日号]?"
)

_SEAT_TYPES = ("商务座", "一等座", "二等座", "硬座", "硬卧", "软卧", "无座")
_CABIN_TYPES = ("超级经济舱", "经济舱", "公务舱", "头等舱")


@dataclass(frozen=True)
class EntityMention:
    """一条已归一化的实体提及。

    例如“明天北京”会变成 ``date=2026-12-30`` 与 ``city=北京`` 两条记录。
    日期统一为 ISO 格式，城市/省份用知识表里的规范名称，方便去重和检索。
    """

    entity_type: str
    entity_value: str

    def as_dict(self) -> dict[str, str]:
        """转成可直接传给 ``record_entities`` 或落库的参数格式。"""

        return {"entity_type": self.entity_type, "entity_value": self.entity_value}


@dataclass(frozen=True)
class PreferenceUpdate:
    """用户明确表达的长期偏好（只描述更新，不直接写数据库）。

    Attributes:
        key: 偏好种类，如 ``seat_type``、``cabin_type``、``transmission``、``car_type``。
        value: 归一化后的偏好值；同句有多个值时用顿号连接。
        source_text: 触发该偏好的原句片段，用于审计“为什么记了这条偏好”。
    """

    key: str
    value: str
    source_text: str = ""


_PREFERENCE_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("seat_type", re.compile("|".join(re.escape(item) for item in sorted(_SEAT_TYPES, key=len, reverse=True)))),
    ("cabin_type", re.compile("|".join(re.escape(item) for item in sorted(_CABIN_TYPES, key=len, reverse=True)))),
    ("transmission", re.compile(r"自动挡|手动挡")),
    ("car_type", re.compile(r"经济型|SUV|MPV|豪华型")),
)

_DURABLE_PREFERENCE_CUE = re.compile(
    r"记住|记一下|记下|偏好|偏爱|更喜欢|喜欢|习惯|以后|今后|往后|每次|"
    r"一向|向来|总是|一直|优先|倾向|只坐|只选|只订|只买|只住|"
    r"都选|都订|都买|都坐"
)
_FIRST_PERSON_PREFERENCE_CUE = re.compile(
    r"我.{0,10}?(?:一般|平时|通常|基本|大多数|经常|常常|都|只|更|比较)"
)
_NEGATED_PREFIX_RE = re.compile(
    r"(?:不|别|勿|没|不要|不想|不喜欢|不太喜欢|不爱|从不|绝不|不考虑|避免|拒绝)"
    r"(?:再|太|是)?(?:选|坐|订|买|住|要|喜欢|偏好|考虑|乘坐|用)?\s*$"
)
_CLAUSE_SPLIT_RE = re.compile(r"[，,。！!？?；;\n]+")


def _valid_date(year: int, month: int, day: int) -> date | None:
    """安全构造日期；2 月 30 日这类非法日期返回 None，交由调用方跳过。"""

    try:
        return date(year, month, day)
    except ValueError:
        return None


def _clause_for(text: str, position: int) -> tuple[int, int, str]:
    """返回包含 position 的一个短句及其在原文中的起止位置。"""

    start = 0
    for separator in _CLAUSE_SPLIT_RE.finditer(text):
        if separator.start() <= position < separator.end() or position < separator.start():
            return start, separator.start(), text[start:separator.start()]
        start = separator.end()
    return start, len(text), text[start:]


def _is_negated(clause: str, match_start: int) -> bool:
    """判断偏好词前 12 个字符内是否出现否定词，如“不要商务座”。"""

    prefix = clause[max(0, match_start - 12):match_start]
    return bool(_NEGATED_PREFIX_RE.search(prefix))


def extract_entities(
    text: str, today: date | None = None
) -> list[EntityMention]:
    """从文本中提取日期、城市/地区、座位与舱位实体。

    Args:
        text: 用户原始消息；不使用 LLM，只做确定性匹配。
        today: 解析“今天/明天”的日期基准；不传则用 Asia/Shanghai 的当天日期。

    Returns:
        去重后的 :class:`EntityMention` 列表，按首次出现位置排序。相对日期
        优先于数字日期识别，避免“大后天”被再次拆成“后天”。
    """

    if not text or not text.strip():
        return []

    anchor = today or datetime.now(ZoneInfo(_TIMEZONE)).date()
    # candidates: (原文字符位置, 同位置插入序号, 实体类型, 实体值)，排序后用于稳定去重。
    candidates: list[tuple[int, int, str, str]] = []
    # occupied_date_spans: 已经识别过的日期字符区间，防止同一段文字被二次解析。
    occupied_date_spans: list[tuple[int, int]] = []
    sequence = 0

    def add(position: int, entity_type: str, value: str) -> None:
        """登记一个候选实体，并保留其在原文中的先后顺序。"""

        nonlocal sequence
        candidates.append((position, sequence, entity_type, value))
        sequence += 1

    # 先识别相对日期，并占用字面量位置，避免“大后天”又拆出“后天”。
    for term, delta in sorted(_RELATIVE_DATE_TERMS, key=lambda pair: len(pair[0]), reverse=True):
        for match in re.finditer(re.escape(term), text):
            span = (match.start(), match.end())
            if any(span[0] < end and start < span[1] for start, end in occupied_date_spans):
                continue
            occupied_date_spans.append(span)
            add(match.start(), "date", (anchor + timedelta(days=delta)).isoformat())

    # 完整年月日优先于“月日”，避免一年内重复；没有年份的日期按“下一个生日式”
    # 的常识处理：如果今年该日期已经过去，则解释为明年的同一天。
    for pattern in (_YEAR_DATE_RE, _MONTH_DAY_RE):
        for match in pattern.finditer(text):
            span = (match.start(), match.end())
            if any(span[0] < end and start < span[1] for start, end in occupied_date_spans):
                continue
            if pattern is _YEAR_DATE_RE:
                year = int(match.group("year"))
            else:
                year = anchor.year
            resolved = _valid_date(year, int(match.group("month")), int(match.group("day")))
            if resolved is None:
                continue
            if pattern is _MONTH_DAY_RE and resolved < anchor:
                resolved = _valid_date(year + 1, int(match.group("month")), int(match.group("day")))
            if resolved is None:
                continue
            occupied_date_spans.append(span)
            add(match.start(), "date", resolved.isoformat())

    for city in sorted(set(KNOWN_CITIES), key=len, reverse=True):
        for match in re.finditer(re.escape(city), text):
            add(match.start(), "city", city)

    for region in sorted(set(KNOWN_REGIONS), key=len, reverse=True):
        for match in re.finditer(re.escape(region), text):
            add(match.start(), "region", region)

    for entity_type, values in (("seat_type", _SEAT_TYPES), ("cabin_type", _CABIN_TYPES)):
        for value in sorted(values, key=len, reverse=True):
            for match in re.finditer(re.escape(value), text):
                add(match.start(), entity_type, value)

    # 同一实体可能在一句话里出现多次；只保留首次出现的位置和值。
    candidates.sort(key=lambda item: (item[0], item[1]))
    seen: set[tuple[str, str]] = set()
    result: list[EntityMention] = []
    for _position, _seq, entity_type, value in candidates:
        key = (entity_type, value)
        if key in seen:
            continue
        seen.add(key)
        result.append(EntityMention(entity_type, value))
    return result


def extract_preferences(text: str) -> list[PreferenceUpdate]:
    """提取明确、长期性的偏好陈述；一次性的查询/下单措辞不会被记录。

    支持座位、舱位、自动/手动挡、车型偏好。每一类保留一个当前值；如果用户
    后续明确改选，则由记忆层的 upsert 更新为最新值。
    """

    if not text or not text.strip():
        return []

    values_by_key: dict[str, list[str]] = {}
    # source_by_key 保存最后触发该偏好 key 的短句，便于回查提取依据。
    source_by_key: dict[str, str] = {}

    def inspect_clause(clause: str) -> None:
        """在一个短句内找长期偏好线索与被认可的偏好值。"""

        if not clause:
            return
        has_cue = bool(
            _DURABLE_PREFERENCE_CUE.search(clause)
            or _FIRST_PERSON_PREFERENCE_CUE.search(clause)
        )
        if not has_cue:
            return
        # 同一个短句里出现多个值（如“二等座或一等座”）合并记录；跨短句则
        # 后一句覆盖前一句，代表用户后来改选了偏好。
        clause_values: dict[str, list[str]] = {}
        for key, pattern in _PREFERENCE_VALUE_PATTERNS:
            for value_match in pattern.finditer(clause):
                if _is_negated(clause, value_match.start()):
                    continue
                value = value_match.group(0).upper() if key == "car_type" else value_match.group(0)
                bucket = clause_values.setdefault(key, [])
                if value not in bucket:
                    bucket.append(value)
        for key, values in clause_values.items():
            if values:
                values_by_key[key] = values
                source_by_key[key] = clause[:500]

    clause_start = 0
    for separator in _CLAUSE_SPLIT_RE.finditer(text):
        inspect_clause(text[clause_start:separator.start()].strip())
        clause_start = separator.end()
    inspect_clause(text[clause_start:].strip())

    result: list[PreferenceUpdate] = []
    for key, values in values_by_key.items():
        if values:
            result.append(PreferenceUpdate(key=key, value="、".join(values), source_text=source_by_key.get(key, "")))
    return result


def extract_all(text: str, today: date | None = None) -> tuple[list[EntityMention], list[PreferenceUpdate]]:
    """一次完成实体与偏好提取，返回 ``(mentions, preferences)``。"""

    return extract_entities(text, today=today), extract_preferences(text)


def format_date_label(day: date) -> str:
    """把日期转成 ``2026-12-30（星期三）`` 形式，供提示词和测试展示。"""

    return f"{day.isoformat()}（{_WEEKDAYS[day.weekday()]}）"
