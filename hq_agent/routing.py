"""总部 Agent 的启发式意图识别与复杂度路由（纯规则、零 LLM 调用）。

处理顺序：
1. :func:`detect_intents` 用关键词判断用户想办什么事，并映射到负责的子代理；
2. :func:`detect_dependency` 判断多个意图之间是否“要看前一步结果”或“先……再……”；
3. :class:`HeuristicRouter` 据此选择 ``direct_single`` / ``direct_multi`` /
   ``planned`` / ``general``，把是否调用规划 LLM 的决策留在本地完成。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

AGENT_LABELS = {
    "weather": "天气",
    "ticket": "票务",
    "travel": "出行",
}

INTENT_LABELS = {
    "weather": "天气查询",
    "train": "火车/高铁票",
    "flight": "机票/航班",
    "concert": "演出门票",
    "ticket_general": "票务查询",
    "car_rental": "租车",
    "tour_group": "旅行团",
    "insurance": "旅游保险",
}

# (粗粒度意图, 对应子 Agent, 关键词正则)。只做启发式分诊，具体工具由子 Agent 决定。
_INTENT_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "weather",
        "weather",
        re.compile(
            r"天气|气温|温度|下雨|下雪|降雨|降雪|雨雪|风力|风速|湿度|"
            r"紫外线|预报|带伞|冷不冷|热不热|穿什么"
        ),
    ),
    (
        "train",
        "ticket",
        re.compile(r"高铁|动车|火车|车次|二等座|一等座|商务座|硬座|硬卧|软卧|卧铺|站票"),
    ),
    (
        "flight",
        "ticket",
        re.compile(r"航班(?!延误(?:险|保障))|飞机|机票|经济舱|头等舱|公务舱|舱位|直飞|中转|机场"),
    ),
    (
        "concert",
        "ticket",
        re.compile(r"演唱会|音乐节|音乐会|话剧|舞剧|戏曲|演出门票|演出票|展览门票|剧目"),
    ),
    (
        "car_rental",
        "travel",
        re.compile(r"租车|租辆|租一台|租一辆|汽车租赁|取车|还车|租自驾|自驾租车|车型|SUV|MPV"),
    ),
    (
        "tour_group",
        "travel",
        re.compile(
            r"旅游团|旅行团|跟团游|跟团|参团|报团|报名|旅行社|旅游线路|旅游路线|"
            r"行程推荐|旅游推荐|游玩推荐|去哪玩|去哪里玩|"
            r"(?:去|到)[\u4e00-\u9fa5]{2,8}(?:玩|游玩|旅游|旅行|度假)"
        ),
    ),
    (
        "insurance",
        "travel",
        re.compile(
            r"保险|保单|投保|旅游险|旅行险|延误险|延误保障|航延险|意外险|医疗险|"
            r"境外险|航班延误险|航空险|退改保障"
        ),
    ),
    (
        "ticket_general",
        "ticket",
        re.compile(
            r"票务|票种|门票|车票|购票|订票|买票|查票|出票|退票|改签|余票|票价|"
            r"预订.{0,6}票|想买.{0,6}票"
        ),
    ),
)

_SPECIFIC_TICKET_INTENTS = {"train", "flight", "concert"}

# 说明：这里只判断“是否有依赖/先后规划的必要”，不是用它来证明任务一定复杂。
# “同时、另外、顺便”这类独立并列没有命中，因而会走 direct_multi 省掉规划调用。
_CONDITIONAL_RE = re.compile(r"(?:如果|要是|假如|若是|倘若).{0,140}?(?:就|那么|则|才|再)")
_BASED_ON_PRIOR_RE = re.compile(
    r"(?:根据|按照|依据|基于|结合|参考|取决于|视).{0,30}?"
    r"(?:结果|情况|天气|气温|温度|预报|票价|余票|到达时间|出发时间|时间|报价|价格|"
    r"上面|刚才|之前|哪个|是否|有没有|能不能)"
)
_AFTER_QUERY_RE = re.compile(
    r"(?:查|看|确认|知道|了解|比较).{0,40}?(?:完|以后|之后|结果|后).{0,40}?"
    r"(?:再|就|才|然后|决定|选|订|买|报)"
)
_SEQUENTIAL_RE = re.compile(
    r"(?:先|首先|第一步).{0,160}?(?:然后|接着|再|之后|最后)"
)
_REACT_DEPENDENCY_RE = re.compile(
    r"(?:合适|有票|没票|有空位|有空房|晴天|下雨|不下雨|不到预算|超预算).{0,30}?"
    r"(?:就|才|再|则|帮我|选|订|买|报)"
)

_GREETING_OR_SMALLTALK_RE = re.compile(
    r"^(?:你好|您好|嗨|哈喽|hi|hello|你是谁|你能做什么|你可以做什么|"
    r"介绍一下(?:你|自己)|在吗|帮助|help)(?:呀|啊|呢|吗)?[。.!！?？~～]*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(r"^(?:谢谢|感谢|多谢|谢了|辛苦了|拜拜|再见)(?:你|啦|了)?[。.!！~～]*$")
_FOLLOWUP_CUE_RE = re.compile(
    r"那|这|它|她|他|刚才|上面|之前|同样|也是|换个|换成|改成|还有|再|也|"
    r"多少钱|怎么样|呢|吗|吧|可以|行|好的|嗯|就这个|这个|那个|订|买|报|选|北京|上海|成都"
)


@dataclass(frozen=True)
class Intent:
    """一个具体领域的意图。

    Attributes:
        intent: 细粒度意图名（如 ``train``、``car_rental``），对应 INTENT_LABELS。
        agent: 负责处理该意图的子代理名：``weather``、``ticket`` 或 ``travel``。
        keyword: 命中的关键词；从历史记忆恢复时存说明文字，供提示词和排障使用。
    """

    intent: str
    agent: str
    keyword: str = ""

    @property
    def label(self) -> str:
        """返回给用户/提示词看的中文意图名；未知意图退回原 key。"""

        return INTENT_LABELS.get(self.intent, self.intent)

    def to_dict(self) -> dict[str, str]:
        """转成可写入 ``hq_task_contexts.intents_json`` 的纯字典。"""

        return {"intent": self.intent, "agent": self.agent, "label": self.label}

    @classmethod
    def from_mapping(cls, value: Any) -> "Intent | None":
        """从持久化的意图字典恢复 ``Intent``；缺少字段或子代理非法时返回 None。"""

        if not isinstance(value, dict):
            return None
        intent = str(value.get("intent") or "")
        agent = str(value.get("agent") or "")
        if not intent or agent not in AGENT_LABELS:
            return None
        return cls(intent=intent, agent=agent, keyword="（沿用上一轮上下文）")


@dataclass(frozen=True)
class RouteDecision:
    """一次启发式路由的不可变结果，决定总部接下来走哪条处理路径。

    Attributes:
        intents: 命中的意图列表，按文本出现位置排序。
        agents: 从 intents 去重得到的子代理名，保持首次出现顺序。
        mode: ``direct_single``（单领域直连）、``direct_multi``（独立多领域并行）、
            ``planned``（有依赖的复杂任务，需要规划 LLM）、``general``（闲聊/能力介绍）。
        reason: 中文路由依据，用于日志、提示词和任务上下文。
        dependency: 是否存在条件/数据依赖，例如“如果下雨就买保险”。
        sequential: 是否出现显式先后关系，例如“先查天气再决定住哪”。
        used_context_fallback: 本轮没提领域关键词时，是否沿用了上一轮主意图。
    """

    intents: tuple[Intent, ...]
    agents: tuple[str, ...]
    mode: str
    reason: str
    dependency: bool = False
    sequential: bool = False
    used_context_fallback: bool = False

    @property
    def requires_planning(self) -> bool:
        """是否必须进入规划 LLM 分支。"""

        return self.mode == "planned"

    @property
    def primary_agent(self) -> str | None:
        """最后出现的子代理；被当作多意图任务的主专员，并在续聊时恢复其意图。"""

        return self.agents[-1] if self.agents else None

    def to_dict(self) -> dict[str, Any]:
        """转成可 JSON 序列化的字典，便于落库和调试。"""

        return {
            "intents": [intent.to_dict() for intent in self.intents],
            "agents": list(self.agents),
            "mode": self.mode,
            "reason": self.reason,
            "dependency": self.dependency,
            "sequential": self.sequential,
            "used_context_fallback": self.used_context_fallback,
        }


def detect_intents(text: str) -> list[Intent]:
    """用关键词识别具体意图，并按首次出现位置排序返回。

    “泛票务”意图（ticket_general）是兜底分类：只要同一句里已经命中 train、
    flight 或 concert，就不再重复返回泛票务。
    """

    if not text or not text.strip():
        return []

    matches: list[tuple[int, int, str, str, str]] = []
    for order, (intent, agent, pattern) in enumerate(_INTENT_PATTERNS):
        match = pattern.search(text)
        if match is None:
            continue
        # 如果已有具体票务意图（火车/航班/演出），就不再额外产生泛票务意图。
        if intent == "ticket_general" and anyitem_in(matches, _SPECIFIC_TICKET_INTENTS):
            continue
        matches.append((match.start(), order, intent, agent, match.group(0)))

    # 泛票务意图可能先于具体票务意图出现在 pattern 顺序中；因此再过滤一次，
    # 否则“帮我查明天的高铁票”会同时产生 train + ticket_general。
    specific_ticket_present = any(item[2] in _SPECIFIC_TICKET_INTENTS for item in matches)
    filtered = [
        item for item in matches
        if not (item[2] == "ticket_general" and specific_ticket_present)
    ]
    filtered.sort(key=lambda item: (item[0], item[1]))
    return [Intent(intent=item[2], agent=item[3], keyword=item[4]) for item in filtered]


def anyitem_in(
    matches: list[tuple[int, int, str, str, str]], intents: set[str]
) -> bool:
    """判断已收集的匹配里是否包含 ``intents`` 中的细粒度意图。

    ``matches`` 的字段顺序由 :func:`detect_intents` 约定：
    ``(首次出现位置, 规则顺序, 意图名, 子代理名, 命中文本)``，这里只比较意图名。
    """

    return any(item[2] in intents for item in matches)


def detect_dependency(text: str) -> tuple[bool, bool]:
    """判断文本是否含有跨步骤依赖或显式先后关系。

    Returns:
        ``(dependency, sequential)``：前者表示后一步依赖前一步的查询结果或条件，
        后者表示文本里有“先……然后……”这类顺序措辞。普通并列（“同时、另外”）
        两者都为 False，可走并行直连以省一次规划 LLM 调用。
    """

    if not text:
        return False, False
    dependency = bool(
        _CONDITIONAL_RE.search(text)
        or _BASED_ON_PRIOR_RE.search(text)
        or _AFTER_QUERY_RE.search(text)
        or _REACT_DEPENDENCY_RE.search(text)
    )
    sequential = bool(_SEQUENTIAL_RE.search(text))
    return dependency, sequential


def _clean_text(text: str) -> str:
    """去掉全部空白，便于对短追问做长度判断和正则匹配。"""

    return re.sub(r"\s+", "", text or "")


def _is_followup(text: str) -> bool:
    """判断无关键词的一轮是否像在补充上一轮。

    纯问候/感谢不算追问；去空白后不超过 12 字，或包含“换成/那/呢”等指代词时
    视为追问。它只决定是否恢复上一轮意图，不直接决定调用哪个子代理。
    """

    clean = _clean_text(text)
    if not clean:
        return False
    if _GREETING_OR_SMALLTALK_RE.fullmatch(clean) or _THANKS_RE.fullmatch(clean):
        return False
    if len(clean) <= 12:
        return True
    return bool(_FOLLOWUP_CUE_RE.search(clean))


class HeuristicRouter:
    """无状态的总部路由器：快速、可解释、可单测，不进行网络或 LLM 调用。"""

    def analyze(
        self, text: str, previous_task: dict[str, Any] | None = None
    ) -> RouteDecision:
        """分析本轮文本，结合上一轮任务决定处理模式。

        Args:
            text: 用户本轮原始输入。
            previous_task: 从 MySQL 取出的最近任务上下文；只用于无关键词的追问，
                不会把普通问候误判回上一个子代理。

        Returns:
            完整的 :class:`RouteDecision`。单领域直接调用，多领域独立则并行；
            只有多领域且存在依赖或先后关系时才返回 ``mode='planned'``。
        """

        intents = detect_intents(text)
        used_context = False

        # 无明确领域关键词时，只有“像追问/短补充”的消息才沿用上一轮主意图。
        # “你好”“谢谢”等闲聊不会错误地重新调用上一轮子代理。
        if (
            not intents
            and previous_task
            and previous_task.get("intents")
            and _is_followup(text)
        ):
            restored = self._restore_context_intents(previous_task)
            if restored:
                intents = restored
                used_context = True

        agents = tuple(dict.fromkeys(intent.agent for intent in intents))
        dependency, sequential = detect_dependency(text)

        if len(agents) >= 2 and (dependency or sequential):
            mode = "planned"
            reason = "识别到跨领域的依赖或先后关系，需要规划后再逐步执行"
        elif len(agents) >= 2:
            mode = "direct_multi"
            reason = "识别到多个相互独立的领域意图，直接并行调用子 Agent（跳过规划）"
        elif len(agents) == 1:
            mode = "direct_single"
            reason = f"识别到单一领域意图：{AGENT_LABELS[agents[0]]}（跳过规划）"
        else:
            mode = "general"
            reason = "没有识别到明确的领域意图，由总部直接回复"
        if used_context:
            reason += "；本轮无新领域关键词，沿用上一轮主意图"

        return RouteDecision(
            intents=tuple(intents),
            agents=agents,
            mode=mode,
            reason=reason,
            dependency=dependency,
            sequential=sequential,
            used_context_fallback=used_context,
        )

    @staticmethod
    def _restore_context_intents(previous_task: dict[str, Any]) -> list[Intent]:
        """从上一轮任务中恢复本轮追问应沿用的意图。

        优先选上一轮的 ``primary_agent``，其次选 ``agents`` 里的最后一个；
        都不可用时只保留最后一个可解析意图，避免一次追问扩散成全部领域。
        """

        intents = [
            restorable
            for value in previous_task.get("intents") or []
            if (restorable := Intent.from_mapping(value)) is not None
        ]
        if not intents:
            return []

        primary = previous_task.get("primary_agent")
        if primary and any(item.agent == primary for item in intents):
            restored = [item for item in intents if item.agent == primary]
            if restored:
                return restored

        agents = previous_task.get("agents") or []
        if agents and agents[-1] in AGENT_LABELS:
            restored = [item for item in intents if item.agent == agents[-1]]
            if restored:
                return restored
        return intents[-1:]


__all__ = [
    "AGENT_LABELS",
    "HeuristicRouter",
    "INTENT_LABELS",
    "Intent",
    "RouteDecision",
    "detect_dependency",
    "detect_intents",
]
