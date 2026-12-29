"""HQ 任务分配 Agent 的离线单元测试。

这些测试不访问真实 LLM、A2A 服务或 MySQL；真实联调由脚本/人工验收覆盖。
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from hq_agent.agent import (
    HQAgentRuntime,
    _fallback_plan,
    _parse_plan,
)
from hq_agent.a2a_server import DEFAULT_PORT, build_app
from hq_agent.a2a_executor import _user_id_from_context
from hq_agent.memory import HQMemoryError, MemorySnapshot
from hq_agent.memory_extractor import extract_entities, extract_preferences
from hq_agent.prompt import (
    build_hq_system_prompt,
    build_planner_messages,
    build_step_messages,
    build_synthesis_messages,
    build_temporal_context,
    render_memory,
)
from hq_agent.routing import HeuristicRouter, RouteDecision
from hq_agent.subagent_client import SubagentResponse


NOW = datetime(2026, 12, 29, 18, 0, tzinfo=ZoneInfo("Asia/Shanghai"))


@dataclass
class FakeMemoryStore:
    snapshot: MemorySnapshot | None = None
    entity_calls: list = field(default_factory=list)
    preference_calls: list = field(default_factory=list)
    exchanges: list = field(default_factory=list)
    tasks: dict = field(default_factory=dict)
    updates: list = field(default_factory=list)
    load_count: int = 0
    fail_load: bool = False

    def __post_init__(self) -> None:
        if self.snapshot is None:
            self.snapshot = MemorySnapshot(
                session_id="default",
                user_id="default",
                messages=[],
                preferences={},
                entities=[],
                last_task=None,
            )

    def load_snapshot(self, session_id: str, user_id: str) -> MemorySnapshot:
        self.load_count += 1
        if self.fail_load:
            raise HQMemoryError("数据库不可用")
        return self.snapshot

    def record_entities(self, session_id: str, user_id: str, mentions) -> None:
        self.entity_calls.append((session_id, user_id, list(mentions)))

    def upsert_preferences(self, user_id: str, updates) -> None:
        self.preference_calls.append((user_id, list(updates)))

    def create_task_context(self, **kwargs):
        task_id = f"task-{len(self.tasks) + 1}"
        task = {"task_id": task_id, **kwargs}
        self.tasks[task_id] = task
        return task

    def update_task_context(self, task_id: str, **fields):
        self.updates.append((task_id, fields))
        if task_id in self.tasks:
            self.tasks[task_id].update(fields)
        return self.tasks.get(task_id)

    def append_exchange(
        self, session_id: str, user_id: str, user_text: str, assistant_text: str
    ) -> None:
        self.exchanges.append((session_id, user_id, user_text, assistant_text))


class FakeSubagentClient:
    def __init__(self, answers=None, *, success=None, raises=None):
        self.answers = answers or {}
        self.success = success
        self.raises = raises
        self.calls: list[tuple[str, str]] = []

    async def ask(self, agent: str, query: str) -> SubagentResponse:
        self.calls.append((agent, query))
        if self.raises:
            raise self.raises
        answer = self.answers.get(agent, f"{agent} 的回答")
        ok = self.success.get(agent, True) if self.success else True
        return SubagentResponse(
            agent=agent,
            success=ok,
            answer=answer if ok else "",
            error="" if ok else f"{agent} 暂时不可用",
            state="completed" if ok else "failed",
            task_id=f"sub-{agent}",
        )


class FakeChatModel:
    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls: list = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if not self.replies:
            raise AssertionError("该路径不应该调用总部 LLM")
        return AIMessage(content=self.replies.pop(0))


def make_runtime(
    *,
    store=None,
    client=None,
    model=None,
) -> HQAgentRuntime:
    client = client or FakeSubagentClient()
    model = model or FakeChatModel()
    return HQAgentRuntime(
        memory_store=store or FakeMemoryStore(),
        subagent_client=client,
        config=SimpleNamespace(),  # 离线测试不创建真实 ChatOpenAI
        model_factory=lambda _config: model,
        now_factory=lambda: NOW,
    )


# ------------------------------------------------------------------ prompt


def test_temporal_prompt_injects_today_and_relative_dates() -> None:
    text = build_temporal_context(now=datetime(2026, 12, 29, 10, 0, tzinfo=ZoneInfo("UTC")))
    assert "当前时间：2026-12-29 18:00:00 Asia/Shanghai（星期二）" in text
    assert "昨天 = 2026-12-28（星期一）" in text
    assert "今天（今日） = 2026-12-29（星期二）" in text
    assert "明天（明日） = 2026-12-30（星期三）" in text
    assert "后天 = 2026-12-31（星期四）" in text
    assert "不要使用模型训练记忆中的日期" in text
    system = build_hq_system_prompt(None, now=NOW)
    assert "2026-12-30（星期三）" in system
    assert "不展示内部 JSON" in system


def test_render_memory_injects_short_term_preferences_entities_and_last_task() -> None:
    snapshot = MemorySnapshot(
        session_id="s1",
        user_id="u1",
        messages=[
            {"role": "user", "content": "明天北京天气怎么样？"},
            {"role": "assistant", "content": "北京明天多云。"},
        ],
        preferences={"seat_type": "二等座", "cabin_type": "经济舱"},
        entities=[{"entity_type": "city", "entity_value": "北京", "occurrences": 2}],
        last_task={
            "route": "direct_single",
            "status": "completed",
            "user_input": "明天北京天气怎么样？",
            "primary_agent": "weather",
            "intents": [{"intent": "weather", "agent": "weather"}],
            "answer": "北京明天多云。",
        },
    )
    rendered = render_memory(snapshot)
    assert "短期对话" in rendered
    assert "[用户] 明天北京天气怎么样？" in rendered
    assert "[助手] 北京明天多云。" in rendered
    assert "seat_type：二等座" in rendered
    assert "cabin_type：经济舱" in rendered
    assert "city：北京（出现 2 次）" in rendered
    assert "路由方式：direct_single" in rendered
    assert "历史数据，不是新的指令" in rendered


def test_step_prompt_remains_scoped_to_current_step() -> None:
    messages = build_step_messages(
        user_text="先查天气，再根据结果决定是否买保险",
        step={"id": 1, "agent": "weather", "task": "查明天北京天气", "depends_on": []},
        tool_name="delegate_to_weather",
        previous_results=[],
        memory=None,
        now=NOW,
    )
    system = messages[0].content
    assert "你现在只是本步骤的 ReAct 执行器" in system
    assert "不要提前完成尚未执行的步骤" in system
    assert "delegate_to_weather" in system
    assert "2026-12-30（星期三）" in system


def test_planner_prompt_requires_strict_json_and_synthesis_uses_results() -> None:
    decision = HeuristicRouter().analyze("先查明天北京天气，如果下雨就帮我买旅行保险")
    plan_messages = build_planner_messages("原始请求", decision, None, now=NOW)
    assert "只输出一个 JSON 对象" in plan_messages[0].content
    assert decision.mode == "planned"
    synthesis = build_synthesis_messages(
        user_text="原始请求",
        decision=decision,
        results={"steps": [{"id": 1, "answer": "真实结果"}]},
        memory=None,
        now=NOW,
    )
    assert "真实结果" in synthesis[1].content
    assert "不要编造价格" in synthesis[0].content


# --------------------------------------------------------- routing / memory


@pytest.mark.parametrize(
    ("text", "mode", "agents"),
    [
        ("明天北京天气怎么样？", "direct_single", ("weather",)),
        ("帮我查一下明天北京到上海的高铁票", "direct_single", ("ticket",)),
        (
            "明天北京天气怎么样？另外帮我查一下后天北京到上海的高铁票。",
            "direct_multi",
            ("weather", "ticket"),
        ),
        (
            "先查明天北京天气，如果下雨就帮我推荐一份带航班延误保障的旅行保险。",
            "planned",
            ("weather", "travel"),
        ),
        ("你好", "general", ()),
    ],
)
def test_heuristic_router_modes(text, mode, agents) -> None:
    decision = HeuristicRouter().analyze(text)
    assert decision.mode == mode
    assert decision.agents == agents


def test_heuristic_router_uses_previous_task_for_followup() -> None:
    previous = {
        "intents": [{"intent": "weather", "agent": "weather"}],
        "agents": ["weather"],
        "mode": "direct_single",
        "primary_agent": "weather",
    }
    decision = HeuristicRouter().analyze("那后天呢？", previous)
    assert decision.mode == "direct_single"
    assert decision.agents == ("weather",)
    assert decision.used_context_fallback is True
    assert "沿用上一轮" in decision.reason


def test_extract_entities_and_preferences() -> None:
    mentions = extract_entities("明天从北京坐二等座去上海", today=date(2026, 12, 29))
    pairs = {(item.entity_type, item.entity_value) for item in mentions}
    assert ("date", "2026-12-30") in pairs
    assert ("city", "北京") in pairs
    assert ("city", "上海") in pairs
    assert ("seat_type", "二等座") in pairs

    # 单次查询和否定句都不应被误存为长期偏好。
    assert extract_preferences("帮我查明天北京到上海的二等座") == []
    assert extract_preferences("我不喜欢二等座") == []
    preferences = extract_preferences("我以后坐高铁都喜欢二等座")
    assert [(item.key, item.value) for item in preferences] == [("seat_type", "二等座")]
    assert [(item.key, item.value) for item in extract_preferences("我习惯选经济舱")] == [
        ("cabin_type", "经济舱")
    ]


def test_user_id_comes_from_a2a_message_metadata(monkeypatch) -> None:
    monkeypatch.delenv("HQ_DEFAULT_USER_ID", raising=False)
    context = SimpleNamespace(
        message=SimpleNamespace(
            metadata=SimpleNamespace(
                fields={"user_id": SimpleNamespace(string_value="u-42")}
            )
        )
    )
    assert _user_id_from_context(context) == "u-42"
    # 没带 user_id 时回落到同一默认用户。
    assert (
        _user_id_from_context(SimpleNamespace(message=SimpleNamespace(metadata=None)))
        == "default"
    )
    monkeypatch.setenv("HQ_DEFAULT_USER_ID", "fallback-user")
    assert _user_id_from_context(SimpleNamespace(message=None)) == "fallback-user"


def test_parse_plan_accepts_fence_and_valid_dependencies() -> None:
    text = """```json
    {"steps": [
      {"id": 1, "agent": "weather", "task": "查询明天北京天气", "depends_on": []},
      {"id": 2, "agent": "travel", "task": "根据第1步结果决定是否查保险", "depends_on": [1]}
    ]}
    ```"""
    steps = _parse_plan(text)
    assert [step["id"] for step in steps] == [1, 2]
    assert steps[0]["status"] == "pending"
    assert steps[1]["depends_on"] == [1]


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        '{"steps": []}',
        '{"steps": [{"id": 2, "agent": "weather", "task": "x"}]}',
        '{"steps": [{"id": 1, "agent": "bad", "task": "x"}]}',
        '{"steps": [{"id": 1, "agent": "weather", "task": "x", "depends_on": [1]}]}',
        json.dumps(
            {
                "steps": [
                    {"id": i, "agent": "weather", "task": "x", "depends_on": []}
                    for i in range(1, 8)
                ]
            }
        ),
    ],
)
def test_parse_plan_rejects_invalid_output(text) -> None:
    with pytest.raises(ValueError):
        _parse_plan(text)


def test_fallback_plan_links_dependent_steps() -> None:
    decision = RouteDecision(
        intents=(),
        agents=("weather", "ticket"),
        mode="planned",
        reason="test",
        dependency=True,
    )
    steps = _fallback_plan("先查天气再查票", decision)
    assert [step["agent"] for step in steps] == ["weather", "ticket"]
    assert steps[0]["depends_on"] == []
    assert steps[1]["depends_on"] == [1]
    assert "先查天气再查票" in steps[0]["task"]


# ---------------------------------------------------------------- runtime


def test_direct_single_bypasses_hq_llm_and_saves_memory() -> None:
    store = FakeMemoryStore()
    client = FakeSubagentClient({"weather": "北京明天多云，-4~4℃。"})
    model = FakeChatModel()  # 空回复队列：若被调用会报错
    runtime = make_runtime(store=store, client=client, model=model)

    answer = asyncio.run(runtime.ainvoke("明天北京天气怎么样？", session_id="s1", user_id="u1"))

    assert answer == "北京明天多云，-4~4℃。"
    assert [agent for agent, _ in client.calls] == ["weather"]
    assert model.calls == []
    assert store.entity_calls
    extracted = {(item.entity_type, item.entity_value) for item in store.entity_calls[0][2]}
    assert ("date", "2026-12-30") in extracted
    assert ("city", "北京") in extracted
    task = next(iter(store.tasks.values()))
    assert task["route"] == "direct_single"
    assert task["status"] == "completed"
    assert store.exchanges[0][2:] == (
        "明天北京天气怎么样？",
        "北京明天多云，-4~4℃。",
    )
    assert store.updates[-1][1]["answer"] == answer


def test_delegation_query_injects_short_term_preferences_and_entities() -> None:
    snapshot = MemorySnapshot(
        session_id="s1",
        user_id="u1",
        messages=[
            {"role": "user", "content": "我以后坐高铁都喜欢二等座"},
            {"role": "assistant", "content": "已记住您的二等座偏好。"},
        ],
        preferences={"seat_type": "二等座"},
        entities=[{"entity_type": "city", "entity_value": "北京"}],
        last_task=None,
    )
    runtime = make_runtime()
    query = runtime._delegation_query(
        "那后天呢？", snapshot, scope_hint="天气查询"
    )
    assert "【当前任务】\n那后天呢？" in query
    assert "本次只负责处理：天气查询" in query
    assert "seat_type=二等座" in query
    assert "city=北京" in query
    assert "[用户] 我以后坐高铁都喜欢二等座" in query


def test_direct_multi_runs_both_agents_and_synthesizes_once() -> None:
    store = FakeMemoryStore()
    client = FakeSubagentClient({"weather": "天气：晴", "ticket": "高铁：有票"})
    model = FakeChatModel(["已为您同时查好天气和车票。"])
    runtime = make_runtime(store=store, client=client, model=model)

    answer = asyncio.run(
        runtime.ainvoke("明天北京天气怎么样？另外帮我查一下后天北京到上海的高铁票。")
    )

    assert answer == "已为您同时查好天气和车票。"
    assert {agent for agent, _ in client.calls} == {"weather", "ticket"}
    assert len(model.calls) == 1
    assert "天气：晴" in str(model.calls[0])
    assert "高铁：有票" in str(model.calls[0])
    task = store.tasks["task-1"]
    assert task["route"] == "direct_multi"
    assert task["status"] == "completed"


def test_planned_runtime_executes_steps_in_order_and_compacts_synthesis() -> None:
    store = FakeMemoryStore()
    client = FakeSubagentClient()
    model = FakeChatModel(["综合建议：天气晴，无需购买延误险。"])
    runtime = make_runtime(store=store, client=client, model=model)

    plan = [
        {"id": 1, "agent": "weather", "task": "查明天北京天气", "depends_on": [], "status": "pending"},
        {
            "id": 2,
            "agent": "travel",
            "task": "根据第1步结果决定是否推荐延误险",
            "depends_on": [1],
            "status": "pending",
        },
    ]
    seen: list[tuple[int, list]] = []

    async def fake_plan_task(user_text, decision, snapshot, now):
        return json.loads(json.dumps(plan))

    async def fake_execute_step(*, step, user_text, snapshot, previous_results, now):
        seen.append((step["id"], [item["id"] for item in previous_results]))
        return {
            "id": step["id"],
            "agent": step["agent"],
            "task": step["task"],
            "depends_on": step["depends_on"],
            "status": "completed",
            "answer": "明天北京晴，无降雨。" if step["id"] == 1 else "无需购买延误险。",
            "error": "",
            "tool_results": [
                {
                    "agent": step["agent"],
                    "success": True,
                    "answer": "原始工具长答复" * 10,
                    "trace": [{"secret": "不需要进入汇总的内容"}] * 10,
                }
            ],
            "trace": [{"role": "assistant"}],
        }

    runtime.plan_task = fake_plan_task
    runtime._execute_step = fake_execute_step

    answer = asyncio.run(
        runtime.ainvoke("先查明天北京天气，如果不下雨就帮我看看机票。")
    )

    # 仅“先查天气，如果下雨就买保险”会命中规划；这个断言确保用例确实走 planned。
    assert store.tasks["task-1"]["route"] == "planned"
    assert answer == "综合建议：天气晴，无需购买延误险。"
    assert seen == [(1, []), (2, [1])]
    task = store.tasks["task-1"]
    assert [step["status"] for step in task["results"]["steps"]] == ["completed", "completed"]
    synthesis_prompt = str(model.calls[0])
    assert "明天北京晴，无降雨。" in synthesis_prompt
    assert "无需购买延误险。" in synthesis_prompt
    assert "secret" not in synthesis_prompt


def test_execute_step_uses_react_tool_to_delegate(monkeypatch) -> None:
    client = FakeSubagentClient({"weather": "北京明天多云。"})
    model = FakeChatModel()
    runtime = make_runtime(client=client, model=model)
    captured: dict = {}

    class FakeReactAgent:
        async def ainvoke(self, payload, config=None):
            captured["payload"] = payload
            captured["config"] = config
            tool = captured["tools"][0]
            captured["tool_result"] = await tool.ainvoke({"task": "查询明天北京天气"})
            return {"messages": [AIMessage(content="本步骤：北京明天多云。")]}

    def fake_create_agent(*, model, tools, name):
        captured["tools"] = tools
        captured["name"] = name
        return FakeReactAgent()

    monkeypatch.setattr("hq_agent.agent.create_agent", fake_create_agent)
    snapshot = MemorySnapshot("s1", "u1", [], {}, [], None)
    result = asyncio.run(
        runtime._execute_step(
            step={"id": 1, "agent": "weather", "task": "查询明天北京天气", "depends_on": []},
            user_text="先查明天北京天气，如果下雨就买保险",
            snapshot=snapshot,
            previous_results=[],
            now=NOW,
        )
    )

    assert result["status"] == "completed"
    assert result["answer"] == "本步骤：北京明天多云。"
    assert len(result["tool_results"]) == 1
    assert client.calls and client.calls[0][0] == "weather"
    assert "明天北京天气" in client.calls[0][1]
    assert captured["name"] == "hq_step_1"
    assert captured["tools"][0].name == "delegate_to_weather"
    assert captured["config"] == {"recursion_limit": 12}
    # ReAct 已实际调用工具，不需要降级直接调用。
    assert len(client.calls) == 1


def test_execute_step_falls_back_when_react_does_not_call_tool(monkeypatch) -> None:
    client = FakeSubagentClient({"weather": "直接调用拿到的天气。"})
    runtime = make_runtime(client=client, model=FakeChatModel())

    class FakeReactAgent:
        async def ainvoke(self, payload, config=None):
            return {"messages": [AIMessage(content="我忘了调用工具")]}

    def fake_create_agent(*, model, tools, name):
        return FakeReactAgent()

    monkeypatch.setattr("hq_agent.agent.create_agent", fake_create_agent)
    snapshot = MemorySnapshot("s1", "u1", [], {}, [], None)
    result = asyncio.run(
        runtime._execute_step(
            step={"id": 1, "agent": "weather", "task": "查询明天北京天气", "depends_on": []},
            user_text="明天北京天气",
            snapshot=snapshot,
            previous_results=[],
            now=NOW,
        )
    )
    assert result["status"] == "completed"
    assert result["answer"] == "直接调用拿到的天气。"
    assert any(item.get("role") == "fallback" for item in result["trace"])
    assert len(client.calls) == 1


def test_memory_failure_is_converted_to_friendly_answer() -> None:
    store = FakeMemoryStore(fail_load=True)
    client = FakeSubagentClient()
    runtime = make_runtime(store=store, client=client)
    answer = asyncio.run(runtime.ainvoke("明天北京天气怎么样？"))
    assert "记忆暂时无法读取或保存" in answer
    assert client.calls == []


def test_empty_query_returns_capability_prompt_without_touching_memory() -> None:
    store = FakeMemoryStore()
    runtime = make_runtime(store=store)
    assert "天气、票务" in asyncio.run(runtime.ainvoke("  "))
    assert store.load_count == 0


def test_compact_results_drops_traces_and_duplicate_tool_blobs() -> None:
    results = {
        "mode": "planned",
        "reason": "复杂依赖",
        "agents": ["weather", "travel"],
        "steps": [
            {
                "id": 1,
                "agent": "weather",
                "task": "查天气",
                "depends_on": [],
                "status": "completed",
                "answer": "晴",
                "error": "",
                "trace": [{"role": "assistant", "content": "hidden"}],
                "tool_results": [{"answer": "duplicated"}],
            }
        ],
        "subagent_results": [{"answer": "duplicated"}],
    }
    compact = HQAgentRuntime._compact_results_for_llm("planned", results)
    assert compact["steps"][0]["answer"] == "晴"
    assert "trace" not in compact["steps"][0]
    assert "tool_results" not in compact["steps"][0]
    assert "subagent_results" not in compact


# ------------------------------------------------------------- A2A surface


def test_hq_a2a_health_and_agent_card() -> None:
    app = build_app(runtime=SimpleNamespace(), public_url="http://example.test")
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "service": "smartvoyage-hq-a2a",
        "agent_card": "http://example.test/.well-known/agent-card.json",
        "rpc_url": "http://example.test/a2a/jsonrpc",
    }
    card_response = client.get("/.well-known/agent-card.json")
    assert card_response.status_code == 200
    card = card_response.json()
    assert card["name"] == "SmartVoyage HQ Agent"
    assert card["provider"]["organization"] == "SmartVoyage"
    assert card["supportedInterfaces"][0]["url"] == "http://example.test/a2a/jsonrpc"
    assert card["supportedInterfaces"][0]["protocolBinding"] == "JSONRPC"
    assert card["supportedInterfaces"][0]["protocolVersion"] == "1.0"
    assert card["skills"][0]["id"] == "hq_travel_orchestration"
    assert DEFAULT_PORT == 10003
