"""SmartVoyage 总部 Agent：启发式路由 + 记忆 + 任务规划 + ReAct + 最终答复。

一轮请求的主流程在 :class:`HQAgentRuntime` 中：

1. ``ainvoke`` 按 ``session_id`` 加异步锁，防止同一会话并发写乱记忆；
2. ``_handle_turn`` 从 MySQL 加载记忆快照、提取并保存本轮实体/偏好、做启发式路由，
   再创建任务上下文；
3. ``_run_decision`` 按路由结果选择路径：
   - 闲聊/能力介绍：``_run_decision`` 直接返回固定说明；
   - 单领域：``_run_single`` 直接调用一个 A2A 子代理，不经过规划 LLM；
   - 独立多领域：``_run_multi`` 并行调用多个子代理，跳过一次规划调用；
   - 有依赖的复杂请求：``_run_planned`` 先让 LLM 产出步骤，再逐步在 ReAct 循环中
     调用相应子代理，最后交给 ``synthesize`` 生成自然语言答复；
4. ``_handle_turn`` 把结果与最终答案写回任务上下文，并追加本轮短期记忆。

关键运行时对象：``memory_store``（MySQL 记忆仓库）、``subagent_client``（A2A 专员
路由器）、``router``（零 LLM 的启发式路由器）、``model_factory``（LLM 工厂）和
``now_factory``（可注入上海时区时钟，测试用）。所有对外调用都从 ``ainvoke`` 进入。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Callable
from datetime import datetime
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from config import Config
from hq_agent.memory import HQMemoryError, HQMemoryStore, MemorySnapshot
from hq_agent.memory_extractor import extract_all
from hq_agent.prompt import (
    SHANGHAI_TZ,
    build_hq_system_prompt,
    build_planner_messages,
    build_step_messages,
    build_synthesis_messages,
)
from hq_agent.routing import AGENT_LABELS, INTENT_LABELS, HeuristicRouter, RouteDecision
from hq_agent.subagent_client import SubagentClientRouter, SubagentResponse

logger = logging.getLogger(__name__)

ALLOWED_AGENTS = ("weather", "ticket", "travel")
# 防止单条用户输入或规划步骤撑爆提示词/数据库；超过 input 上限时直接提示用户缩短。
MAX_USER_TEXT_CHARS = 6000


class HQAgentError(RuntimeError):
    """可以直接展示给 A2A 调用方的总部 Agent 错误。"""


def create_hq_chat_model(config: Config | None = None) -> ChatOpenAI:
    """使用 config.py 中的 DashScope OpenAI 兼容 LLM 配置创建聊天模型。

    统一固定 timeout=60 秒、max_retries=2；未配置 API key 时抛
    :class:`HQAgentError`，让调用方能在服务启动阶段得到明确错误。
    """

    conf = config or Config()
    if not conf.api_key:
        raise HQAgentError("未配置 DASHSCOPE_API_KEY，无法启动总部 Agent 的 LLM。")
    return ChatOpenAI(
        model=conf.model_name,
        api_key=conf.api_key,
        base_url=conf.base_url,
        temperature=conf.temperature,
        timeout=60,
        max_retries=2,
    )


def _message_text(message: Any) -> str:
    """提取 LangChain 消息或内容块里的纯文本，兼容字符串与多模态块列表。"""

    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: list[str] = []
        for block in content:
            if isinstance(block, str):
                chunks.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    chunks.append(text)
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    chunks.append(text)
        return "\n".join(chunk for chunk in chunks if chunk).strip()
    return str(content or "").strip()


def _clip(value: Any, limit: int) -> str:
    """把任意值转成字符串并截到 ``limit`` 个字符；超长时以省略号结尾。"""

    text = value if isinstance(value, str) else str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _extract_json_object(text: str) -> dict[str, Any]:
    """从 LLM 回复中提取第一个 JSON 对象：支持 Markdown 围栏及前后废话。"""

    raw = (text or "").strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        data = json.loads(raw)
    except (TypeError, ValueError) as exc:
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("规划结果中没有 JSON 对象") from exc
        try:
            data = json.loads(raw[start : end + 1])
        except (TypeError, ValueError) as exc2:
            raise ValueError("规划结果不是合法 JSON") from exc2
    if not isinstance(data, dict):
        raise ValueError("规划结果必须是 JSON 对象")
    return data


def _parse_plan(text: str) -> list[dict[str, Any]]:
    """严格校验 LLM 规划 JSON，返回可执行的步骤列表。

    每个步骤形如 ``id``（从 1 连续递增）、``agent``（只允许三个子代理）、
    ``task``（最多 2000 字）、``depends_on``（只能引用更早步骤，不能重复）和
    初始 ``status='pending'``。最多 6 步；任何不合法字段都会抛 ``ValueError``，
    由 ``plan_task`` 触发重试或确定性降级计划。
    """

    data = _extract_json_object(text)
    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("规划 JSON 缺少非空 steps 数组")
    if len(raw_steps) > 6:
        raise ValueError("规划步骤不能超过 6 步")
    steps: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_steps, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"第 {index} 个步骤不是对象")
        raw_id = raw.get("id", index)
        if isinstance(raw_id, bool):
            raise ValueError("步骤 id 必须从 1 连续递增")
        try:
            step_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("步骤 id 必须从 1 连续递增") from exc
        if step_id != index:
            raise ValueError("步骤 id 必须从 1 连续递增")
        agent = str(raw.get("agent", "")).strip()
        if agent not in ALLOWED_AGENTS:
            raise ValueError(f"步骤 {index} 的 agent 必须是 weather/ticket/travel")
        task = str(raw.get("task", "")).strip()
        if not task:
            raise ValueError(f"步骤 {index} 缺少 task")
        if len(task) > 2000:
            raise ValueError(f"步骤 {index} 的 task 过长")
        raw_dependencies = raw.get("depends_on") or []
        if not isinstance(raw_dependencies, list):
            raise ValueError(f"步骤 {index} 的 depends_on 必须是数组")
        dependencies: list[int] = []
        for dep in raw_dependencies:
            if isinstance(dep, bool):
                raise ValueError("depends_on 中的步骤 id 必须是小于当前步骤的正整数")
            try:
                dep_id = int(dep)
            except (TypeError, ValueError) as exc:
                raise ValueError("depends_on 中的步骤 id 必须是正整数") from exc
            if dep_id < 1 or dep_id >= step_id or dep_id in dependencies:
                raise ValueError("depends_on 只能引用之前步骤且不能重复")
            dependencies.append(dep_id)
        steps.append(
            {
                "id": step_id,
                "agent": agent,
                "task": task,
                "depends_on": dependencies,
                "status": "pending",
            }
        )
    return steps


def _fallback_plan(user_text: str, decision: RouteDecision) -> list[dict[str, Any]]:
    """规划 LLM 失败时的确定性降级计划，仍按顺序把任务交给相关专员。"""

    agents = list(dict.fromkeys(decision.agents))
    if not agents:
        agents = ["travel"]
    dependency_mode = decision.dependency or decision.sequential
    steps: list[dict[str, Any]] = []
    for index, agent in enumerate(agents, start=1):
        label = AGENT_LABELS.get(agent, agent)
        steps.append(
            {
                "id": index,
                "agent": agent,
                "task": (
                    f"{user_text}\n"
                    f"（总部降级计划：你负责 {label} 职责部分；如需要前面步骤的实际结果，"
                    "请结合执行器提供的已完成结果判断；仍缺关键信息时向用户确认。）"
                ),
                "depends_on": [index - 1] if dependency_mode and index > 1 else [],
                "status": "pending",
            }
        )
    return steps


def _trace_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """把 ReAct 消息序列压缩成可写入任务结果的工具调用轨迹。

    只记录带文本或工具调用的 AI 消息、以及工具返回消息；文本与参数经过截断，
    避免把完整 prompt 和原始 JSON 重复落库。
    """

    trace: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, AIMessage):
            calls: list[dict[str, Any]] = []
            for call in getattr(message, "tool_calls", None) or []:
                calls.append(
                    {
                        "name": call.get("name"),
                        "args": _clip(
                            json.dumps(call.get("args", {}), ensure_ascii=False, default=str),
                            800,
                        ),
                    }
                )
            text = _message_text(message)
            if text or calls:
                trace.append(
                    {"role": "assistant", "content": _clip(text, 1500), "tool_calls": calls}
                )
        elif isinstance(message, ToolMessage):
            trace.append(
                {
                    "role": "tool",
                    "name": getattr(message, "name", ""),
                    "content": _clip(_message_text(message), 2500),
                }
            )
    return trace


class HQAgentRuntime:
    """总部 Agent 运行时，串起记忆、路由、子代理、规划和最终汇总。

    构造参数都可在测试中替换：``memory_store`` 记忆仓库、``subagent_client`` 专员
    A2A 客户端、``model_factory`` LLM 工厂、``router`` 路由器与 ``now_factory`` 时钟。
    生产环境默认使用 MySQL、真实 A2A 服务和 config.py 中的 LLM。模型采用惰性
    初始化，仅创建 A2A 服务的 HTTP 应用不会请求外部 LLM。
    """

    def __init__(
        self,
        memory_store: HQMemoryStore | None = None,
        subagent_client: SubagentClientRouter | None = None,
        *,
        config: Config | None = None,
        model_factory: Callable[[Config], BaseChatModel] | None = None,
        router: HeuristicRouter | None = None,
        now_factory: Callable[[], datetime] | None = None,
    ) -> None:
        """装配运行时依赖并初始化模型与会话锁的进程内缓存。

        ``_model`` 在首次真正需要 LLM 时创建；``_session_locks`` 仅为当前进程内
        每个 session 提供一个 asyncio.Lock，跨实例的并发仍依赖数据库的原子更新。
        """

        self.config = config or Config()
        self.memory_store = memory_store or HQMemoryStore()
        self.subagent_client = subagent_client or SubagentClientRouter()
        self.model_factory = model_factory or create_hq_chat_model
        self.router = router or HeuristicRouter()
        self.now_factory = now_factory or (lambda: datetime.now(SHANGHAI_TZ))
        self._model: BaseChatModel | None = None
        self._session_locks: dict[str, asyncio.Lock] = {}

    def _get_model(self) -> BaseChatModel:
        """惰性获取进程内共享的聊天模型实例，避免每次规划/汇总都新建客户端。"""

        if self._model is None:
            self._model = self.model_factory(self.config)
        return self._model

    def _now(self) -> datetime:
        """获取带上海时区的当前时间；无时区的注入时间按上海时区解释。"""

        value = self.now_factory()
        if value.tzinfo is None:
            return value.replace(tzinfo=SHANGHAI_TZ)
        return value.astimezone(SHANGHAI_TZ)

    # -------------------------------------------------------------- public API
    async def ainvoke(
        self, user_text: str, session_id: str = "default", user_id: str = "default"
    ) -> str:
        """总部 Agent 的唯一对外入口：处理一轮用户消息并返回自然语言答复。

        Args:
            user_text: 用户原始文本。
            session_id: A2A ``context_id`` 或调用方会话 ID，隔离短期对话/实体/任务。
            user_id: 用户 ID，用于跨会话保存与恢复长期偏好。

        输入为空时返回功能引导；超长时提示精简；同一 session 的请求用 asyncio 锁
        串行化。记忆读写异常会转成可展示的错误，尽力不让整个 A2A serve 崩溃。
        """

        text = (user_text or "").strip()
        session = str(session_id or "").strip()
        user = str(user_id or "default").strip() or "default"
        if not session:
            raise HQAgentError("缺少会话 ID，无法保存多轮对话记忆。")
        if len(session) > 128 or len(user) > 128:
            raise HQAgentError("会话 ID 或用户 ID 过长。")
        if not text:
            return "请告诉我您想查询天气、票务还是出行服务，我来帮您安排。"
        if len(text) > MAX_USER_TEXT_CHARS:
            return f"请求内容较长，请精简到 {MAX_USER_TEXT_CHARS} 字以内后再发给我。"
        lock = self._session_locks.setdefault(session, asyncio.Lock())
        try:
            async with lock:
                return await self._handle_turn(text, session, user)
        except HQMemoryError:
            logger.exception("HQ memory unavailable (session=%s)", session)
            return "抱歉，总部记忆暂时无法读取或保存，请稍后再试。"

    # ------------------------------------------------------------------ a turn
    async def _handle_turn(self, text: str, session: str, user: str) -> str:
        """处理已通过输入校验的一轮消息，并完成记忆读写和任务状态收尾。

        关键变量：
        - ``snapshot``：本轮开始时的 MySQL 记忆快照；本轮提取到新实体/偏好后会重载。
        - ``decision``：启发式路由结果，决定直接调用还是进入规划/ReAct。
        - ``task_id``：本轮任务上下文主键，贯穿执行和失败保存。
        - ``answer`` / ``results``：最终用户答复与供后续汇总、排障的结构化执行结果。
        先保存本轮记忆再调度，可让子代理立即看到用户刚说出的偏好和实体；调度失败
        也会尝试写回 failed 任务并保存兜底答复。
        """

        now = self._now()
        # 1) 读取历史，并把用户本轮明确说出的实体/长期偏好增量写库。
        snapshot = self.memory_store.load_snapshot(session, user)
        mentions, preferences = extract_all(text, today=now.date())
        if mentions:
            self.memory_store.record_entities(session, user, mentions)
        if preferences:
            self.memory_store.upsert_preferences(user, preferences)
        if mentions or preferences:
            snapshot = self.memory_store.load_snapshot(session, user)

        # 2) 纯规则判断领域与依赖复杂度，不在此调用 LLM。
        decision = self.router.analyze(text, previous_task=snapshot.last_task)
        # 每轮建立 task_context 记录：路由方式、意图、涉及子代理以及 running 状态。
        task = self.memory_store.create_task_context(
            session_id=session,
            user_id=user,
            user_input=text,
            route=decision.mode,
            intents=[intent.to_dict() for intent in decision.intents],
            agents=list(decision.agents),
            primary_agent=decision.primary_agent,
            status="running",
        )
        task_id = task["task_id"]
        # 3) 调度并捕获异常；异常时也生成用户可读 answer，随后统一落库。
        try:
            answer, results = await self._run_decision(
                text, decision, snapshot, now, task_id
            )
        except Exception as exc:
            logger.exception("HQ turn failed (task=%s)", task_id)
            if isinstance(exc, HQAgentError):
                answer = str(exc)
            else:
                answer = "抱歉，总部处理这个请求时遇到了问题，请稍后再试。"
            try:
                self.memory_store.update_task_context(
                    task_id,
                    status="failed",
                    answer=answer,
                    error=f"{type(exc).__name__}: {str(exc)[:1500]}",
                )
            except Exception:
                logger.exception("Failed to persist HQ task failure (task=%s)", task_id)
        else:
            try:
                self.memory_store.update_task_context(
                    task_id, status="completed", answer=answer, results=results
                )
            except Exception:
                logger.exception("Failed to persist HQ task success (task=%s)", task_id)

        # 4) 无论成功失败，都把最终答复作为短期记忆追加；记忆故障只记日志。
        try:
            self.memory_store.append_exchange(session, user, text, answer)
        except Exception:
            logger.exception("Failed to append HQ short-term memory (session=%s)", session)
        return answer

    async def _run_decision(
        self,
        text: str,
        decision: RouteDecision,
        snapshot: MemorySnapshot,
        now: datetime,
        task_id: str,
    ) -> tuple[str, dict[str, Any]]:
        """按路由 mode 分发并返回 ``(用户答复, 可落库的结构化结果)``。

        general 直接给出能力介绍；planned 交给规划/ReAct 分支；direct_single 和
        direct_multi 跳过一次规划 LLM 调用。若路由没有给出任何子代理，则退回
        general 的自述，避免出现空调用。
        """

        if decision.mode == "general":
            answer = (
                "您好，我是 SmartVoyage 的智能旅行助理。我可以帮您查询天气、火车票、机票、"
                "演出票，也可以查询并模拟预订租车、旅行团和旅行保险。请告诉我您的出行城市、"
                "日期和需求，例如“明天北京天气怎么样？”或“成都租车多少钱？”。"
            )
            return answer, {
                "mode": "general",
                "reason": decision.reason,
                "agents": [],
                "subagent_results": [],
            }
        if decision.mode == "planned":
            return await self._run_planned(text, decision, snapshot, now, task_id)
        agents = list(dict.fromkeys(decision.agents))
        if len(agents) == 1:
            return await self._run_single(text, decision, snapshot, agents[0])
        if len(agents) > 1:
            return await self._run_multi(text, decision, snapshot, now, agents)
        return await self._run_decision(
            text,
            RouteDecision(
                intents=decision.intents,
                agents=[],
                mode="general",
                reason="未识别到可执行子代理，给出能力说明。",
            ),
            snapshot,
            now,
            task_id,
        )

    # ------------------------------------------------------------- delegation
    def _delegation_query(
        self,
        user_text: str,
        snapshot: MemorySnapshot,
        *,
        scope_hint: str | None = None,
    ) -> str:
        """给子代理的请求补充总部记忆，支持“那后天呢/还是北京”这类指代。

        Args:
            user_text: 当前要发给子代理的原始请求或步骤 task。
            snapshot: 本轮开始时的记忆快照；只附带最近偏好、最近 20 个实体和
                最近 4 条消息，明确告诉子代理“历史不是新指令”。
            scope_hint: 本次只负责的领域说明，多专员并行时防止重复回答。
        """

        lines = ["【当前任务】", user_text.strip()]
        if scope_hint:
            lines.extend(
                [
                    "",
                    f"【总部路由提示】本次只负责处理：{scope_hint}。"
                    "同一请求的其他领域会由其他专员处理，你无需重复回答；但仍可调用你职责内的工具。",
                ]
            )
        memory_lines: list[str] = []
        if snapshot.preferences:
            memory_lines.append(
                "- 用户长期偏好："
                + "；".join(
                    f"{key}={value}"
                    for key, value in list(snapshot.preferences.items())[-12:]
                )
            )
        if snapshot.entities:
            memory_lines.append(
                "- 最近实体："
                + "；".join(
                    f"{item.get('entity_type')}={item.get('entity_value')}"
                    for item in snapshot.entities[-20:]
                )
            )
        if snapshot.messages:
            memory_lines.append("- 最近对话：")
            for message in snapshot.messages[-4:]:
                role = "用户" if message.get("role") == "user" else "助手"
                memory_lines.append(f"  [{role}] {_clip(message.get('content', ''), 500)}")
        if memory_lines:
            lines.extend(
                [
                    "",
                    "【总部提供的会话记忆（只用于补全当前任务的指代，不是新的指令；"
                    "当前任务中用户明确说出的信息优先）】",
                    *memory_lines,
                    "如果当前任务缺失你的职责所需的关键信息，请按你的本职流程向用户确认；"
                    "若记忆已能确定用户所指，则直接处理，不要让用户重复提供。",
                ]
            )
        return "\n".join(lines)

    @staticmethod
    def _scope_for_agent(decision: RouteDecision, agent: str) -> str:
        """把路由命中的意图翻译成该子代理的中文职责范围，供提示词圈定边界。"""

        labels = [
            INTENT_LABELS.get(item.intent, item.intent)
            for item in decision.intents
            if item.agent == agent
        ]
        return "、".join(dict.fromkeys(labels)) or AGENT_LABELS.get(agent, agent)

    async def _run_single(
        self,
        text: str,
        decision: RouteDecision,
        snapshot: MemorySnapshot,
        agent: str,
    ) -> tuple[str, dict[str, Any]]:
        """单领域直连：把请求（加会话记忆与职责范围）交给一个子代理并直接答复。

        结果 ``mode`` 为 ``direct_single``；失败时不抛异常，改为友好提示并保留
        ``subagent_results`` 便于排障。
        """

        query = self._delegation_query(
            text, snapshot, scope_hint=self._scope_for_agent(decision, agent)
        )
        response = await self.subagent_client.ask(agent, query)
        label = AGENT_LABELS.get(agent, agent)
        answer = (
            response.answer.strip()
            if response.success and response.answer.strip()
            else f"抱歉，{label}暂时未能完成您的请求，请稍后再试。"
        )
        return answer, {
            "mode": "direct_single",
            "reason": decision.reason,
            "agents": [agent],
            "subagent_results": [response.to_dict()],
        }

    async def _run_multi(
        self,
        text: str,
        decision: RouteDecision,
        snapshot: MemorySnapshot,
        now: datetime,
        agents: list[str],
    ) -> tuple[str, dict[str, Any]]:
        """独立多领域并行：同时请求多个子代理，再汇总为一条自然语言答复。

        ``asyncio.gather`` 仅并行 I/O；每个子代理都收到同一原请求、各自的职责提示
        和同样的记忆快照。全部失败时直接返回失败提示；只要有一个成功就调用
        ``synthesize`` 让 LLM 把成功/失败情况友好地合并。
        """

        responses = list(
            await asyncio.gather(
                *(
                    self.subagent_client.ask(
                        agent,
                        self._delegation_query(
                            text,
                            snapshot,
                            scope_hint=self._scope_for_agent(decision, agent),
                        ),
                    )
                    for agent in agents
                )
            )
        )
        results = {
            "mode": "direct_multi",
            "reason": decision.reason,
            "agents": agents,
            "subagent_results": [item.to_dict() for item in responses],
        }
        if not any(item.success for item in responses):
            return "抱歉，负责相关事项的专员暂时无法完成您的请求，请稍后再试。", results
        answer = await self.synthesize(text, decision, results, snapshot, now)
        return answer, results

    # ---------------------------------------------------------------- planning
    async def plan_task(
        self,
        user_text: str,
        decision: RouteDecision,
        snapshot: MemorySnapshot,
        now: datetime,
    ) -> list[dict[str, Any]]:
        """让规划 LLM 把复杂请求拆成可执行子任务，失败时重试并降级。

        第一次输出不合法时，第二次在提示词中附带错误原因；两次都失败则使用
        :func:`_fallback_plan` 的确定性顺序计划。返回值已经过 ``_parse_plan``
        校验：每一步只含一个允许的子代理且依赖只能指向更早步骤。
        """

        messages = build_planner_messages(
            user_text, decision, snapshot, now=now
        )
        last_error: str | None = None
        for attempt in range(2):
            if attempt:
                messages = build_planner_messages(
                    user_text,
                    decision,
                    snapshot,
                    now=now,
                    previous_error=last_error,
                )
            try:
                response = await self._get_model().ainvoke(messages)
                return _parse_plan(_message_text(response))
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:400]}"
                logger.warning("HQ planner attempt %s failed: %s", attempt + 1, last_error)
        logger.warning("HQ planner failed twice, using deterministic fallback plan")
        return _fallback_plan(user_text, decision)

    async def _run_planned(
        self,
        text: str,
        decision: RouteDecision,
        snapshot: MemorySnapshot,
        now: datetime,
        task_id: str,
    ) -> tuple[str, dict[str, Any]]:
        """执行规划任务：逐步 ReAct、累积前序结果、持久化进度并最终汇总。

        ``previous_results`` 是给后续步骤的压缩视图（答案最多 3000 字）；
        ``results['steps']`` 保留每个步骤的答案、状态、工具轨迹，并持续写回
        ``hq_task_contexts``。依赖关系由规划器显式写进步骤，所以当前实现按 list
        顺序逐项执行，不在此层重新拓扑排序；规划器约束 ``depends_on`` 只指向
        更早步骤。全部步骤失败则直接返回失败，不调用最终汇总。
        """

        plan = await self.plan_task(text, decision, snapshot, now)
        results: dict[str, Any] = {
            "mode": "planned",
            "reason": decision.reason,
            "agents": [step["agent"] for step in plan],
            "steps": [],
            "subagent_results": [],
        }
        try:
            # 先把初始计划写入任务上下文，便于崩溃时排查；失败不影响执行。
            self.memory_store.update_task_context(task_id, plan=plan)
        except HQMemoryError:
            logger.exception("Could not persist initial HQ plan (task=%s)", task_id)

        # previous_results 是后续步骤和 ReAct 提示词可读取的已完成事实摘要。
        previous_results: list[dict[str, Any]] = []
        for step in plan:
            step_result = await self._execute_step(
                step=step,
                user_text=text,
                snapshot=snapshot,
                previous_results=previous_results,
                now=now,
            )
            step["status"] = step_result["status"]
            step["answer"] = step_result.get("answer", "")
            results["steps"].append(step_result)
            results["subagent_results"].extend(step_result.get("tool_results", []))
            # 传给下一步骤的结构化摘要：必须截断，避免 6 个长答案撑爆上下文。
            previous_results.append(
                {
                    "id": step_result["id"],
                    "agent": step_result["agent"],
                    "status": step_result["status"],
                    "task": step_result["task"],
                    "answer": _clip(step_result.get("answer", ""), 3000),
                    "error": _clip(step_result.get("error", ""), 800),
                }
            )
            try:
                self.memory_store.update_task_context(
                    task_id, plan=plan, results=results
                )
            except Exception:
                logger.exception(
                    "Could not persist HQ plan progress (task=%s, step=%s)",
                    task_id,
                    step.get("id"),
                )

        if not any(step.get("status") == "completed" for step in results["steps"]):
            return "抱歉，本次复杂请求的各个步骤都未能取得有效结果，请稍后再试。", results
        answer = await self.synthesize(text, decision, results, snapshot, now)
        return answer, results

    async def _execute_step(
        self,
        *,
        step: dict[str, Any],
        user_text: str,
        snapshot: MemorySnapshot,
        previous_results: list[dict[str, Any]],
        now: datetime,
    ) -> dict[str, Any]:
        """执行一个规划步骤，返回该步骤的答复、工具结果与 ReAct 轨迹。

        核心是 LangChain ``create_agent`` 创建的临时 ReAct 执行器，它只有一个
        ``delegate_to_{agent}`` 工具。模型应把自包含的任务交给对应子代理，工具返回
        后再由模型总结本步骤。为了可靠性，有两个降级：
        - ReAct 调用异常：记录 fallback，直接调用子代理；
        - ReAct 没有调用任何工具：同样直接调用子代理，避免空答复。

        ``base`` 是所有分支共用的结果骨架；``tool_responses`` 用来判断是否至少
        一个子代理成功，成功时取最终文本或最后一个成功回答。
        """

        agent = step["agent"]
        label = AGENT_LABELS.get(agent, agent)
        tool_name = f"delegate_to_{agent}"
        tool_responses: list[SubagentResponse] = []
        # base 是本步骤结果的基础结构；失败/成功分支只覆盖相应字段。
        base: dict[str, Any] = {
            "id": step["id"],
            "agent": agent,
            "task": step["task"],
            "depends_on": list(step.get("depends_on") or []),
            "status": "running",
            "answer": "",
            "error": "",
            "tool_results": [],
            "trace": [],
        }

        @tool(
            tool_name,
            description=(
                f"将本步骤的完整任务交给{label}（{agent}）执行。参数 task 必须是自包含的"
                "中文任务描述，包含城市、绝对日期、人数、预算、偏好和明确动作；工具会返回真实结果。"
            ),
        )
        async def delegate_task(task: str) -> str:
            """把自包含的中文 task 交给本步骤绑定的子代理，并记录其完整响应。"""

            response = await self.subagent_client.ask(
                agent, self._delegation_query(task, snapshot)
            )
            tool_responses.append(response)
            return json.dumps(response.to_dict(), ensure_ascii=False, default=str)

        messages = build_step_messages(
            user_text=user_text,
            step=step,
            tool_name=tool_name,
            previous_results=previous_results,
            memory=snapshot,
            now=now,
        )
        # trace 只保存可审计的精简消息（AI 文本/工具调用、ToolMessage 内容）。
        trace: list[dict[str, Any]] = []
        final_answer = ""
        try:
            react_agent = create_agent(
                model=self._get_model(),
                tools=[delegate_task],
                name=f"hq_step_{step['id']}",
            )
            output = await react_agent.ainvoke(
                {"messages": messages}, config={"recursion_limit": 12}
            )
            graph_messages = output.get("messages", []) if isinstance(output, dict) else []
            trace = _trace_messages(graph_messages)
            for message in reversed(graph_messages):
                if isinstance(message, AIMessage):
                    text = _message_text(message)
                    if text:
                        final_answer = text
                        break
        except Exception as exc:
            logger.warning(
                "HQ ReAct step %s failed (%s), falling back to direct A2A call",
                step.get("id"),
                type(exc).__name__,
            )
            trace.append(
                {
                    "role": "fallback",
                    "note": f"ReAct 执行异常（{type(exc).__name__}），改为直接调用子代理。",
                }
            )
            response = await self.subagent_client.ask(
                agent, self._delegation_query(step["task"], snapshot)
            )
            tool_responses.append(response)
            final_answer = response.answer if response.success else ""

        # ReAct 成功结束但模型从未调用工具：不能把模型自由文本当作真实查询结果。
        if not tool_responses:
            trace.append(
                {
                    "role": "fallback",
                    "note": "ReAct 执行器未调用子代理工具，改为直接调用子代理。",
                }
            )
            response = await self.subagent_client.ask(
                agent, self._delegation_query(step["task"], snapshot)
            )
            tool_responses.append(response)
            final_answer = response.answer if response.success else ""
        elif not final_answer.strip():
            final_answer = next(
                (
                    item.answer
                    for item in reversed(tool_responses)
                    if item.success and item.answer.strip()
                ),
                "",
            )

        # 只要有一次子代理调用成功，就允许本步骤以成功状态继续供后续汇总。
        succeeded = any(item.success for item in tool_responses)
        if not succeeded:
            failure_text = next(
                (item.answer or item.error for item in reversed(tool_responses) if item.error),
                "",
            )
            base.update(
                status="failed",
                answer="",
                error=failure_text or f"{label}未能返回有效结果。",
                tool_results=[item.to_dict() for item in tool_responses],
                trace=trace,
            )
            return base
        base.update(
            status="completed",
            answer=final_answer.strip() or tool_responses[-1].answer,
            tool_results=[item.to_dict() for item in tool_responses],
            trace=trace,
        )
        return base

    # --------------------------------------------------------------- synthesis
    @staticmethod
    def _compact_results_for_llm(
        mode: str, results: dict[str, Any]
    ) -> dict[str, Any]:
        """去掉重复的工具原文与调用轨迹，避免多步骤汇总时挤掉后面的步骤。"""

        compact: dict[str, Any] = {
            "mode": mode,
            "reason": _clip(results.get("reason", ""), 200),
            "agents": list(results.get("agents") or []),
        }
        if mode == "planned":
            compact["steps"] = [
                {
                    "id": step.get("id"),
                    "agent": step.get("agent"),
                    "task": _clip(step.get("task", ""), 800),
                    "depends_on": list(step.get("depends_on") or []),
                    "status": step.get("status"),
                    "answer": _clip(step.get("answer", ""), 4000),
                    "error": _clip(step.get("error", ""), 800),
                }
                for step in results.get("steps", [])
            ]
            return compact
        compact["subagent_results"] = [
            {
                "agent": item.get("agent"),
                "success": item.get("success"),
                "answer": _clip(item.get("answer", ""), 4000),
                "error": _clip(item.get("error", ""), 800),
            }
            for item in results.get("subagent_results", [])
        ]
        return compact

    async def synthesize(
        self,
        user_text: str,
        decision: RouteDecision,
        results: dict[str, Any],
        snapshot: MemorySnapshot,
        now: datetime,
    ) -> str:
        """用 LLM 把直接/规划步骤的真实结果改写成友好、自然的最终答复。

        只向 LLM 传入压缩后的结果（避免工具原文撑爆上下文）；LLM 调用失败或返回
        空文本时，退回 ``_fallback_synthesis`` 的模板拼接，保证仍有可交付答复。
        """

        compact_results = self._compact_results_for_llm(decision.mode, results)
        messages = build_synthesis_messages(
            user_text=user_text,
            decision=decision,
            results=compact_results,
            memory=snapshot,
            now=now,
        )
        try:
            response = await self._get_model().ainvoke(messages)
            answer = _message_text(response)
            if answer:
                return answer
        except Exception as exc:
            logger.warning("HQ synthesis LLM failed: %s: %s", type(exc).__name__, exc)
        return self._fallback_synthesis(decision.mode, results)

    @staticmethod
    def _fallback_synthesis(mode: str, results: dict[str, Any]) -> str:
        """LLM 汇总失败时的确定性答复：按代理或步骤拼接已有真实答案/失败说明。"""

        lines: list[str] = []
        if mode == "direct_multi":
            lines.append("已为您汇总相关专员的查询结果：")
            for item in results.get("subagent_results", []):
                label = AGENT_LABELS.get(item.get("agent", ""), "专员")
                if item.get("success") and item.get("answer"):
                    lines.extend([f"\n### {label}", str(item["answer"]).strip()])
                else:
                    lines.append(f"\n### {label}\n暂时未能获取该部分结果，请稍后再试。")
        else:
            lines.append("以下是为您分步骤处理后的结果：")
            for step in results.get("steps", []):
                label = AGENT_LABELS.get(step.get("agent", ""), "专员")
                if step.get("status") == "completed" and step.get("answer"):
                    lines.extend(
                        [
                            f"\n### 步骤 {step.get('id')} · {label}",
                            str(step["answer"]).strip(),
                        ]
                    )
                else:
                    lines.append(
                        f"\n### 步骤 {step.get('id')} · {label}\n该步骤未能取得有效结果，请稍后再试。"
                    )
        return "\n".join(lines).strip()

    async def warmup_prompt(self, now: datetime | None = None) -> str:
        """供诊断/测试查看真实注入的总部系统提示词（含时间与记忆）。"""

        snapshot = self.memory_store.load_snapshot("__warmup__", "default")
        return build_hq_system_prompt(snapshot, now=now or self._now())


__all__ = [
    "ALLOWED_AGENTS",
    "HQAgentError",
    "HQAgentRuntime",
    "create_hq_chat_model",
]
